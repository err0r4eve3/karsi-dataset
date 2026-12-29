// op5_moe_mxfp4_grouped: NemoChonk (Mistral-5) Latent-MoE MXFP4 routed GEMM baseline
// Exact dims: E=512 (cyclic bank e_bank), top_k=10, K=768, N=4096, block_mxfp4={e, qs[16]} (17B/32)
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

struct block_mxfp4 {
    uint8_t e;      // E8M0 shared exponent
    uint8_t qs[16]; // 32 packed 4-bit FP4 indices
};

static __constant__ int8_t k_mxfp4_lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static __device__ __forceinline__ float e8m0_scale(uint8_t e) {
    return ldexpf(1.0f, (int)e - 127) * 0.5f;
}

static __device__ __forceinline__ float moe_warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

// Baseline: 1 wavefront (64 lanes) per (routed_slot, output_row), scalar MXFP4 unpack + dot
__global__ void op5_moe_mxfp4_control_kernel(
    const block_mxfp4* __restrict__ w_experts, // [e_bank, N, K/32]
    const float* __restrict__ x,               // [B, K]
    const int32_t* __restrict__ expert_ids,    // [B, top_k] in 0..511
    float* __restrict__ y,                     // [B, top_k, N]
    int B, int top_k, int K, int N, int e_bank
) {
    int n_out = blockIdx.x;
    int slot = blockIdx.y;
    int total_slots = B * top_k;
    if (n_out >= N || slot >= total_slots) return;

    int b = slot / top_k;
    int eid = expert_ids[slot] % e_bank;
    int nb = K / 32;
    const block_mxfp4* w_row = w_experts + ((size_t)eid * N + n_out) * nb;
    const float* x_row = x + (size_t)b * K;

    int lane = threadIdx.x; // 0..63
    float acc = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        float d = e8m0_scale(w_row[ib].e);
        if (lane < 16) {
            uint8_t q = w_row[ib].qs[lane];
            float w0 = d * (float)k_mxfp4_lut[q & 0x0f];
            float w1 = d * (float)k_mxfp4_lut[q >> 4];
            acc += w0 * x_row[ib * 32 + lane] + w1 * x_row[ib * 32 + lane + 16];
        }
    }
    float sum = moe_warp_sum64(acc);
    if (lane == 0) {
        y[(size_t)slot * N + n_out] = sum;
    }
}

void launch_op5_moe_mxfp4(
    const void* w_experts, const float* x, const int32_t* expert_ids, float* y,
    int B, int top_k, int K, int N, int e_bank, cudaStream_t stream
) {
    dim3 grid(N, B * top_k);
    op5_moe_mxfp4_control_kernel<<<grid, 64, 0, stream>>>(
        (const block_mxfp4*)w_experts, x, expert_ids, y, B, top_k, K, N, e_bank
    );
}
