// Step 1: fast bit-cast e8m0_scale + register-packed MXFP4 LUT + 64-lane 4-block parallel wavefront
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

struct block_mxfp4 {
    uint8_t e;      // E8M0 shared exponent
    uint8_t qs[16]; // 32 packed 4-bit FP4 indices
};

static __device__ __forceinline__ float fast_e8m0_scale(uint8_t e) {
    uint32_t bits;
    if (e >= 2 && e <= 254) {
        bits = (uint32_t)(e - 1) << 23;
    } else if (e == 1) {
        bits = 0x00400000u;
    } else if (e == 0) {
        bits = 0x00200000u;
    } else {
        bits = 0x7f800000u;
    }
    return __uint_as_float(bits);
}

static __device__ __forceinline__ float mxfp4_decode(uint8_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu;
    int32_t sval = (nib & 8u) ? -(int32_t)mag : (int32_t)mag;
    return (float)sval;
}

static __device__ __forceinline__ float moe_warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

__global__ void op5_moe_mxfp4_step1_kernel(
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
    int blk_in_wave = lane >> 4; // 0..3
    int q_idx = lane & 15;       // 0..15

    float acc = 0.0f;
    for (int ib_base = 0; ib_base < nb; ib_base += 4) {
        int ib = ib_base + blk_in_wave;
        if (ib < nb) {
            float d = fast_e8m0_scale(w_row[ib].e);
            uint8_t q = w_row[ib].qs[q_idx];
            float w0 = d * mxfp4_decode(q & 0x0fu);
            float w1 = d * mxfp4_decode(q >> 4);
            int x_off = ib * 32 + q_idx;
            acc += w0 * x_row[x_off] + w1 * x_row[x_off + 16];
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
    op5_moe_mxfp4_step1_kernel<<<grid, 64, 0, stream>>>(
        (const block_mxfp4*)w_experts, x, expert_ids, y, B, top_k, K, N, e_bank
    );
}
