// Step 2: WSM shared x_row (float4) + 16-row CTA with coalesced uint4 weight load + float4 store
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

// Fallback kernel for arbitrary shapes
__global__ void op5_moe_mxfp4_fallback_kernel(
    const block_mxfp4* __restrict__ w_experts,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    float* __restrict__ y,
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

    int lane = threadIdx.x;
    int blk_in_wave = lane >> 4;
    int q_idx = lane & 15;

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

// Fast CTA-tiled kernel: 256 threads (4 warps), 16 output rows per CTA
// Requires K <= 2048, K % 128 == 0, N % 16 == 0, 16-byte aligned pointers
__global__ __launch_bounds__(256) void op5_moe_mxfp4_cta16_kernel(
    const block_mxfp4* __restrict__ w_experts,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    float* __restrict__ y,
    int B, int top_k, int K, int N, int e_bank
) {
    int n_base = blockIdx.x * 16;
    int slot = blockIdx.y;
    int total_slots = B * top_k;
    if (n_base >= N || slot >= total_slots) return;

    int b = slot / top_k;
    int eid = expert_ids[slot] % e_bank;
    int nb = K / 32;
    int row_bytes = nb * 17;
    int tile_bytes = 16 * row_bytes;
    int tile_u4 = tile_bytes >> 4; // Exact since 16 * 17 is divisible by 16

    extern __shared__ uint4 smem_u4[];
    float* sx = reinterpret_cast<float*>(smem_u4);
    uint8_t* sw = reinterpret_cast<uint8_t*>(smem_u4 + (K >> 2));

    const float4* x_row_f4 = reinterpret_cast<const float4*>(x + (size_t)b * K);
    float4* sx_f4 = reinterpret_cast<float4*>(sx);
    int k_f4 = K >> 2;
    for (int i = threadIdx.x; i < k_f4; i += 256) {
        sx_f4[i] = x_row_f4[i];
    }

    const uint4* w_tile_u4 = reinterpret_cast<const uint4*>(
        w_experts + ((size_t)eid * N + n_base) * nb
    );
    uint4* sw_u4 = reinterpret_cast<uint4*>(sw);
    for (int i = threadIdx.x; i < tile_u4; i += 256) {
        sw_u4[i] = w_tile_u4[i];
    }

    __syncthreads();

    int wid = threadIdx.x >> 6;   // 0..3
    int lane = threadIdx.x & 63;  // 0..63
    int blk_in_wave = lane >> 4;  // 0..3
    int q_idx = lane & 15;        // 0..15

    int r0 = wid * 4;
    const uint8_t* w0_ptr = sw + (r0 + 0) * row_bytes;
    const uint8_t* w1_ptr = sw + (r0 + 1) * row_bytes;
    const uint8_t* w2_ptr = sw + (r0 + 2) * row_bytes;
    const uint8_t* w3_ptr = sw + (r0 + 3) * row_bytes;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int ib_base = 0; ib_base < nb; ib_base += 4) {
        int ib = ib_base + blk_in_wave;
        int x_off = ib * 32 + q_idx;
        float xv0 = sx[x_off];
        float xv1 = sx[x_off + 16];
        int b_off = ib * 17;

        {
            float d = fast_e8m0_scale(w0_ptr[b_off]);
            uint8_t q = w0_ptr[b_off + 1 + q_idx];
            acc0 += d * (mxfp4_decode(q & 0x0fu) * xv0 + mxfp4_decode(q >> 4) * xv1);
        }
        {
            float d = fast_e8m0_scale(w1_ptr[b_off]);
            uint8_t q = w1_ptr[b_off + 1 + q_idx];
            acc1 += d * (mxfp4_decode(q & 0x0fu) * xv0 + mxfp4_decode(q >> 4) * xv1);
        }
        {
            float d = fast_e8m0_scale(w2_ptr[b_off]);
            uint8_t q = w2_ptr[b_off + 1 + q_idx];
            acc2 += d * (mxfp4_decode(q & 0x0fu) * xv0 + mxfp4_decode(q >> 4) * xv1);
        }
        {
            float d = fast_e8m0_scale(w3_ptr[b_off]);
            uint8_t q = w3_ptr[b_off + 1 + q_idx];
            acc3 += d * (mxfp4_decode(q & 0x0fu) * xv0 + mxfp4_decode(q >> 4) * xv1);
        }
    }

    float s0 = moe_warp_sum64(acc0);
    float s1 = moe_warp_sum64(acc1);
    float s2 = moe_warp_sum64(acc2);
    float s3 = moe_warp_sum64(acc3);

    if (lane == 0) {
        float4* y_f4 = reinterpret_cast<float4*>(y + (size_t)slot * N + n_base + r0);
        *y_f4 = make_float4(s0, s1, s2, s3);
    }
}

void launch_op5_moe_mxfp4(
    const void* w_experts, const float* x, const int32_t* expert_ids, float* y,
    int B, int top_k, int K, int N, int e_bank, cudaStream_t stream
) {
    bool aligned16 = ((((uintptr_t)w_experts | (uintptr_t)x | (uintptr_t)y) & 15u) == 0);
    if (aligned16 && K <= 2048 && (K % 128 == 0) && (N % 16 == 0)) {
        int nb = K / 32;
        size_t smem_bytes = (size_t)K * sizeof(float) + (size_t)16 * nb * 17;
        dim3 grid(N / 16, B * top_k);
        op5_moe_mxfp4_cta16_kernel<<<grid, 256, smem_bytes, stream>>>(
            (const block_mxfp4*)w_experts, x, expert_ids, y, B, top_k, K, N, e_bank
        );
    } else {
        dim3 grid(N, B * top_k);
        op5_moe_mxfp4_fallback_kernel<<<grid, 64, 0, stream>>>(
            (const block_mxfp4*)w_experts, x, expert_ids, y, B, top_k, K, N, e_bank
        );
    }
}
