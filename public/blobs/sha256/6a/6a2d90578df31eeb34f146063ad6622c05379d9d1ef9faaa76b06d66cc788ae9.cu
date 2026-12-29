// Step 3: Expert-grouped (eid, n_tile) kernel with WSM weight reuse & 4-slot batching for large B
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
    int tile_u4 = (16 * row_bytes) >> 4;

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

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int blk_in_wave = lane >> 4;
    int q_idx = lane & 15;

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

// Expert-grouped CTA16 kernel: loads w_experts[eid, n_base..n_base+15] ONCE per CTA,
// scans expert_ids to batch 4 matching slots at a time, amortizing weight load + dequant 4x..320x.
__global__ __launch_bounds__(256) void op5_moe_mxfp4_grouped_eid_kernel(
    const block_mxfp4* __restrict__ w_experts,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    float* __restrict__ y,
    int B, int top_k, int K, int N, int e_bank
) {
    int n_base = blockIdx.x * 16;
    int eid = blockIdx.y;
    int total_slots = B * top_k;
    if (n_base >= N || eid >= e_bank) return;

    int nb = K / 32;
    int row_bytes = nb * 17;
    int tile_bytes = 16 * row_bytes;
    int tile_u4 = tile_bytes >> 4;
    int k_f4 = K >> 2;

    extern __shared__ uint4 smem_u4[];
    // Layout: [4 * K floats (4 * k_f4 uint4s)] [sw (tile_u4 uint4s)] [matched_slots[512]] [num_matched]
    float* sx_batch = reinterpret_cast<float*>(smem_u4);
    uint8_t* sw = reinterpret_cast<uint8_t*>(smem_u4 + 4 * k_f4);
    int* matched_slots = reinterpret_cast<int*>(sw + tile_bytes);
    int* num_matched_ptr = matched_slots + 512;

    // Load 16 weight rows ONCE into WSM
    const uint4* w_tile_u4 = reinterpret_cast<const uint4*>(
        w_experts + ((size_t)eid * N + n_base) * nb
    );
    uint4* sw_u4 = reinterpret_cast<uint4*>(sw);
    for (int i = threadIdx.x; i < tile_u4; i += 256) {
        sw_u4[i] = w_tile_u4[i];
    }

    if (threadIdx.x == 0) {
        *num_matched_ptr = 0;
    }
    __syncthreads();

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int blk_in_wave = lane >> 4;
    int q_idx = lane & 15;
    int r0 = wid * 4;

    const uint8_t* w0_ptr = sw + (r0 + 0) * row_bytes;
    const uint8_t* w1_ptr = sw + (r0 + 1) * row_bytes;
    const uint8_t* w2_ptr = sw + (r0 + 2) * row_bytes;
    const uint8_t* w3_ptr = sw + (r0 + 3) * row_bytes;

    for (int s_base = 0; s_base < total_slots; s_base += 256) {
        int s = s_base + threadIdx.x;
        bool match = (s < total_slots) && ((expert_ids[s] % e_bank) == eid);
        uint64_t mask = __ballot_sync(0xffffffffffffffffULL, match);
        int warp_cnt = __popcll(mask);
        int warp_off = 0;
        if (lane == 0 && warp_cnt > 0) {
            warp_off = atomicAdd(num_matched_ptr, warp_cnt);
        }
        warp_off = __shfl_sync(0xffffffffffffffffULL, warp_off, 0, 64);
        if (match) {
            uint64_t lower_mask = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
            int lane_rank = __popcll(mask & lower_mask);
            matched_slots[warp_off + lane_rank] = s;
        }
        __syncthreads();

        int count = *num_matched_ptr;
        bool last_chunk = (s_base + 256 >= total_slots);
        int process_limit = last_chunk ? count : (count & ~3);

        for (int m = 0; m < process_limit; m += 4) {
            int m_cnt = count - m;
            if (m_cnt > 4) m_cnt = 4;

            if (m_cnt == 4) {
                int s0 = matched_slots[m + 0];
                int s1 = matched_slots[m + 1];
                int s2 = matched_slots[m + 2];
                int s3 = matched_slots[m + 3];
                const float4* x0_f4 = reinterpret_cast<const float4*>(x + (size_t)(s0 / top_k) * K);
                const float4* x1_f4 = reinterpret_cast<const float4*>(x + (size_t)(s1 / top_k) * K);
                const float4* x2_f4 = reinterpret_cast<const float4*>(x + (size_t)(s2 / top_k) * K);
                const float4* x3_f4 = reinterpret_cast<const float4*>(x + (size_t)(s3 / top_k) * K);
                float4* sx0_f4 = reinterpret_cast<float4*>(sx_batch + 0 * K);
                float4* sx1_f4 = reinterpret_cast<float4*>(sx_batch + 1 * K);
                float4* sx2_f4 = reinterpret_cast<float4*>(sx_batch + 2 * K);
                float4* sx3_f4 = reinterpret_cast<float4*>(sx_batch + 3 * K);
                for (int i = threadIdx.x; i < k_f4; i += 256) {
                    sx0_f4[i] = x0_f4[i];
                    sx1_f4[i] = x1_f4[i];
                    sx2_f4[i] = x2_f4[i];
                    sx3_f4[i] = x3_f4[i];
                }
                __syncthreads();

                float a00 = 0.f, a01 = 0.f, a02 = 0.f, a03 = 0.f;
                float a10 = 0.f, a11 = 0.f, a12 = 0.f, a13 = 0.f;
                float a20 = 0.f, a21 = 0.f, a22 = 0.f, a23 = 0.f;
                float a30 = 0.f, a31 = 0.f, a32 = 0.f, a33 = 0.f;

                for (int ib_base = 0; ib_base < nb; ib_base += 4) {
                    int ib = ib_base + blk_in_wave;
                    int x_off = ib * 32 + q_idx;
                    int b_off = ib * 17;

                    float x0a = sx_batch[0 * K + x_off], x0b = sx_batch[0 * K + x_off + 16];
                    float x1a = sx_batch[1 * K + x_off], x1b = sx_batch[1 * K + x_off + 16];
                    float x2a = sx_batch[2 * K + x_off], x2b = sx_batch[2 * K + x_off + 16];
                    float x3a = sx_batch[3 * K + x_off], x3b = sx_batch[3 * K + x_off + 16];

                    {
                        float d = fast_e8m0_scale(w0_ptr[b_off]);
                        uint8_t q = w0_ptr[b_off + 1 + q_idx];
                        float w0 = d * mxfp4_decode(q & 0x0fu);
                        float w1 = d * mxfp4_decode(q >> 4);
                        a00 += w0 * x0a + w1 * x0b;
                        a01 += w0 * x1a + w1 * x1b;
                        a02 += w0 * x2a + w1 * x2b;
                        a03 += w0 * x3a + w1 * x3b;
                    }
                    {
                        float d = fast_e8m0_scale(w1_ptr[b_off]);
                        uint8_t q = w1_ptr[b_off + 1 + q_idx];
                        float w0 = d * mxfp4_decode(q & 0x0fu);
                        float w1 = d * mxfp4_decode(q >> 4);
                        a10 += w0 * x0a + w1 * x0b;
                        a11 += w0 * x1a + w1 * x1b;
                        a12 += w0 * x2a + w1 * x2b;
                        a13 += w0 * x3a + w1 * x3b;
                    }
                    {
                        float d = fast_e8m0_scale(w2_ptr[b_off]);
                        uint8_t q = w2_ptr[b_off + 1 + q_idx];
                        float w0 = d * mxfp4_decode(q & 0x0fu);
                        float w1 = d * mxfp4_decode(q >> 4);
                        a20 += w0 * x0a + w1 * x0b;
                        a21 += w0 * x1a + w1 * x1b;
                        a22 += w0 * x2a + w1 * x2b;
                        a23 += w0 * x3a + w1 * x3b;
                    }
                    {
                        float d = fast_e8m0_scale(w3_ptr[b_off]);
                        uint8_t q = w3_ptr[b_off + 1 + q_idx];
                        float w0 = d * mxfp4_decode(q & 0x0fu);
                        float w1 = d * mxfp4_decode(q >> 4);
                        a30 += w0 * x0a + w1 * x0b;
                        a31 += w0 * x1a + w1 * x1b;
                        a32 += w0 * x2a + w1 * x2b;
                        a33 += w0 * x3a + w1 * x3b;
                    }
                }

                a00 = moe_warp_sum64(a00); a10 = moe_warp_sum64(a10); a20 = moe_warp_sum64(a20); a30 = moe_warp_sum64(a30);
                a01 = moe_warp_sum64(a01); a11 = moe_warp_sum64(a11); a21 = moe_warp_sum64(a21); a31 = moe_warp_sum64(a31);
                a02 = moe_warp_sum64(a02); a12 = moe_warp_sum64(a12); a22 = moe_warp_sum64(a22); a32 = moe_warp_sum64(a32);
                a03 = moe_warp_sum64(a03); a13 = moe_warp_sum64(a13); a23 = moe_warp_sum64(a23); a33 = moe_warp_sum64(a33);

                if (lane == 0) {
                    *reinterpret_cast<float4*>(y + (size_t)s0 * N + n_base + r0) = make_float4(a00, a10, a20, a30);
                    *reinterpret_cast<float4*>(y + (size_t)s1 * N + n_base + r0) = make_float4(a01, a11, a21, a31);
                    *reinterpret_cast<float4*>(y + (size_t)s2 * N + n_base + r0) = make_float4(a02, a12, a22, a32);
                    *reinterpret_cast<float4*>(y + (size_t)s3 * N + n_base + r0) = make_float4(a03, a13, a23, a33);
                }
                __syncthreads();
            } else {
                for (int j = 0; j < m_cnt; ++j) {
                    int sj = matched_slots[m + j];
                    const float4* xj_f4 = reinterpret_cast<const float4*>(x + (size_t)(sj / top_k) * K);
                    float4* sxj_f4 = reinterpret_cast<float4*>(sx_batch);
                    for (int i = threadIdx.x; i < k_f4; i += 256) {
                        sxj_f4[i] = xj_f4[i];
                    }
                    __syncthreads();

                    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
                    for (int ib_base = 0; ib_base < nb; ib_base += 4) {
                        int ib = ib_base + blk_in_wave;
                        int x_off = ib * 32 + q_idx;
                        float xv0 = sx_batch[x_off];
                        float xv1 = sx_batch[x_off + 16];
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
                    acc0 = moe_warp_sum64(acc0);
                    acc1 = moe_warp_sum64(acc1);
                    acc2 = moe_warp_sum64(acc2);
                    acc3 = moe_warp_sum64(acc3);
                    if (lane == 0) {
                        *reinterpret_cast<float4*>(y + (size_t)sj * N + n_base + r0) = make_float4(acc0, acc1, acc2, acc3);
                    }
                    __syncthreads();
                }
            }
        }

        if (!last_chunk) {
            int rem = count - process_limit;
            if (threadIdx.x < rem) {
                matched_slots[threadIdx.x] = matched_slots[process_limit + threadIdx.x];
            }
            if (threadIdx.x == 0) {
                *num_matched_ptr = rem;
            }
            __syncthreads();
        }
    }
}

void launch_op5_moe_mxfp4(
    const void* w_experts, const float* x, const int32_t* expert_ids, float* y,
    int B, int top_k, int K, int N, int e_bank, cudaStream_t stream
) {
    bool aligned16 = ((((uintptr_t)w_experts | (uintptr_t)x | (uintptr_t)y) & 15u) == 0);
    int total_slots = B * top_k;
    if (aligned16 && K <= 2048 && (K % 128 == 0) && (N % 16 == 0)) {
        int nb = K / 32;
        if (total_slots >= 4 * e_bank && e_bank >= 8 && e_bank <= 64) {
            size_t smem_bytes = (size_t)4 * K * sizeof(float) + (size_t)16 * nb * 17 + 516 * sizeof(int);
            dim3 grid(N / 16, e_bank);
            op5_moe_mxfp4_grouped_eid_kernel<<<grid, 256, smem_bytes, stream>>>(
                (const block_mxfp4*)w_experts, x, expert_ids, y, B, top_k, K, N, e_bank
            );
        } else {
            size_t smem_bytes = (size_t)K * sizeof(float) + (size_t)16 * nb * 17;
            dim3 grid(N / 16, total_slots);
            op5_moe_mxfp4_cta16_kernel<<<grid, 256, smem_bytes, stream>>>(
                (const block_mxfp4*)w_experts, x, expert_ids, y, B, top_k, K, N, e_bank
            );
        }
    } else {
        dim3 grid(N, total_slots);
        op5_moe_mxfp4_fallback_kernel<<<grid, 64, 0, stream>>>(
            (const block_mxfp4*)w_experts, x, expert_ids, y, B, top_k, K, N, e_bank
        );
    }
}
