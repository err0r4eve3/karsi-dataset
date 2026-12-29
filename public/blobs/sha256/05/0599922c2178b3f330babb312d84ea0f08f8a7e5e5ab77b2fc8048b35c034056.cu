// op4_lightning_indexer: Fused Stage1+Stage2 with 128-bit coalesced loads,
// 16-lane sub-group dot products, register Q reuse, and LDS K reuse.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float sub16_sum(float x) {
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 8, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 4, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 2, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 1, 64);
    return x;
}

static __device__ __forceinline__ float wave64_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, 32, 64));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, 16, 64));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, 8, 64));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, 4, 64));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, 2, 64));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, 1, 64));
    return x;
}

static __device__ __forceinline__ float dot8_f32_half(
    float4 qa, float4 qb,
    float2 k01, float2 k23, float2 k45, float2 k67
) {
    float s = qa.x * k01.x;
    s = fmaf(qa.y, k01.y, s);
    s = fmaf(qa.z, k23.x, s);
    s = fmaf(qa.w, k23.y, s);
    s = fmaf(qb.x, k45.x, s);
    s = fmaf(qb.y, k45.y, s);
    s = fmaf(qb.z, k67.x, s);
    s = fmaf(qb.w, k67.y, s);
    return s;
}

// Fallback baseline kernels for non-(H=4, D=128) or unaligned N_kv
__global__ void op4_stage1_fallback_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    int n_q, int N_kv, int H_idx, int D_idx
) {
    int kv = blockIdx.x;
    int qi = blockIdx.y;
    if (kv >= N_kv || qi >= n_q) return;

    int lane = threadIdx.x;
    const half* kr = k_cache + (size_t)kv * D_idx;
    float k0 = (lane < D_idx) ? __half2float(kr[lane]) : 0.0f;
    float k1 = (lane + 64 < D_idx) ? __half2float(kr[lane + 64]) : 0.0f;

    float total = 0.0f;
    for (int h = 0; h < H_idx; ++h) {
        const float* qr = q + ((size_t)qi * H_idx + h) * D_idx;
        float dot = ((lane < D_idx) ? qr[lane] * k0 : 0.0f) +
                    ((lane + 64 < D_idx) ? qr[lane + 64] * k1 : 0.0f);
        for (int offset = 32; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffffffffffffULL, dot, offset, 64);
        }
        if (dot > 0.0f) {
            total += w[(size_t)qi * H_idx + h] * dot;
        }
    }
    if (lane == 0) {
        scores[(size_t)qi * N_kv + kv] = total;
    }
}

__global__ void op4_stage2_fallback_kernel(
    const float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int n_q, int N_kv
) {
    int chunk = blockIdx.x;
    int qi = blockIdx.y;
    int n_chunks = N_kv / 64;
    if (chunk >= n_chunks || qi >= n_q) return;
    int lane = threadIdx.x;
    float v = scores[(size_t)qi * N_kv + chunk * 64 + lane];
    v = wave64_max(v);
    if (lane == 0) {
        chunk_max[(size_t)qi * n_chunks + chunk] = v;
    }
}

// Small-n_q fused kernel: 1 wave64 per CTA, zero LDS, Q pinned in registers across chunks
__global__ __launch_bounds__(64) void op4_fused_small_q_kernel(
    const float* __restrict__ q,      // [n_q, 4, 128]
    const half* __restrict__ k_cache, // [N_kv, 128]
    const float* __restrict__ w,      // [n_q, 4]
    float* __restrict__ scores,       // [n_q, N_kv]
    float* __restrict__ chunk_max,    // [n_q, N_kv / 64]
    int n_q, int N_kv, int n_chunks, int chunks_per_cta
) {
    int chunk_start = blockIdx.x * chunks_per_cta;
    int qi = blockIdx.y;
    if (qi >= n_q || chunk_start >= n_chunks) return;

    int lane = threadIdx.x; // 0..63
    int lane_in_16 = lane & 15;
    int kv_in_wave = lane >> 4;

    const float* wp = w + (size_t)qi * 4;
    float w0 = wp[0];
    float w1 = wp[1];
    float w2 = wp[2];
    float w3 = wp[3];

    const float* qbase = q + (size_t)qi * 512 + lane_in_16 * 8;
    float4 qa0 = *reinterpret_cast<const float4*>(qbase + 0);
    float4 qb0 = *reinterpret_cast<const float4*>(qbase + 4);
    float4 qa1 = *reinterpret_cast<const float4*>(qbase + 128);
    float4 qb1 = *reinterpret_cast<const float4*>(qbase + 132);
    float4 qa2 = *reinterpret_cast<const float4*>(qbase + 256);
    float4 qb2 = *reinterpret_cast<const float4*>(qbase + 260);
    float4 qa3 = *reinterpret_cast<const float4*>(qbase + 384);
    float4 qb3 = *reinterpret_cast<const float4*>(qbase + 388);

    float* scores_row = scores + (size_t)qi * N_kv;
    float* cmax_row = chunk_max + (size_t)qi * n_chunks;

    for (int c = 0; c < chunks_per_cta; ++c) {
        int chunk = chunk_start + c;
        if (chunk >= n_chunks) break;
        int kv_base = chunk * 64;
        float my_score = 0.0f;

        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            int kv = kv_base + kv_in_wave * 16 + t;
            uint4 k_raw = *reinterpret_cast<const uint4*>(k_cache + (size_t)kv * 128 + lane_in_16 * 8);
            const half2* kh = reinterpret_cast<const half2*>(&k_raw);
            float2 k01 = __half22float2(kh[0]);
            float2 k23 = __half22float2(kh[1]);
            float2 k45 = __half22float2(kh[2]);
            float2 k67 = __half22float2(kh[3]);

            float d0 = sub16_sum(dot8_f32_half(qa0, qb0, k01, k23, k45, k67));
            float d1 = sub16_sum(dot8_f32_half(qa1, qb1, k01, k23, k45, k67));
            float d2 = sub16_sum(dot8_f32_half(qa2, qb2, k01, k23, k45, k67));
            float d3 = sub16_sum(dot8_f32_half(qa3, qb3, k01, k23, k45, k67));

            float total = 0.0f;
            if (d0 > 0.0f) total = fmaf(w0, d0, total);
            if (d1 > 0.0f) total = fmaf(w1, d1, total);
            if (d2 > 0.0f) total = fmaf(w2, d2, total);
            if (d3 > 0.0f) total = fmaf(w3, d3, total);

            if (lane_in_16 == t) {
                my_score = total;
            }
        }

        scores_row[kv_base + lane] = my_score;
        float m = wave64_max(my_score);
        if (lane == 0) {
            cmax_row[chunk] = m;
        }
    }
}

// Multi-q fused kernel: 4 wave64s (256 threads) per CTA, BM=8 queries/CTA (2/wave),
// shared K staging in LDS (17.4 KiB) for 8x K reuse and Q pinned in registers across chunks.
__global__ __launch_bounds__(256) void op4_fused_tiled_kernel(
    const float* __restrict__ q,      // [n_q, 4, 128]
    const half* __restrict__ k_cache, // [N_kv, 128]
    const float* __restrict__ w,      // [n_q, 4]
    float* __restrict__ scores,       // [n_q, N_kv]
    float* __restrict__ chunk_max,    // [n_q, N_kv / 64]
    int n_q, int N_kv, int n_chunks, int chunks_per_cta
) {
    __shared__ __align__(16) half smem_k[64][136];

    int tid = threadIdx.x; // 0..255
    int wave = tid >> 6;   // 0..3
    int lane = tid & 63;   // 0..63
    int lane_in_16 = lane & 15;
    int kv_in_wave = lane >> 4;

    int chunk_start = blockIdx.x * chunks_per_cta;
    int qi0 = blockIdx.y * 8 + wave * 2;
    int qi1 = qi0 + 1;
    bool v0 = (qi0 < n_q);
    bool v1 = (qi1 < n_q);

    float w0_0 = 0.0f, w0_1 = 0.0f, w0_2 = 0.0f, w0_3 = 0.0f;
    float4 qa0_0 = make_float4(0, 0, 0, 0), qb0_0 = make_float4(0, 0, 0, 0);
    float4 qa0_1 = make_float4(0, 0, 0, 0), qb0_1 = make_float4(0, 0, 0, 0);
    float4 qa0_2 = make_float4(0, 0, 0, 0), qb0_2 = make_float4(0, 0, 0, 0);
    float4 qa0_3 = make_float4(0, 0, 0, 0), qb0_3 = make_float4(0, 0, 0, 0);

    if (v0) {
        const float* wp = w + (size_t)qi0 * 4;
        w0_0 = wp[0]; w0_1 = wp[1]; w0_2 = wp[2]; w0_3 = wp[3];
        const float* qb = q + (size_t)qi0 * 512 + lane_in_16 * 8;
        qa0_0 = *reinterpret_cast<const float4*>(qb + 0);
        qb0_0 = *reinterpret_cast<const float4*>(qb + 4);
        qa0_1 = *reinterpret_cast<const float4*>(qb + 128);
        qb0_1 = *reinterpret_cast<const float4*>(qb + 132);
        qa0_2 = *reinterpret_cast<const float4*>(qb + 256);
        qb0_2 = *reinterpret_cast<const float4*>(qb + 260);
        qa0_3 = *reinterpret_cast<const float4*>(qb + 384);
        qb0_3 = *reinterpret_cast<const float4*>(qb + 388);
    }

    float w1_0 = 0.0f, w1_1 = 0.0f, w1_2 = 0.0f, w1_3 = 0.0f;
    float4 qa1_0 = make_float4(0, 0, 0, 0), qb1_0 = make_float4(0, 0, 0, 0);
    float4 qa1_1 = make_float4(0, 0, 0, 0), qb1_1 = make_float4(0, 0, 0, 0);
    float4 qa1_2 = make_float4(0, 0, 0, 0), qb1_2 = make_float4(0, 0, 0, 0);
    float4 qa1_3 = make_float4(0, 0, 0, 0), qb1_3 = make_float4(0, 0, 0, 0);

    if (v1) {
        const float* wp = w + (size_t)qi1 * 4;
        w1_0 = wp[0]; w1_1 = wp[1]; w1_2 = wp[2]; w1_3 = wp[3];
        const float* qb = q + (size_t)qi1 * 512 + lane_in_16 * 8;
        qa1_0 = *reinterpret_cast<const float4*>(qb + 0);
        qb1_0 = *reinterpret_cast<const float4*>(qb + 4);
        qa1_1 = *reinterpret_cast<const float4*>(qb + 128);
        qb1_1 = *reinterpret_cast<const float4*>(qb + 132);
        qa1_2 = *reinterpret_cast<const float4*>(qb + 256);
        qb1_2 = *reinterpret_cast<const float4*>(qb + 260);
        qa1_3 = *reinterpret_cast<const float4*>(qb + 384);
        qb1_3 = *reinterpret_cast<const float4*>(qb + 388);
    }

    int load_row_base = tid >> 4; // 0..15
    int load_col_u4 = tid & 15;   // 0..15

    for (int c = 0; c < chunks_per_cta; ++c) {
        int chunk = chunk_start + c;
        if (chunk >= n_chunks) break;
        int kv_base = chunk * 64;

        #pragma unroll
        for (int r = 0; r < 64; r += 16) {
            int row = r + load_row_base;
            uint4 val = *reinterpret_cast<const uint4*>(
                k_cache + (size_t)(kv_base + row) * 128 + load_col_u4 * 8
            );
            *reinterpret_cast<uint4*>(&smem_k[row][load_col_u4 * 8]) = val;
        }
        __syncthreads();

        if (v0 || v1) {
            float my_s0 = 0.0f;
            float my_s1 = 0.0f;

            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                int row = kv_in_wave * 16 + t;
                uint4 k_raw = *reinterpret_cast<const uint4*>(&smem_k[row][lane_in_16 * 8]);
                const half2* kh = reinterpret_cast<const half2*>(&k_raw);
                float2 k01 = __half22float2(kh[0]);
                float2 k23 = __half22float2(kh[1]);
                float2 k45 = __half22float2(kh[2]);
                float2 k67 = __half22float2(kh[3]);

                if (v0) {
                    float d0 = sub16_sum(dot8_f32_half(qa0_0, qb0_0, k01, k23, k45, k67));
                    float d1 = sub16_sum(dot8_f32_half(qa0_1, qb0_1, k01, k23, k45, k67));
                    float d2 = sub16_sum(dot8_f32_half(qa0_2, qb0_2, k01, k23, k45, k67));
                    float d3 = sub16_sum(dot8_f32_half(qa0_3, qb0_3, k01, k23, k45, k67));
                    float tot0 = 0.0f;
                    if (d0 > 0.0f) tot0 = fmaf(w0_0, d0, tot0);
                    if (d1 > 0.0f) tot0 = fmaf(w0_1, d1, tot0);
                    if (d2 > 0.0f) tot0 = fmaf(w0_2, d2, tot0);
                    if (d3 > 0.0f) tot0 = fmaf(w0_3, d3, tot0);
                    if (lane_in_16 == t) my_s0 = tot0;
                }

                if (v1) {
                    float d0 = sub16_sum(dot8_f32_half(qa1_0, qb1_0, k01, k23, k45, k67));
                    float d1 = sub16_sum(dot8_f32_half(qa1_1, qb1_1, k01, k23, k45, k67));
                    float d2 = sub16_sum(dot8_f32_half(qa1_2, qb1_2, k01, k23, k45, k67));
                    float d3 = sub16_sum(dot8_f32_half(qa1_3, qb1_3, k01, k23, k45, k67));
                    float tot1 = 0.0f;
                    if (d0 > 0.0f) tot1 = fmaf(w1_0, d0, tot1);
                    if (d1 > 0.0f) tot1 = fmaf(w1_1, d1, tot1);
                    if (d2 > 0.0f) tot1 = fmaf(w1_2, d2, tot1);
                    if (d3 > 0.0f) tot1 = fmaf(w1_3, d3, tot1);
                    if (lane_in_16 == t) my_s1 = tot1;
                }
            }

            if (v0) {
                scores[(size_t)qi0 * N_kv + kv_base + lane] = my_s0;
                float m0 = wave64_max(my_s0);
                if (lane == 0) {
                    chunk_max[(size_t)qi0 * n_chunks + chunk] = m0;
                }
            }
            if (v1) {
                scores[(size_t)qi1 * N_kv + kv_base + lane] = my_s1;
                float m1 = wave64_max(my_s1);
                if (lane == 0) {
                    chunk_max[(size_t)qi1 * n_chunks + chunk] = m1;
                }
            }
        }
        __syncthreads();
    }
}

void launch_op4_indexer(
    const float* q, const half* k_cache, const float* w,
    float* scores, float* chunk_max,
    int n_q, int N_kv, int H_idx, int D_idx, cudaStream_t stream
) {
    if (H_idx == 4 && D_idx == 128 && (N_kv & 63) == 0 && N_kv > 0 && n_q > 0) {
        int n_chunks = N_kv >> 6;
        if (n_q <= 2) {
            int total_ctas = n_chunks * n_q;
            int chunks_per_cta = 1;
            if (total_ctas > 448) {
                chunks_per_cta = total_ctas / 448;
                if (chunks_per_cta > 8) chunks_per_cta = 8;
            }
            int gx = (n_chunks + chunks_per_cta - 1) / chunks_per_cta;
            dim3 g(gx, n_q);
            op4_fused_small_q_kernel<<<g, 64, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv, n_chunks, chunks_per_cta
            );
        } else {
            int gy = (n_q + 7) >> 3;
            int total_ctas = n_chunks * gy;
            int chunks_per_cta = 1;
            if (total_ctas > 224) {
                chunks_per_cta = total_ctas / 224;
                if (chunks_per_cta > 8) chunks_per_cta = 8;
            }
            int gx = (n_chunks + chunks_per_cta - 1) / chunks_per_cta;
            dim3 g(gx, gy);
            op4_fused_tiled_kernel<<<g, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv, n_chunks, chunks_per_cta
            );
        }
        return;
    }

    dim3 g1(N_kv, n_q);
    op4_stage1_fallback_kernel<<<g1, 64, 0, stream>>>(q, k_cache, w, scores, n_q, N_kv, H_idx, D_idx);
    dim3 g2(N_kv / 64, n_q);
    op4_stage2_fallback_kernel<<<g2, 64, 0, stream>>>(scores, chunk_max, n_q, N_kv);
}
