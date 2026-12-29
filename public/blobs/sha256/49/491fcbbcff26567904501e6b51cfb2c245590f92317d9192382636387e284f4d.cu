// op4_lightning_indexer: Fused Stage 1 + Stage 2 with vectorized 128-bit loads/stores
// Exact dims: H_idx=4, D_idx=128, chunk=64
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float idx_warp_sum64(float x) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

// Fallback baseline kernels for non-(H_idx=4, D_idx=128) or tail elements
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
    float k0 = __half2float(kr[lane]);
    float k1 = __half2float(kr[lane + 64]);

    float total = 0.0f;
    for (int h = 0; h < H_idx; ++h) {
        const float* qr = q + ((size_t)qi * H_idx + h) * D_idx;
        float dot = qr[lane] * k0 + qr[lane + 64] * k1;
        float s = idx_warp_sum64(dot);
        if (s > 0.0f) {
            total += w[(size_t)qi * H_idx + h] * s;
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
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffULL, v, offset, 64));
    }
    if (lane == 0) {
        chunk_max[(size_t)qi * n_chunks + chunk] = v;
    }
}

// Path 1: Small n_q (1..8) — K-bandwidth optimal, 16 lanes per kv (128-bit uint4 K loads),
// Q resident in LDS (or registers for NQ_MAX==1), fused coalesced scores write + chunk_max.
template <int NQ_MAX>
__global__ __launch_bounds__(256) void op4_fused_small_nq_kernel(
    const float* __restrict__ q,       // [n_q, 4, 128]
    const half* __restrict__ k_cache,  // [N_kv, 128]
    const float* __restrict__ w,       // [n_q, 4]
    float* __restrict__ scores,        // [n_q, N_kv]
    float* __restrict__ chunk_max,     // [n_q, N_kv / 64]
    int n_q, int N_kv, int chunks_per_cta
) {
    __shared__ float4 s_q[NQ_MAX][4][2][16];
    __shared__ float s_w[NQ_MAX][4];
    __shared__ float s_scores[NQ_MAX][64];

    const int tid = threadIdx.x;
    const int total_q4 = n_q * 128; // n_q * 4 * 32
    for (int idx = tid; idx < total_q4; idx += 256) {
        int qi = idx >> 7;
        int rem = idx & 127;
        int h = rem >> 5;
        int d4 = rem & 31;
        s_q[qi][h][d4 & 1][d4 >> 1] = reinterpret_cast<const float4*>(q)[idx];
    }
    for (int idx = tid; idx < n_q * 4; idx += 256) {
        s_w[idx >> 2][idx & 3] = w[idx];
    }
    __syncthreads();

    const int n_chunks = N_kv >> 6;
    const int wave = tid >> 6;       // 0..3
    const int lane64 = tid & 63;     // 0..63
    const int grp = lane64 >> 4;     // 0..3 (4 kv per wave per step)
    const int lane16 = lane64 & 15;  // 0..15 (8 halves = 1 uint4 per lane)

    const int chunk_start = blockIdx.x * chunks_per_cta;
    const int chunk_end = min(n_chunks, chunk_start + chunks_per_cta);

    for (int chunk = chunk_start; chunk < chunk_end; ++chunk) {
        const int kv_base = chunk * 64 + wave * 16;

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int kv = kv_base + step * 4 + grp;
            const uint4 k_vec = reinterpret_cast<const uint4*>(
                k_cache + (size_t)kv * 128 + lane16 * 8
            )[0];
            const half2* kh = reinterpret_cast<const half2*>(&k_vec);
            const float2 kf0 = __half22float2(kh[0]);
            const float2 kf1 = __half22float2(kh[1]);
            const float2 kf2 = __half22float2(kh[2]);
            const float2 kf3 = __half22float2(kh[3]);

            for (int qi = 0; qi < n_q; ++qi) {
                float d0, d1, d2, d3;
                {
                    float4 q0 = s_q[qi][0][0][lane16];
                    float4 q1 = s_q[qi][0][1][lane16];
                    d0 = q0.x * kf0.x + q0.y * kf0.y + q0.z * kf1.x + q0.w * kf1.y
                       + q1.x * kf2.x + q1.y * kf2.y + q1.z * kf3.x + q1.w * kf3.y;
                }
                {
                    float4 q0 = s_q[qi][1][0][lane16];
                    float4 q1 = s_q[qi][1][1][lane16];
                    d1 = q0.x * kf0.x + q0.y * kf0.y + q0.z * kf1.x + q0.w * kf1.y
                       + q1.x * kf2.x + q1.y * kf2.y + q1.z * kf3.x + q1.w * kf3.y;
                }
                {
                    float4 q0 = s_q[qi][2][0][lane16];
                    float4 q1 = s_q[qi][2][1][lane16];
                    d2 = q0.x * kf0.x + q0.y * kf0.y + q0.z * kf1.x + q0.w * kf1.y
                       + q1.x * kf2.x + q1.y * kf2.y + q1.z * kf3.x + q1.w * kf3.y;
                }
                {
                    float4 q0 = s_q[qi][3][0][lane16];
                    float4 q1 = s_q[qi][3][1][lane16];
                    d3 = q0.x * kf0.x + q0.y * kf0.y + q0.z * kf1.x + q0.w * kf1.y
                       + q1.x * kf2.x + q1.y * kf2.y + q1.z * kf3.x + q1.w * kf3.y;
                }

                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    d0 += __shfl_xor_sync(0xffffffffffffffffULL, d0, off, 64);
                    d1 += __shfl_xor_sync(0xffffffffffffffffULL, d1, off, 64);
                    d2 += __shfl_xor_sync(0xffffffffffffffffULL, d2, off, 64);
                    d3 += __shfl_xor_sync(0xffffffffffffffffULL, d3, off, 64);
                }

                if (lane16 == 0) {
                    float total = 0.0f;
                    if (d0 > 0.0f) total += s_w[qi][0] * d0;
                    if (d1 > 0.0f) total += s_w[qi][1] * d1;
                    if (d2 > 0.0f) total += s_w[qi][2] * d2;
                    if (d3 > 0.0f) total += s_w[qi][3] * d3;
                    s_scores[qi][wave * 16 + step * 4 + grp] = total;
                }
            }
        }

        __syncthreads();
        for (int qi = wave; qi < n_q; qi += 4) {
            float v = s_scores[qi][lane64];
            scores[(size_t)qi * N_kv + chunk * 64 + lane64] = v;
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffULL, v, off, 64));
            }
            if (lane64 == 0) {
                chunk_max[(size_t)qi * n_chunks + chunk] = v;
            }
        }
        if (chunk + 1 < chunk_end) {
            __syncthreads();
        }
    }
}

// Path 2: Tiled Q x K^T for n_q > 8.
// BM in {16, 32}, BN = 64 (1 chunk), KD = 32, 256 threads = 16(M) x 16(N).
// TM = BM / 16 (1 or 2), TN = 4 (keys tx, tx+16, tx+32, tx+48).
template <int BM>
__global__ __launch_bounds__(256) void op4_fused_tiled_kernel(
    const float* __restrict__ q,       // [n_q, 4, 128]
    const half* __restrict__ k_cache,  // [N_kv, 128]
    const float* __restrict__ w,       // [n_q, 4]
    float* __restrict__ scores,        // [n_q, N_kv]
    float* __restrict__ chunk_max,     // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    constexpr int TM = BM / 16; // 1 or 2
    __shared__ union {
        struct {
            float4 s_Q[8][4][BM]; // [d4][h][m] -> 0 bank conflicts on read across ty
            float4 s_K[8][64];    // [d4][n]
        } tile;
        float s_out[BM][64];
    } smem;

    const int tid = threadIdx.x;
    const int ty = tid >> 4; // 0..15
    const int tx = tid & 15; // 0..15
    const int m_base = blockIdx.y * BM;
    const int chunk = blockIdx.x;
    const int n_chunks = N_kv >> 6;
    const int kv_base = chunk * 64;

    float acc[TM][4][4];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc[tm][tn][h] = 0.0f;
            }
        }
    }

    // Loop over D_idx=128 in KD=32 slices
    #pragma unroll
    for (int kd = 0; kd < 128; kd += 32) {
        // Load Q slice [BM, 4, 32] -> BM * 32 float4s (BM=32 -> 1024 float4s = 4/thread; BM=16 -> 512 = 2/thread)
        constexpr int Q4_TOTAL = BM * 4 * 8;
        #pragma unroll
        for (int idx = tid; idx < Q4_TOTAL; idx += 256) {
            int d4 = idx & 7;
            int h = (idx >> 3) & 3;
            int m = idx >> 5;
            int gm = m_base + m;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gm < n_q) {
                qv = *reinterpret_cast<const float4*>(
                    q + ((size_t)gm * 4 + h) * 128 + kd + d4 * 4
                );
            }
            smem.tile.s_Q[d4][h][m] = qv;
        }

        // Load K slice [64, 32] half -> 256 uint4s = 1 uint4 per thread
        {
            int n = tid >> 2;   // 0..63
            int d8 = tid & 3;   // 0..3
            uint4 kv_u = *reinterpret_cast<const uint4*>(
                k_cache + (size_t)(kv_base + n) * 128 + kd + d8 * 8
            );
            const half2* kh = reinterpret_cast<const half2*>(&kv_u);
            float2 f0 = __half22float2(kh[0]);
            float2 f1 = __half22float2(kh[1]);
            float2 f2 = __half22float2(kh[2]);
            float2 f3 = __half22float2(kh[3]);
            smem.tile.s_K[d8 * 2 + 0][n] = make_float4(f0.x, f0.y, f1.x, f1.y);
            smem.tile.s_K[d8 * 2 + 1][n] = make_float4(f2.x, f2.y, f3.x, f3.y);
        }

        __syncthreads();

        #pragma unroll
        for (int d4 = 0; d4 < 8; ++d4) {
            float4 kv0 = smem.tile.s_K[d4][tx];
            float4 kv1 = smem.tile.s_K[d4][tx + 16];
            float4 kv2 = smem.tile.s_K[d4][tx + 32];
            float4 kv3 = smem.tile.s_K[d4][tx + 48];

            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                int m = ty + tm * 16;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float4 qv = smem.tile.s_Q[d4][h][m];
                    acc[tm][0][h] += qv.x * kv0.x + qv.y * kv0.y + qv.z * kv0.z + qv.w * kv0.w;
                    acc[tm][1][h] += qv.x * kv1.x + qv.y * kv1.y + qv.z * kv1.z + qv.w * kv1.w;
                    acc[tm][2][h] += qv.x * kv2.x + qv.y * kv2.y + qv.z * kv2.z + qv.w * kv2.w;
                    acc[tm][3][h] += qv.x * kv3.x + qv.y * kv3.y + qv.z * kv3.z + qv.w * kv3.w;
                }
            }
        }

        if (kd + 32 < 128) {
            __syncthreads();
        }
    }

    // Apply weights + ReLU, compute chunk_max via 16-lane warp shuffle, stage scores to s_out
    float sc[TM][4];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        int gm = m_base + ty + tm * 16;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        if (gm < n_q) {
            float4 wv = *reinterpret_cast<const float4*>(w + (size_t)gm * 4);
            w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
        }
        float mx = 0.0f;
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
            float s = 0.0f;
            if (acc[tm][tn][0] > 0.0f) s += w0 * acc[tm][tn][0];
            if (acc[tm][tn][1] > 0.0f) s += w1 * acc[tm][tn][1];
            if (acc[tm][tn][2] > 0.0f) s += w2 * acc[tm][tn][2];
            if (acc[tm][tn][3] > 0.0f) s += w3 * acc[tm][tn][3];
            sc[tm][tn] = s;
            mx = (tn == 0) ? s : fmaxf(mx, s);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffULL, mx, off, 64));
        }
        if (tx == 0 && gm < n_q) {
            chunk_max[(size_t)gm * n_chunks + chunk] = mx;
        }
    }

    __syncthreads();

    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        int m = ty + tm * 16;
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
            smem.s_out[m][tx + tn * 16] = sc[tm][tn];
        }
    }

    __syncthreads();

    // Coalesced 128-bit float4 store of scores [BM, 64]
    constexpr int OUT4_TOTAL = (BM * 64) / 4; // 256 for BM=16, 512 for BM=32
    #pragma unroll
    for (int idx4 = tid; idx4 < OUT4_TOTAL; idx4 += 256) {
        int m = idx4 >> 4;
        int n4 = idx4 & 15;
        int gm = m_base + m;
        if (gm < n_q) {
            reinterpret_cast<float4*>(scores + (size_t)gm * N_kv + kv_base)[n4] =
                reinterpret_cast<const float4*>(smem.s_out[m])[n4];
        }
    }
}

void launch_op4_indexer(
    const float* q, const half* k_cache, const float* w,
    float* scores, float* chunk_max,
    int n_q, int N_kv, int H_idx, int D_idx, cudaStream_t stream
) {
    if (H_idx == 4 && D_idx == 128 && (N_kv % 64 == 0) && n_q > 0 && N_kv > 0) {
        int n_chunks = N_kv / 64;
        if (n_q <= 8) {
            int chunks_per_cta = 1;
            if (n_chunks >= 448) {
                chunks_per_cta = 4;
            } else if (n_chunks >= 224) {
                chunks_per_cta = 2;
            }
            int grid_x = (n_chunks + chunks_per_cta - 1) / chunks_per_cta;
            if (n_q == 1) {
                op4_fused_small_nq_kernel<1><<<grid_x, 256, 0, stream>>>(
                    q, k_cache, w, scores, chunk_max, n_q, N_kv, chunks_per_cta);
            } else if (n_q <= 4) {
                op4_fused_small_nq_kernel<4><<<grid_x, 256, 0, stream>>>(
                    q, k_cache, w, scores, chunk_max, n_q, N_kv, chunks_per_cta);
            } else {
                op4_fused_small_nq_kernel<8><<<grid_x, 256, 0, stream>>>(
                    q, k_cache, w, scores, chunk_max, n_q, N_kv, chunks_per_cta);
            }
            return;
        }

        // Choose BM=16 when n_q <= 16 or when BM=32 wouldn't populate enough CTAs
        if (n_q <= 16 || ((n_q + 31) / 32) * n_chunks < 56) {
            dim3 grid(n_chunks, (n_q + 15) / 16);
            op4_fused_tiled_kernel<16><<<grid, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv);
        } else {
            dim3 grid(n_chunks, (n_q + 31) / 32);
            op4_fused_tiled_kernel<32><<<grid, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv);
        }
        return;
    }

    dim3 g1(N_kv, n_q);
    op4_stage1_fallback_kernel<<<g1, 64, 0, stream>>>(q, k_cache, w, scores, n_q, N_kv, H_idx, D_idx);
    dim3 g2(N_kv / 64, n_q);
    op4_stage2_fallback_kernel<<<g2, 64, 0, stream>>>(scores, chunk_max, n_q, N_kv);
}
