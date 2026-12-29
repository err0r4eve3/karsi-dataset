// op4_lightning_indexer: Fused Stage 1 + Stage 2
// v2: Register-resident Q for n_q=1, full-D LDS Q + zero-bank-conflict s_K for n_q<=8,
//     and 4x64 wave-per-row low-register tiled kernel (BM=16/32) for n_q>8.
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

// Path 1: n_q == 1 — Q resident completely in registers (zero s_q LDS, zero initial barrier)
__global__ __launch_bounds__(256) void op4_fused_nq1_kernel(
    const float* __restrict__ q,       // [1, 4, 128]
    const half* __restrict__ k_cache,  // [N_kv, 128]
    const float* __restrict__ w,       // [1, 4]
    float* __restrict__ scores,        // [1, N_kv]
    float* __restrict__ chunk_max,     // [1, N_kv / 64]
    int N_kv, int chunks_per_cta
) {
    __shared__ float s_scores[4][64];

    const int tid = threadIdx.x;
    const int wave = tid >> 6;       // 0..3
    const int lane64 = tid & 63;     // 0..63
    const int grp = lane64 >> 4;     // 0..3
    const int lane16 = lane64 & 15;  // 0..15

    // Load Q[0, 0..3, lane16*8 + 0..7] into registers
    float4 q0[4], q1[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4* qp = reinterpret_cast<const float4*>(q + (size_t)h * 128 + lane16 * 8);
        q0[h] = qp[0];
        q1[h] = qp[1];
    }
    const float4 wv = *reinterpret_cast<const float4*>(w);

    const int n_chunks = N_kv >> 6;
    const int chunk_start = blockIdx.x * chunks_per_cta;
    const int chunk_end = min(n_chunks, chunk_start + chunks_per_cta);

    for (int chunk = chunk_start; chunk < chunk_end; ++chunk) {
        const int kv_base = chunk * 64 + wave * 16;

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int kv = kv_base + step * 4 + grp;
            const uint4 k_vec = *reinterpret_cast<const uint4*>(
                k_cache + (size_t)kv * 128 + lane16 * 8
            );
            const half2* kh = reinterpret_cast<const half2*>(&k_vec);
            const float2 kf0 = __half22float2(kh[0]);
            const float2 kf1 = __half22float2(kh[1]);
            const float2 kf2 = __half22float2(kh[2]);
            const float2 kf3 = __half22float2(kh[3]);

            float d0 = q0[0].x * kf0.x + q0[0].y * kf0.y + q0[0].z * kf1.x + q0[0].w * kf1.y
                     + q1[0].x * kf2.x + q1[0].y * kf2.y + q1[0].z * kf3.x + q1[0].w * kf3.y;
            float d1 = q0[1].x * kf0.x + q0[1].y * kf0.y + q0[1].z * kf1.x + q0[1].w * kf1.y
                     + q1[1].x * kf2.x + q1[1].y * kf2.y + q1[1].z * kf3.x + q1[1].w * kf3.y;
            float d2 = q0[2].x * kf0.x + q0[2].y * kf0.y + q0[2].z * kf1.x + q0[2].w * kf1.y
                     + q1[2].x * kf2.x + q1[2].y * kf2.y + q1[2].z * kf3.x + q1[2].w * kf3.y;
            float d3 = q0[3].x * kf0.x + q0[3].y * kf0.y + q0[3].z * kf1.x + q0[3].w * kf1.y
                     + q1[3].x * kf2.x + q1[3].y * kf2.y + q1[3].z * kf3.x + q1[3].w * kf3.y;

            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffffffffffULL, d0, off, 64);
                d1 += __shfl_xor_sync(0xffffffffffffffffULL, d1, off, 64);
                d2 += __shfl_xor_sync(0xffffffffffffffffULL, d2, off, 64);
                d3 += __shfl_xor_sync(0xffffffffffffffffULL, d3, off, 64);
            }

            if (lane16 == 0) {
                float total = 0.0f;
                if (d0 > 0.0f) total += wv.x * d0;
                if (d1 > 0.0f) total += wv.y * d1;
                if (d2 > 0.0f) total += wv.z * d2;
                if (d3 > 0.0f) total += wv.w * d3;
                s_scores[wave][step * 4 + grp] = total;
            }
        }

        // Write 64 coalesced floats per wave? Each wave has 16 scores!
        // Combine 4 waves via __syncthreads() so 1 wave writes all 64 coalesced floats + chunk_max
        __syncthreads();
        if (wave == 0) {
            float v = s_scores[lane64 >> 4][lane64 & 15];
            scores[(size_t)chunk * 64 + lane64] = v;
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffULL, v, off, 64));
            }
            if (lane64 == 0) {
                chunk_max[chunk] = v;
            }
        }
        if (chunk + 1 < chunk_end) {
            __syncthreads();
        }
    }
}

// Path 2: 2 <= n_q <= 8 — Full D=128 of Q cached in LDS across chunks_per_cta,
// 4x64 wave-per-row layout (zero dot-product shuffles, zero bank-conflict s_K, direct coalesced stores).
template <int BM>
__global__ __launch_bounds__(256) void op4_fused_small_tiled_kernel(
    const float* __restrict__ q,       // [n_q, 4, 128]
    const half* __restrict__ k_cache,  // [N_kv, 128]
    const float* __restrict__ w,       // [n_q, 4]
    float* __restrict__ scores,        // [n_q, N_kv]
    float* __restrict__ chunk_max,     // [n_q, N_kv / 64]
    int n_q, int N_kv, int chunks_per_cta
) {
    constexpr int TM = BM / 4; // 1 (BM=4) or 2 (BM=8)
    __shared__ float4 s_Q[32][4][BM]; // [d4=0..31][h][m]
    __shared__ float s_K[32][65];     // [d=0..31][n=0..63] padded for 0 bank conflicts
    __shared__ float4 s_W[BM];

    const int tid = threadIdx.x;
    const int ty = tid >> 6; // 0..3 (wave)
    const int tx = tid & 63; // 0..63 (lane64 -> key index within chunk!)

    const int total_q4 = n_q * 128; // n_q * 4 * 32
    for (int idx = tid; idx < total_q4; idx += 256) {
        int m = idx >> 7;
        int rem = idx & 127;
        int h = rem >> 5;
        int d4 = rem & 31;
        s_Q[d4][h][m] = reinterpret_cast<const float4*>(q)[idx];
    }
    if (tid < n_q) {
        s_W[tid] = reinterpret_cast<const float4*>(w)[tid];
    }
    __syncthreads();

    const int n_chunks = N_kv >> 6;
    const int chunk_start = blockIdx.x * chunks_per_cta;
    const int chunk_end = min(n_chunks, chunk_start + chunks_per_cta);

    for (int chunk = chunk_start; chunk < chunk_end; ++chunk) {
        const int kv_base = chunk * 64;
        float acc[TM][4];
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc[tm][h] = 0.0f;
            }
        }

        #pragma unroll 1
        for (int kd4 = 0; kd4 < 32; kd4 += 8) {
            // Load K slice [64, 32] -> 256 uint4s (1 per thread)
            {
                int n = tid >> 2;
                int d8 = tid & 3;
                uint4 kv_u = *reinterpret_cast<const uint4*>(
                    k_cache + (size_t)(kv_base + n) * 128 + kd4 * 4 + d8 * 8
                );
                const half2* kh = reinterpret_cast<const half2*>(&kv_u);
                float2 f0 = __half22float2(kh[0]);
                float2 f1 = __half22float2(kh[1]);
                float2 f2 = __half22float2(kh[2]);
                float2 f3 = __half22float2(kh[3]);
                int d_base = d8 * 8;
                s_K[d_base + 0][n] = f0.x;
                s_K[d_base + 1][n] = f0.y;
                s_K[d_base + 2][n] = f1.x;
                s_K[d_base + 3][n] = f1.y;
                s_K[d_base + 4][n] = f2.x;
                s_K[d_base + 5][n] = f2.y;
                s_K[d_base + 6][n] = f3.x;
                s_K[d_base + 7][n] = f3.y;
            }
            __syncthreads();

            #pragma unroll 2
            for (int ld4 = 0; ld4 < 8; ++ld4) {
                float k0 = s_K[ld4 * 4 + 0][tx];
                float k1 = s_K[ld4 * 4 + 1][tx];
                float k2 = s_K[ld4 * 4 + 2][tx];
                float k3 = s_K[ld4 * 4 + 3][tx];
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    int m = ty + tm * 4;
                    if (m < n_q) {
                        #pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            float4 qv = s_Q[kd4 + ld4][h][m];
                            acc[tm][h] += qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3;
                        }
                    }
                }
            }
            if (kd4 + 8 < 32 || chunk + 1 < chunk_end) {
                __syncthreads();
            }
        }

        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            int m = ty + tm * 4;
            if (m < n_q) {
                float4 wv = s_W[m];
                float s = 0.0f;
                if (acc[tm][0] > 0.0f) s += wv.x * acc[tm][0];
                if (acc[tm][1] > 0.0f) s += wv.y * acc[tm][1];
                if (acc[tm][2] > 0.0f) s += wv.z * acc[tm][2];
                if (acc[tm][3] > 0.0f) s += wv.w * acc[tm][3];
                scores[(size_t)m * N_kv + kv_base + tx] = s;

                float mx = s;
                #pragma unroll
                for (int off = 32; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffULL, mx, off, 64));
                }
                if (tx == 0) {
                    chunk_max[(size_t)m * n_chunks + chunk] = mx;
                }
            }
        }
    }
}

// Path 3: n_q > 8 — 4(M) x 64(N) wave-per-row low-register tiled kernel (BM=16 or BM=32).
// Direct coalesced scores write + wave64 chunk_max (no s_out, no epilogue barrier).
template <int BM>
__global__ __launch_bounds__(256) void op4_fused_tiled_4x64_kernel(
    const float* __restrict__ q,       // [n_q, 4, 128]
    const half* __restrict__ k_cache,  // [N_kv, 128]
    const float* __restrict__ w,       // [n_q, 4]
    float* __restrict__ scores,        // [n_q, N_kv]
    float* __restrict__ chunk_max,     // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    constexpr int TM = BM / 4; // 4 (BM=16) or 8 (BM=32)
    __shared__ float4 s_Q[8][4][BM]; // [d4][h][m] -> broadcast across wave64
    __shared__ float s_K[32][65];    // [d=0..31][n=0..63] -> 0 bank conflicts

    const int tid = threadIdx.x;
    const int ty = tid >> 6; // 0..3 (wave)
    const int tx = tid & 63; // 0..63 (lane64 -> key n)
    const int m_base = blockIdx.y * BM;
    const int chunk = blockIdx.x;
    const int n_chunks = N_kv >> 6;
    const int kv_base = chunk * 64;

    float acc[TM][4];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            acc[tm][h] = 0.0f;
        }
    }

    // Do NOT unroll kd loop to keep MTregisters low (<=64..80 -> high occupancy)
    #pragma unroll 1
    for (int kd = 0; kd < 128; kd += 32) {
        constexpr int Q4_TOTAL = BM * 32;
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
            s_Q[d4][h][m] = qv;
        }

        {
            int n = tid >> 2;
            int d8 = tid & 3;
            uint4 kv_u = *reinterpret_cast<const uint4*>(
                k_cache + (size_t)(kv_base + n) * 128 + kd + d8 * 8
            );
            const half2* kh = reinterpret_cast<const half2*>(&kv_u);
            float2 f0 = __half22float2(kh[0]);
            float2 f1 = __half22float2(kh[1]);
            float2 f2 = __half22float2(kh[2]);
            float2 f3 = __half22float2(kh[3]);
            int d_base = d8 * 8;
            s_K[d_base + 0][n] = f0.x;
            s_K[d_base + 1][n] = f0.y;
            s_K[d_base + 2][n] = f1.x;
            s_K[d_base + 3][n] = f1.y;
            s_K[d_base + 4][n] = f2.x;
            s_K[d_base + 5][n] = f2.y;
            s_K[d_base + 6][n] = f3.x;
            s_K[d_base + 7][n] = f3.y;
        }

        __syncthreads();

        #pragma unroll 2
        for (int d4 = 0; d4 < 8; ++d4) {
            float k0 = s_K[d4 * 4 + 0][tx];
            float k1 = s_K[d4 * 4 + 1][tx];
            float k2 = s_K[d4 * 4 + 2][tx];
            float k3 = s_K[d4 * 4 + 3][tx];
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                int m = ty + tm * 4;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float4 qv = s_Q[d4][h][m];
                    acc[tm][h] += qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3;
                }
            }
        }

        if (kd + 32 < 128) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        int gm = m_base + ty + tm * 4;
        if (gm < n_q) {
            float4 wv = *reinterpret_cast<const float4*>(w + (size_t)gm * 4);
            float s = 0.0f;
            if (acc[tm][0] > 0.0f) s += wv.x * acc[tm][0];
            if (acc[tm][1] > 0.0f) s += wv.y * acc[tm][1];
            if (acc[tm][2] > 0.0f) s += wv.z * acc[tm][2];
            if (acc[tm][3] > 0.0f) s += wv.w * acc[tm][3];
            scores[(size_t)gm * N_kv + kv_base + tx] = s;

            float mx = s;
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffULL, mx, off, 64));
            }
            if (tx == 0) {
                chunk_max[(size_t)gm * n_chunks + chunk] = mx;
            }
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
        if (n_q == 1) {
            int chunks_per_cta = 1;
            if (n_chunks >= 448) chunks_per_cta = 4;
            else if (n_chunks >= 224) chunks_per_cta = 2;
            int grid_x = (n_chunks + chunks_per_cta - 1) / chunks_per_cta;
            op4_fused_nq1_kernel<<<grid_x, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, N_kv, chunks_per_cta);
            return;
        }
        if (n_q <= 8) {
            int chunks_per_cta = 1;
            if (n_chunks >= 448) chunks_per_cta = 4;
            else if (n_chunks >= 224) chunks_per_cta = 2;
            int grid_x = (n_chunks + chunks_per_cta - 1) / chunks_per_cta;
            if (n_q <= 4) {
                op4_fused_small_tiled_kernel<4><<<grid_x, 256, 0, stream>>>(
                    q, k_cache, w, scores, chunk_max, n_q, N_kv, chunks_per_cta);
            } else {
                op4_fused_small_tiled_kernel<8><<<grid_x, 256, 0, stream>>>(
                    q, k_cache, w, scores, chunk_max, n_q, N_kv, chunks_per_cta);
            }
            return;
        }

        if (n_q <= 16 || ((n_q + 31) / 32) * n_chunks < 112) {
            dim3 grid(n_chunks, (n_q + 15) / 16);
            op4_fused_tiled_4x64_kernel<16><<<grid, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv);
        } else {
            dim3 grid(n_chunks, (n_q + 31) / 32);
            op4_fused_tiled_4x64_kernel<32><<<grid, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv);
        }
        return;
    }

    dim3 g1(N_kv, n_q);
    op4_stage1_fallback_kernel<<<g1, 64, 0, stream>>>(q, k_cache, w, scores, n_q, N_kv, H_idx, D_idx);
    dim3 g2(N_kv / 64, n_q);
    op4_stage2_fallback_kernel<<<g2, 64, 0, stream>>>(scores, chunk_max, n_q, N_kv);
}
