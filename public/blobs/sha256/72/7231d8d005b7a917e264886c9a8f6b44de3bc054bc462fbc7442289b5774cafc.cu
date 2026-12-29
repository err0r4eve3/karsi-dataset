// op4_lightning_indexer: Fused, vectorized, tiled Wave64 implementation (v3)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float idx_warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

static __device__ __forceinline__ float idx_warp_max64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64));
    }
    return x;
}

static __device__ __forceinline__ float idx_subwarp16_sum(float x) {
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 8, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 4, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 2, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 1, 64);
    return x;
}

// Path 1A: 1 query per CTA, 8 warps (512 threads) per chunk (64 keys -> 2 keys/subwarp)
__global__ __launch_bounds__(512) void op4_fused_1q_per_cta_kernel(
    const float* __restrict__ q,      // [n_q, 4, 128]
    const half* __restrict__ k_cache, // [N_kv, 128]
    const float* __restrict__ w,      // [n_q, 4]
    float* __restrict__ scores,       // [n_q, N_kv]
    float* __restrict__ chunk_max,    // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    int chunk = blockIdx.x;
    int qi = blockIdx.y;
    int n_chunks = N_kv >> 6;
    if (chunk >= n_chunks || qi >= n_q) return;

    int tid = threadIdx.x;         // 0..511
    int warp_id = tid >> 6;        // 0..7
    int lane = tid & 63;           // 0..63
    int subwarp = lane >> 4;       // 0..3
    int sublane = lane & 15;       // 0..15

    int kv0 = (chunk << 6) + (warp_id << 3) + (subwarp << 1);
    int d_off = sublane << 3;

    // Issue both K loads and all Q loads in parallel
    uint4 ku0 = *reinterpret_cast<const uint4*>(k_cache + (size_t)kv0 * 128 + d_off);
    uint4 ku1 = *reinterpret_cast<const uint4*>(k_cache + (size_t)(kv0 + 1) * 128 + d_off);

    float4 qv[4][2];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qr = q + ((size_t)qi * 4 + h) * 128 + d_off;
        qv[h][0] = *reinterpret_cast<const float4*>(qr);
        qv[h][1] = *reinterpret_cast<const float4*>(qr + 4);
    }

    const half2* kh0 = reinterpret_cast<const half2*>(&ku0);
    float2 a01 = __half22float2(kh0[0]);
    float2 a23 = __half22float2(kh0[1]);
    float2 a45 = __half22float2(kh0[2]);
    float2 a67 = __half22float2(kh0[3]);

    const half2* kh1 = reinterpret_cast<const half2*>(&ku1);
    float2 b01 = __half22float2(kh1[0]);
    float2 b23 = __half22float2(kh1[1]);
    float2 b45 = __half22float2(kh1[2]);
    float2 b67 = __half22float2(kh1[3]);

    float total0 = 0.0f;
    float total1 = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float wv = w[(size_t)qi * 4 + h];
        float d0 = qv[h][0].x * a01.x + qv[h][0].y * a01.y + qv[h][0].z * a23.x + qv[h][0].w * a23.y
                 + qv[h][1].x * a45.x + qv[h][1].y * a45.y + qv[h][1].z * a67.x + qv[h][1].w * a67.y;
        float d1 = qv[h][0].x * b01.x + qv[h][0].y * b01.y + qv[h][0].z * b23.x + qv[h][0].w * b23.y
                 + qv[h][1].x * b45.x + qv[h][1].y * b45.y + qv[h][1].z * b67.x + qv[h][1].w * b67.y;
        d0 = idx_subwarp16_sum(d0);
        d1 = idx_subwarp16_sum(d1);
        if (d0 > 0.0f) total0 = fmaf(wv, d0, total0);
        if (d1 > 0.0f) total1 = fmaf(wv, d1, total1);
    }

    __shared__ float S_smem[64];
    if (sublane < 2) {
        S_smem[(warp_id << 3) + (subwarp << 1) + sublane] = (sublane == 0) ? total0 : total1;
    }
    __syncthreads();

    if (tid < 64) {
        float sc = S_smem[tid];
        scores[(size_t)qi * N_kv + (chunk << 6) + tid] = sc;
        float mx = idx_warp_max64(sc);
        if (tid == 0) {
            chunk_max[(size_t)qi * n_chunks + chunk] = mx;
        }
    }
}

// Path 1B: 2..4 queries per CTA, 8 warps (512 threads) per chunk (64 keys -> 2 keys/subwarp)
__global__ __launch_bounds__(512) void op4_fused_multi_small_q_kernel(
    const float* __restrict__ q,      // [n_q, 4, 128]
    const half* __restrict__ k_cache, // [N_kv, 128]
    const float* __restrict__ w,      // [n_q, 4]
    float* __restrict__ scores,       // [n_q, N_kv]
    float* __restrict__ chunk_max,    // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    int chunk = blockIdx.x;
    int n_chunks = N_kv >> 6;
    if (chunk >= n_chunks) return;

    int tid = threadIdx.x;         // 0..511
    int warp_id = tid >> 6;        // 0..7
    int lane = tid & 63;           // 0..63
    int subwarp = lane >> 4;       // 0..3
    int sublane = lane & 15;       // 0..15

    int kv0 = (chunk << 6) + (warp_id << 3) + (subwarp << 1);
    int d_off = sublane << 3;

    uint4 ku0 = *reinterpret_cast<const uint4*>(k_cache + (size_t)kv0 * 128 + d_off);
    uint4 ku1 = *reinterpret_cast<const uint4*>(k_cache + (size_t)(kv0 + 1) * 128 + d_off);

    const half2* kh0 = reinterpret_cast<const half2*>(&ku0);
    float2 a01 = __half22float2(kh0[0]);
    float2 a23 = __half22float2(kh0[1]);
    float2 a45 = __half22float2(kh0[2]);
    float2 a67 = __half22float2(kh0[3]);

    const half2* kh1 = reinterpret_cast<const half2*>(&ku1);
    float2 b01 = __half22float2(kh1[0]);
    float2 b23 = __half22float2(kh1[1]);
    float2 b45 = __half22float2(kh1[2]);
    float2 b67 = __half22float2(kh1[3]);

    __shared__ float S_smem[4][64];

    for (int qi = 0; qi < n_q; ++qi) {
        float total0 = 0.0f;
        float total1 = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float* qr = q + ((size_t)qi * 4 + h) * 128 + d_off;
            float4 qv0 = *reinterpret_cast<const float4*>(qr);
            float4 qv1 = *reinterpret_cast<const float4*>(qr + 4);
            float d0 = qv0.x * a01.x + qv0.y * a01.y + qv0.z * a23.x + qv0.w * a23.y
                     + qv1.x * a45.x + qv1.y * a45.y + qv1.z * a67.x + qv1.w * a67.y;
            float d1 = qv0.x * b01.x + qv0.y * b01.y + qv0.z * b23.x + qv0.w * b23.y
                     + qv1.x * b45.x + qv1.y * b45.y + qv1.z * b67.x + qv1.w * b67.y;
            d0 = idx_subwarp16_sum(d0);
            d1 = idx_subwarp16_sum(d1);
            float wv = w[(size_t)qi * 4 + h];
            if (d0 > 0.0f) total0 = fmaf(wv, d0, total0);
            if (d1 > 0.0f) total1 = fmaf(wv, d1, total1);
        }
        if (sublane < 2) {
            S_smem[qi][(warp_id << 3) + (subwarp << 1) + sublane] = (sublane == 0) ? total0 : total1;
        }
    }
    __syncthreads();

    if (warp_id < n_q) {
        int qi = warp_id;
        float sc = S_smem[qi][lane];
        scores[(size_t)qi * N_kv + (chunk << 6) + lane] = sc;
        float mx = idx_warp_max64(sc);
        if (lane == 0) {
            chunk_max[(size_t)qi * n_chunks + chunk] = mx;
        }
    }
}

// Path 2: Tiled fused Stage 1 + Stage 2, N_WARPS warps (4 queries per warp), BN = 64 (1 chunk)
template <int N_WARPS>
__global__ __launch_bounds__(N_WARPS * 64) void op4_fused_tiled_kernel(
    const float* __restrict__ q,      // [n_q, 4, 128]
    const half* __restrict__ k_cache, // [N_kv, 128]
    const float* __restrict__ w,      // [n_q, 4]
    float* __restrict__ scores,       // [n_q, N_kv]
    float* __restrict__ chunk_max,    // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    constexpr int BM_WARP = 4;
    constexpr int BM = N_WARPS * BM_WARP; // 8, 16, or 32
    constexpr int N_THREADS = N_WARPS * 64;

    int q_blk = blockIdx.x;
    int chunk = blockIdx.y;
    int n_chunks = N_kv >> 6;
    if (chunk >= n_chunks) return;

    int qi_blk = q_blk * BM;
    if (qi_blk >= n_q) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 6;
    int lane = tid & 63;

    __shared__ uint2 K_smem[8][65];
    __shared__ float Q_smem[BM][4][32];

    float acc[BM_WARP][4];
    #pragma unroll
    for (int i = 0; i < BM_WARP; ++i) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            acc[i][h] = 0.0f;
        }
    }

    const half* k_chunk_ptr = k_cache + (size_t)(chunk << 6) * 128;
    constexpr int Q_V4_TOTAL = BM * 32; // BM * 4 * 8

    #pragma unroll 1
    for (int slice = 0; slice < 4; ++slice) {
        int d0 = slice << 5; // 0, 32, 64, 96

        #pragma unroll
        for (int idx = tid; idx < 256; idx += N_THREADS) {
            int k_row = idx >> 2; // 0..63
            int k_c8 = idx & 3;   // 0..3
            uint4 ku = *reinterpret_cast<const uint4*>(k_chunk_ptr + (size_t)k_row * 128 + d0 + (k_c8 << 3));
            const uint2* ku2 = reinterpret_cast<const uint2*>(&ku);
            K_smem[(k_c8 << 1) + 0][k_row] = ku2[0];
            K_smem[(k_c8 << 1) + 1][k_row] = ku2[1];
        }

        #pragma unroll
        for (int idx = tid; idx < Q_V4_TOTAL; idx += N_THREADS) {
            int qh = idx >> 3;
            int c4 = idx & 7;
            int qi_loc = qh >> 2;
            int h = qh & 3;
            int qi_glob = qi_blk + qi_loc;
            float4 qv = (qi_glob < n_q)
                ? *reinterpret_cast<const float4*>(q + ((size_t)qi_glob * 4 + h) * 128 + d0 + (c4 << 2))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(&Q_smem[qi_loc][h][c4 << 2]) = qv;
        }

        __syncthreads();

        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            uint2 kv_u2 = K_smem[g][lane];
            const half2* kh2 = reinterpret_cast<const half2*>(&kv_u2);
            float2 kf0 = __half22float2(kh2[0]);
            float2 kf1 = __half22float2(kh2[1]);

            #pragma unroll
            for (int i = 0; i < BM_WARP; ++i) {
                int qi_loc = warp_id * BM_WARP + i;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float4 qv = *reinterpret_cast<const float4*>(&Q_smem[qi_loc][h][g << 2]);
                    acc[i][h] = fmaf(qv.x, kf0.x, acc[i][h]);
                    acc[i][h] = fmaf(qv.y, kf0.y, acc[i][h]);
                    acc[i][h] = fmaf(qv.z, kf1.x, acc[i][h]);
                    acc[i][h] = fmaf(qv.w, kf1.y, acc[i][h]);
                }
            }
        }

        __syncthreads();
    }

    int kv_glob = (chunk << 6) + lane;
    #pragma unroll
    for (int i = 0; i < BM_WARP; ++i) {
        int qi_glob = qi_blk + warp_id * BM_WARP + i;
        if (qi_glob < n_q) {
            float total = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float d = acc[i][h];
                if (d > 0.0f) {
                    total += w[(size_t)qi_glob * 4 + h] * d;
                }
            }
            scores[(size_t)qi_glob * N_kv + kv_glob] = total;
            float mx = idx_warp_max64(total);
            if (lane == 0) {
                chunk_max[(size_t)qi_glob * n_chunks + chunk] = mx;
            }
        }
    }
}

// Fallback kernels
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
    float total = 0.0f;
    for (int h = 0; h < H_idx; ++h) {
        const float* qr = q + ((size_t)qi * H_idx + h) * D_idx;
        float dot = 0.0f;
        for (int d = lane; d < D_idx; d += 64) {
            dot += qr[d] * __half2float(kr[d]);
        }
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
    float mx = idx_warp_max64(v);
    if (lane == 0) {
        chunk_max[(size_t)qi * n_chunks + chunk] = mx;
    }
}

void launch_op4_indexer(
    const float* q, const half* k_cache, const float* w,
    float* scores, float* chunk_max,
    int n_q, int N_kv, int H_idx, int D_idx, cudaStream_t stream
) {
    if (n_q <= 0 || N_kv <= 0) return;

    bool aligned16 = ((((uintptr_t)q | (uintptr_t)k_cache) & 15) == 0);
    if (H_idx == 4 && D_idx == 128 && (N_kv & 63) == 0 && aligned16) {
        int n_chunks = N_kv >> 6;
        if (n_q == 1 || (n_q <= 4 && n_chunks < 112)) {
            dim3 grid(n_chunks, n_q);
            op4_fused_1q_per_cta_kernel<<<grid, 512, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        } else if (n_q <= 4) {
            dim3 grid(n_chunks, 1);
            op4_fused_multi_small_q_kernel<<<grid, 512, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        } else if (n_q <= 8) {
            dim3 grid((n_q + 7) / 8, n_chunks);
            op4_fused_tiled_kernel<2><<<grid, 128, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        } else if (n_q <= 16) {
            dim3 grid((n_q + 15) / 16, n_chunks);
            op4_fused_tiled_kernel<4><<<grid, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        } else {
            dim3 grid((n_q + 31) / 32, n_chunks);
            op4_fused_tiled_kernel<8><<<grid, 512, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        }
    }

    dim3 g1(N_kv, n_q);
    op4_stage1_fallback_kernel<<<g1, 64, 0, stream>>>(q, k_cache, w, scores, n_q, N_kv, H_idx, D_idx);
    dim3 g2(N_kv / 64, n_q);
    op4_stage2_fallback_kernel<<<g2, 64, 0, stream>>>(scores, chunk_max, n_q, N_kv);
}
