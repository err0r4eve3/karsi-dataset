// op4_lightning_indexer: Multi-tier Wave64 fused kernels (q1 prefetch, 4x64/8x64/16x64 small-Q, 32x64/32x128 swizzled LDS)
// Exact dims fast-path: H_idx=4, D_idx=128, N_kv % 64 == 0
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

__global__ void op4_stage1_score_kernel(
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

__global__ void op4_stage2_chunk_max_kernel(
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
    for (int offset = 32; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffULL, v, offset, 64));
    }
    if (lane == 0) {
        chunk_max[(size_t)qi * n_chunks + chunk] = v;
    }
}

__global__ void __launch_bounds__(256) op4_fused_q1_kernel(
    const float* __restrict__ q,       // [1, 4, 128]
    const half* __restrict__ k_cache,  // [N_kv, 128]
    const float* __restrict__ w,       // [1, 4]
    float* __restrict__ scores,        // [1, N_kv]
    float* __restrict__ chunk_max,     // [1, N_kv / 64]
    int N_kv
) {
    int tid = threadIdx.x;
    int chunk = blockIdx.x;
    int n_chunks = N_kv >> 6;
    if (chunk >= n_chunks) return;

    int lane16 = tid & 15;
    int key_in_pass = tid >> 4; // 0..15
    int d_base = lane16 * 8;    // 0, 8, ..., 120

    float4 q0[4], q1[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qp = q + (size_t)h * 128 + d_base;
        q0[h] = *reinterpret_cast<const float4*>(qp);
        q1[h] = *reinterpret_cast<const float4*>(qp + 4);
    }

    float4 wv = *reinterpret_cast<const float4*>(w);
    float w_arr[4] = {wv.x, wv.y, wv.z, wv.w};

    // Prefetch all 4 K rows per thread upfront to overlap global memory latency
    uint4 raw[4];
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int kv = chunk * 64 + step * 16 + key_in_pass;
        raw[step] = *reinterpret_cast<const uint4*>(k_cache + (size_t)kv * 128 + d_base);
    }

    __shared__ float smem_scores[64];

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const half2* h2 = reinterpret_cast<const half2*>(&raw[step]);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);

        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = q0[h].x * f0.x + q0[h].y * f0.y
                      + q0[h].z * f1.x + q0[h].w * f1.y
                      + q1[h].x * f2.x + q1[h].y * f2.y
                      + q1[h].z * f3.x + q1[h].w * f3.y;
            dot += __shfl_xor_sync(0xffffffffffffffffULL, dot, 8, 64);
            dot += __shfl_xor_sync(0xffffffffffffffffULL, dot, 4, 64);
            dot += __shfl_xor_sync(0xffffffffffffffffULL, dot, 2, 64);
            dot += __shfl_xor_sync(0xffffffffffffffffULL, dot, 1, 64);
            if (dot > 0.0f) {
                total += w_arr[h] * dot;
            }
        }
        if (lane16 == 0) {
            smem_scores[step * 16 + key_in_pass] = total;
        }
    }

    __syncthreads();
    if (tid < 64) {
        float v = smem_scores[tid];
        scores[chunk * 64 + tid] = v;
        #pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffULL, v, offset, 64));
        }
        if (tid == 0) {
            chunk_max[chunk] = v;
        }
    }
}

__global__ void __launch_bounds__(256) op4_fused_4x64_kernel(
    const float* __restrict__ q,       // [n_q, 4, 128]
    const half* __restrict__ k_cache,  // [N_kv, 128]
    const float* __restrict__ w,       // [n_q, 4]
    float* __restrict__ scores,        // [n_q, N_kv]
    float* __restrict__ chunk_max,     // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    int tid = threadIdx.x;
    int chunk = blockIdx.x;
    int n_chunks = N_kv >> 6;
    int kv_base = chunk * 64;

    int ty = tid >> 6; // 0..3
    int tx = tid & 63; // 0..63

    __shared__ float Q_smem[16][32];
    __shared__ float K_smem[64][36];

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int q_col4 = (tid & 7) * 4;
    int q_row = tid >> 3; // 0..31
    int kv_local = tid >> 2; // 0..63
    int k_col8 = (tid & 3) * 8;

    #pragma unroll
    for (int k_base = 0; k_base < 128; k_base += 32) {
        if (tid < 128) {
            int qi = q_row >> 2;
            int h = q_row & 3;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi < n_q) {
                v = *reinterpret_cast<const float4*>(
                    q + ((size_t)qi * 4 + h) * 128 + k_base + q_col4
                );
            }
            *reinterpret_cast<float4*>(&Q_smem[q_row][q_col4 ^ ((qi & 7) * 4)]) = v;
        }

        uint4 raw = *reinterpret_cast<const uint4*>(
            k_cache + (size_t)(kv_base + kv_local) * 128 + k_base + k_col8
        );
        const half2* h2 = reinterpret_cast<const half2*>(&raw);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        *reinterpret_cast<float4*>(&K_smem[kv_local][k_col8 + 0]) = make_float4(f0.x, f0.y, f1.x, f1.y);
        *reinterpret_cast<float4*>(&K_smem[kv_local][k_col8 + 4]) = make_float4(f2.x, f2.y, f3.x, f3.y);

        __syncthreads();

        if (ty < n_q) {
            int q_swz = (ty & 7) * 4;
            #pragma unroll
            for (int k = 0; k < 32; k += 4) {
                float4 kv = *reinterpret_cast<const float4*>(&K_smem[tx][k]);
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float4 qv = *reinterpret_cast<const float4*>(&Q_smem[ty * 4 + h][k ^ q_swz]);
                    acc[h] += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                }
            }
        }

        __syncthreads();
    }

    if (ty < n_q) {
        float4 wv = *reinterpret_cast<const float4*>(w + (size_t)ty * 4);
        float s = (acc[0] > 0.0f ? wv.x * acc[0] : 0.0f)
                + (acc[1] > 0.0f ? wv.y * acc[1] : 0.0f)
                + (acc[2] > 0.0f ? wv.z * acc[2] : 0.0f)
                + (acc[3] > 0.0f ? wv.w * acc[3] : 0.0f);
        scores[(size_t)ty * N_kv + kv_base + tx] = s;
        #pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) {
            s = fmaxf(s, __shfl_xor_sync(0xffffffffffffffffULL, s, offset, 64));
        }
        if (tx == 0) {
            chunk_max[(size_t)ty * n_chunks + chunk] = s;
        }
    }
}

__global__ void __launch_bounds__(256) op4_fused_8x64_kernel(
    const float* __restrict__ q,       // [n_q, 4, 128]
    const half* __restrict__ k_cache,  // [N_kv, 128]
    const float* __restrict__ w,       // [n_q, 4]
    float* __restrict__ scores,        // [n_q, N_kv]
    float* __restrict__ chunk_max,     // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    int tid = threadIdx.x;
    int chunk = blockIdx.x;
    int n_chunks = N_kv >> 6;
    int kv_base = chunk * 64;

    int ty = tid >> 5; // 0..7
    int tx = tid & 31; // 0..31
    int kv_l_base = tx * 2;

    __shared__ float Q_smem[32][32];
    __shared__ float K_smem[32][64];

    float acc[4][2];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        acc[h][0] = 0.0f;
        acc[h][1] = 0.0f;
    }

    int q_col4 = (tid & 7) * 4;
    int q_row = tid >> 3; // 0..31
    int kv_local = tid >> 2; // 0..63
    int k_col8 = (tid & 3) * 8;

    #pragma unroll
    for (int k_base = 0; k_base < 128; k_base += 32) {
        int qi = q_row >> 2;
        int h = q_row & 3;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qi < n_q) {
            v = *reinterpret_cast<const float4*>(
                q + ((size_t)qi * 4 + h) * 128 + k_base + q_col4
            );
        }
        *reinterpret_cast<float4*>(&Q_smem[q_row][q_col4 ^ ((qi & 7) * 4)]) = v;

        uint4 raw = *reinterpret_cast<const uint4*>(
            k_cache + (size_t)(kv_base + kv_local) * 128 + k_base + k_col8
        );
        const half2* h2 = reinterpret_cast<const half2*>(&raw);
        int k_swz = ((k_col8 >> 3) & 3) * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f2 = __half22float2(h2[i]);
            K_smem[k_col8 + i * 2 + 0][kv_local ^ k_swz] = f2.x;
            K_smem[k_col8 + i * 2 + 1][kv_local ^ k_swz] = f2.y;
        }

        __syncthreads();

        if (ty < n_q) {
            int q_swz = (ty & 7) * 4;
            #pragma unroll
            for (int k = 0; k < 32; k += 4) {
                int k_rd_swz = ((k >> 3) & 3) * 8;
                float4 qv[4];
                #pragma unroll
                for (int hh = 0; hh < 4; ++hh) {
                    qv[hh] = *reinterpret_cast<const float4*>(&Q_smem[ty * 4 + hh][k ^ q_swz]);
                }
                float2 kv0 = *reinterpret_cast<const float2*>(&K_smem[k + 0][kv_l_base ^ k_rd_swz]);
                float2 kv1 = *reinterpret_cast<const float2*>(&K_smem[k + 1][kv_l_base ^ k_rd_swz]);
                float2 kv2 = *reinterpret_cast<const float2*>(&K_smem[k + 2][kv_l_base ^ k_rd_swz]);
                float2 kv3 = *reinterpret_cast<const float2*>(&K_smem[k + 3][kv_l_base ^ k_rd_swz]);

                #pragma unroll
                for (int hh = 0; hh < 4; ++hh) {
                    acc[hh][0] += qv[hh].x * kv0.x + qv[hh].y * kv1.x + qv[hh].z * kv2.x + qv[hh].w * kv3.x;
                    acc[hh][1] += qv[hh].x * kv0.y + qv[hh].y * kv1.y + qv[hh].z * kv2.y + qv[hh].w * kv3.y;
                }
            }
        }

        __syncthreads();
    }

    if (ty < n_q) {
        float4 wv = *reinterpret_cast<const float4*>(w + (size_t)ty * 4);
        float s0 = (acc[0][0] > 0.0f ? wv.x * acc[0][0] : 0.0f)
                 + (acc[1][0] > 0.0f ? wv.y * acc[1][0] : 0.0f)
                 + (acc[2][0] > 0.0f ? wv.z * acc[2][0] : 0.0f)
                 + (acc[3][0] > 0.0f ? wv.w * acc[3][0] : 0.0f);
        float s1 = (acc[0][1] > 0.0f ? wv.x * acc[0][1] : 0.0f)
                 + (acc[1][1] > 0.0f ? wv.y * acc[1][1] : 0.0f)
                 + (acc[2][1] > 0.0f ? wv.z * acc[2][1] : 0.0f)
                 + (acc[3][1] > 0.0f ? wv.w * acc[3][1] : 0.0f);

        *reinterpret_cast<float2*>(scores + (size_t)ty * N_kv + kv_base + kv_l_base) = make_float2(s0, s1);

        float m = fmaxf(s0, s1);
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 16, 64));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 8, 64));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 4, 64));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 2, 64));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 1, 64));
        if (tx == 0) {
            chunk_max[(size_t)ty * n_chunks + chunk] = m;
        }
    }
}

__global__ void __launch_bounds__(256) op4_fused_16x64_kernel(
    const float* __restrict__ q,       // [n_q, 4, 128]
    const half* __restrict__ k_cache,  // [N_kv, 128]
    const float* __restrict__ w,       // [n_q, 4]
    float* __restrict__ scores,        // [n_q, N_kv]
    float* __restrict__ chunk_max,     // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    int tid = threadIdx.x;
    int chunk = blockIdx.x;
    int n_chunks = N_kv >> 6;
    int kv_base = chunk * 64;

    int ty = tid >> 4; // 0..15
    int tx = tid & 15; // 0..15
    int kv_l_base = tx * 4;

    __shared__ float Q_smem[64][32];
    __shared__ float K_smem[32][64];

    float acc[4][4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[h][j] = 0.0f;
        }
    }

    int q_col4 = (tid & 7) * 4;
    int q_row_base = tid >> 3; // 0..31
    int kv_local = tid >> 2;   // 0..63
    int k_col8 = (tid & 3) * 8;

    #pragma unroll
    for (int k_base = 0; k_base < 128; k_base += 32) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int row = r * 32 + q_row_base;
            int qi = row >> 2;
            int h = row & 3;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi < n_q) {
                v = *reinterpret_cast<const float4*>(
                    q + ((size_t)qi * 4 + h) * 128 + k_base + q_col4
                );
            }
            *reinterpret_cast<float4*>(&Q_smem[row][q_col4 ^ ((qi & 7) * 4)]) = v;
        }

        uint4 raw = *reinterpret_cast<const uint4*>(
            k_cache + (size_t)(kv_base + kv_local) * 128 + k_base + k_col8
        );
        const half2* h2 = reinterpret_cast<const half2*>(&raw);
        int k_swz = ((k_col8 >> 3) & 3) * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f2 = __half22float2(h2[i]);
            K_smem[k_col8 + i * 2 + 0][kv_local ^ k_swz] = f2.x;
            K_smem[k_col8 + i * 2 + 1][kv_local ^ k_swz] = f2.y;
        }

        __syncthreads();

        if (ty < n_q) {
            int q_swz = (ty & 7) * 4;
            #pragma unroll
            for (int k = 0; k < 32; k += 4) {
                int k_rd_swz = ((k >> 3) & 3) * 8;
                float4 qv[4];
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    qv[h] = *reinterpret_cast<const float4*>(&Q_smem[ty * 4 + h][k ^ q_swz]);
                }
                float4 kv0 = *reinterpret_cast<const float4*>(&K_smem[k + 0][kv_l_base ^ k_rd_swz]);
                float4 kv1 = *reinterpret_cast<const float4*>(&K_smem[k + 1][kv_l_base ^ k_rd_swz]);
                float4 kv2 = *reinterpret_cast<const float4*>(&K_smem[k + 2][kv_l_base ^ k_rd_swz]);
                float4 kv3 = *reinterpret_cast<const float4*>(&K_smem[k + 3][kv_l_base ^ k_rd_swz]);

                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    acc[h][0] += qv[h].x * kv0.x + qv[h].y * kv1.x + qv[h].z * kv2.x + qv[h].w * kv3.x;
                    acc[h][1] += qv[h].x * kv0.y + qv[h].y * kv1.y + qv[h].z * kv2.y + qv[h].w * kv3.y;
                    acc[h][2] += qv[h].x * kv0.z + qv[h].y * kv1.z + qv[h].z * kv2.z + qv[h].w * kv3.z;
                    acc[h][3] += qv[h].x * kv0.w + qv[h].y * kv1.w + qv[h].z * kv2.w + qv[h].w * kv3.w;
                }
            }
        }

        __syncthreads();
    }

    if (ty < n_q) {
        float4 wv = *reinterpret_cast<const float4*>(w + (size_t)ty * 4);
        float s0 = (acc[0][0] > 0.0f ? wv.x * acc[0][0] : 0.0f)
                 + (acc[1][0] > 0.0f ? wv.y * acc[1][0] : 0.0f)
                 + (acc[2][0] > 0.0f ? wv.z * acc[2][0] : 0.0f)
                 + (acc[3][0] > 0.0f ? wv.w * acc[3][0] : 0.0f);
        float s1 = (acc[0][1] > 0.0f ? wv.x * acc[0][1] : 0.0f)
                 + (acc[1][1] > 0.0f ? wv.y * acc[1][1] : 0.0f)
                 + (acc[2][1] > 0.0f ? wv.z * acc[2][1] : 0.0f)
                 + (acc[3][1] > 0.0f ? wv.w * acc[3][1] : 0.0f);
        float s2 = (acc[0][2] > 0.0f ? wv.x * acc[0][2] : 0.0f)
                 + (acc[1][2] > 0.0f ? wv.y * acc[1][2] : 0.0f)
                 + (acc[2][2] > 0.0f ? wv.z * acc[2][2] : 0.0f)
                 + (acc[3][2] > 0.0f ? wv.w * acc[3][2] : 0.0f);
        float s3 = (acc[0][3] > 0.0f ? wv.x * acc[0][3] : 0.0f)
                 + (acc[1][3] > 0.0f ? wv.y * acc[1][3] : 0.0f)
                 + (acc[2][3] > 0.0f ? wv.z * acc[2][3] : 0.0f)
                 + (acc[3][3] > 0.0f ? wv.w * acc[3][3] : 0.0f);

        *reinterpret_cast<float4*>(scores + (size_t)ty * N_kv + kv_base + kv_l_base) =
            make_float4(s0, s1, s2, s3);

        float m = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 8, 64));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 4, 64));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 2, 64));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 1, 64));
        if (tx == 0) {
            chunk_max[(size_t)ty * n_chunks + chunk] = m;
        }
    }
}

__global__ void __launch_bounds__(256) op4_fused_tiled_32x64_kernel(
    const float* __restrict__ q,       // [n_q, 4, 128]
    const half* __restrict__ k_cache,  // [N_kv, 128]
    const float* __restrict__ w,       // [n_q, 4]
    float* __restrict__ scores,        // [n_q, N_kv]
    float* __restrict__ chunk_max,     // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    int tid = threadIdx.x;
    int chunk = blockIdx.x;
    int n_chunks = N_kv >> 6;
    int q_base = blockIdx.y * 32;
    int kv_base = chunk * 64;

    int ty = tid >> 4; // 0..15
    int tx = tid & 15; // 0..15
    int q_l0 = ty;
    int q_l1 = ty + 16;
    int kv_l_base = tx * 4;

    __shared__ float Q_smem[128][32];
    __shared__ float K_smem[32][64];

    float acc0[4][4];
    float acc1[4][4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc0[h][j] = 0.0f;
            acc1[h][j] = 0.0f;
        }
    }

    int q_col4 = (tid & 7) * 4;
    int q_row_base = tid >> 3; // 0..31
    int kv_local = tid >> 2;   // 0..63
    int k_col8 = (tid & 3) * 8;

    #pragma unroll
    for (int k_base = 0; k_base < 128; k_base += 32) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = r * 32 + q_row_base;
            int q_local = row >> 2;
            int h = row & 3;
            int qi = q_base + q_local;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi < n_q) {
                v = *reinterpret_cast<const float4*>(
                    q + ((size_t)qi * 4 + h) * 128 + k_base + q_col4
                );
            }
            *reinterpret_cast<float4*>(&Q_smem[row][q_col4 ^ ((q_local & 7) * 4)]) = v;
        }

        uint4 raw = *reinterpret_cast<const uint4*>(
            k_cache + (size_t)(kv_base + kv_local) * 128 + k_base + k_col8
        );
        const half2* h2 = reinterpret_cast<const half2*>(&raw);
        int k_swz = ((k_col8 >> 3) & 3) * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f2 = __half22float2(h2[i]);
            K_smem[k_col8 + i * 2 + 0][kv_local ^ k_swz] = f2.x;
            K_smem[k_col8 + i * 2 + 1][kv_local ^ k_swz] = f2.y;
        }

        __syncthreads();

        int q_swz = (ty & 7) * 4;
        #pragma unroll
        for (int k = 0; k < 32; k += 4) {
            int k_rd_swz = ((k >> 3) & 3) * 8;
            float4 qv0[4], qv1[4];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                qv0[h] = *reinterpret_cast<const float4*>(&Q_smem[q_l0 * 4 + h][k ^ q_swz]);
                qv1[h] = *reinterpret_cast<const float4*>(&Q_smem[q_l1 * 4 + h][k ^ q_swz]);
            }
            float4 kv0 = *reinterpret_cast<const float4*>(&K_smem[k + 0][kv_l_base ^ k_rd_swz]);
            float4 kv1 = *reinterpret_cast<const float4*>(&K_smem[k + 1][kv_l_base ^ k_rd_swz]);
            float4 kv2 = *reinterpret_cast<const float4*>(&K_smem[k + 2][kv_l_base ^ k_rd_swz]);
            float4 kv3 = *reinterpret_cast<const float4*>(&K_smem[k + 3][kv_l_base ^ k_rd_swz]);

            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc0[h][0] += qv0[h].x * kv0.x + qv0[h].y * kv1.x + qv0[h].z * kv2.x + qv0[h].w * kv3.x;
                acc0[h][1] += qv0[h].x * kv0.y + qv0[h].y * kv1.y + qv0[h].z * kv2.y + qv0[h].w * kv3.y;
                acc0[h][2] += qv0[h].x * kv0.z + qv0[h].y * kv1.z + qv0[h].z * kv2.z + qv0[h].w * kv3.z;
                acc0[h][3] += qv0[h].x * kv0.w + qv0[h].y * kv1.w + qv0[h].z * kv2.w + qv0[h].w * kv3.w;

                acc1[h][0] += qv1[h].x * kv0.x + qv1[h].y * kv1.x + qv1[h].z * kv2.x + qv1[h].w * kv3.x;
                acc1[h][1] += qv1[h].x * kv0.y + qv1[h].y * kv1.y + qv1[h].z * kv2.y + qv1[h].w * kv3.y;
                acc1[h][2] += qv1[h].x * kv0.z + qv1[h].y * kv1.z + qv1[h].z * kv2.z + qv1[h].w * kv3.z;
                acc1[h][3] += qv1[h].x * kv0.w + qv1[h].y * kv1.w + qv1[h].z * kv2.w + qv1[h].w * kv3.w;
            }
        }

        __syncthreads();
    }

    int qi0 = q_base + q_l0;
    int qi1 = q_base + q_l1;

    if (qi0 < n_q) {
        float4 wv0 = *reinterpret_cast<const float4*>(w + (size_t)qi0 * 4);
        float s0_0 = (acc0[0][0] > 0.0f ? wv0.x * acc0[0][0] : 0.0f)
                   + (acc0[1][0] > 0.0f ? wv0.y * acc0[1][0] : 0.0f)
                   + (acc0[2][0] > 0.0f ? wv0.z * acc0[2][0] : 0.0f)
                   + (acc0[3][0] > 0.0f ? wv0.w * acc0[3][0] : 0.0f);
        float s0_1 = (acc0[0][1] > 0.0f ? wv0.x * acc0[0][1] : 0.0f)
                   + (acc0[1][1] > 0.0f ? wv0.y * acc0[1][1] : 0.0f)
                   + (acc0[2][1] > 0.0f ? wv0.z * acc0[2][1] : 0.0f)
                   + (acc0[3][1] > 0.0f ? wv0.w * acc0[3][1] : 0.0f);
        float s0_2 = (acc0[0][2] > 0.0f ? wv0.x * acc0[0][2] : 0.0f)
                   + (acc0[1][2] > 0.0f ? wv0.y * acc0[1][2] : 0.0f)
                   + (acc0[2][2] > 0.0f ? wv0.z * acc0[2][2] : 0.0f)
                   + (acc0[3][2] > 0.0f ? wv0.w * acc0[3][2] : 0.0f);
        float s0_3 = (acc0[0][3] > 0.0f ? wv0.x * acc0[0][3] : 0.0f)
                   + (acc0[1][3] > 0.0f ? wv0.y * acc0[1][3] : 0.0f)
                   + (acc0[2][3] > 0.0f ? wv0.z * acc0[2][3] : 0.0f)
                   + (acc0[3][3] > 0.0f ? wv0.w * acc0[3][3] : 0.0f);

        *reinterpret_cast<float4*>(scores + (size_t)qi0 * N_kv + kv_base + kv_l_base) =
            make_float4(s0_0, s0_1, s0_2, s0_3);

        float m0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s0_2, s0_3));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffffffffffULL, m0, 8, 64));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffffffffffULL, m0, 4, 64));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffffffffffULL, m0, 2, 64));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffffffffffULL, m0, 1, 64));
        if (tx == 0) {
            chunk_max[(size_t)qi0 * n_chunks + chunk] = m0;
        }
    }

    if (qi1 < n_q) {
        float4 wv1 = *reinterpret_cast<const float4*>(w + (size_t)qi1 * 4);
        float s1_0 = (acc1[0][0] > 0.0f ? wv1.x * acc1[0][0] : 0.0f)
                   + (acc1[1][0] > 0.0f ? wv1.y * acc1[1][0] : 0.0f)
                   + (acc1[2][0] > 0.0f ? wv1.z * acc1[2][0] : 0.0f)
                   + (acc1[3][0] > 0.0f ? wv1.w * acc1[3][0] : 0.0f);
        float s1_1 = (acc1[0][1] > 0.0f ? wv1.x * acc1[0][1] : 0.0f)
                   + (acc1[1][1] > 0.0f ? wv1.y * acc1[1][1] : 0.0f)
                   + (acc1[2][1] > 0.0f ? wv1.z * acc1[2][1] : 0.0f)
                   + (acc1[3][1] > 0.0f ? wv1.w * acc1[3][1] : 0.0f);
        float s1_2 = (acc1[0][2] > 0.0f ? wv1.x * acc1[0][2] : 0.0f)
                   + (acc1[1][2] > 0.0f ? wv1.y * acc1[1][2] : 0.0f)
                   + (acc1[2][2] > 0.0f ? wv1.z * acc1[2][2] : 0.0f)
                   + (acc1[3][2] > 0.0f ? wv1.w * acc1[3][2] : 0.0f);
        float s1_3 = (acc1[0][3] > 0.0f ? wv1.x * acc1[0][3] : 0.0f)
                   + (acc1[1][3] > 0.0f ? wv1.y * acc1[1][3] : 0.0f)
                   + (acc1[2][3] > 0.0f ? wv1.z * acc1[2][3] : 0.0f)
                   + (acc1[3][3] > 0.0f ? wv1.w * acc1[3][3] : 0.0f);

        *reinterpret_cast<float4*>(scores + (size_t)qi1 * N_kv + kv_base + kv_l_base) =
            make_float4(s1_0, s1_1, s1_2, s1_3);

        float m1 = fmaxf(fmaxf(s1_0, s1_1), fmaxf(s1_2, s1_3));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffffffffffULL, m1, 8, 64));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffffffffffULL, m1, 4, 64));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffffffffffULL, m1, 2, 64));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffffffffffULL, m1, 1, 64));
        if (tx == 0) {
            chunk_max[(size_t)qi1 * n_chunks + chunk] = m1;
        }
    }
}

__global__ void __launch_bounds__(512) op4_fused_tiled_32x128_kernel(
    const float* __restrict__ q,       // [n_q, 4, 128]
    const half* __restrict__ k_cache,  // [N_kv, 128]
    const float* __restrict__ w,       // [n_q, 4]
    float* __restrict__ scores,        // [n_q, N_kv]
    float* __restrict__ chunk_max,     // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    int tid = threadIdx.x;
    int chunk2 = blockIdx.x;
    int n_chunks = N_kv >> 6;
    int q_base = blockIdx.y * 32;
    int kv_base = chunk2 * 128;

    int ty = tid >> 5; // 0..15
    int tx = tid & 31; // 0..31
    int q_l0 = ty;
    int q_l1 = ty + 16;
    int kv_l_base = tx * 4;

    __shared__ float Q_smem[128][32];
    __shared__ float K_smem[32][128];

    float acc0[4][4];
    float acc1[4][4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc0[h][j] = 0.0f;
            acc1[h][j] = 0.0f;
        }
    }

    int q_col4 = (tid & 7) * 4;
    int q_row_base = tid >> 3; // 0..63
    int kv_local = tid >> 2;   // 0..127
    int k_col8 = (tid & 3) * 8;

    #pragma unroll
    for (int k_base = 0; k_base < 128; k_base += 32) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int row = r * 64 + q_row_base;
            int q_local = row >> 2;
            int h = row & 3;
            int qi = q_base + q_local;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi < n_q) {
                v = *reinterpret_cast<const float4*>(
                    q + ((size_t)qi * 4 + h) * 128 + k_base + q_col4
                );
            }
            *reinterpret_cast<float4*>(&Q_smem[row][q_col4 ^ ((q_local & 7) * 4)]) = v;
        }

        uint4 raw = *reinterpret_cast<const uint4*>(
            k_cache + (size_t)(kv_base + kv_local) * 128 + k_base + k_col8
        );
        const half2* h2 = reinterpret_cast<const half2*>(&raw);
        int k_swz = ((k_col8 >> 3) & 3) * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f2 = __half22float2(h2[i]);
            K_smem[k_col8 + i * 2 + 0][kv_local ^ k_swz] = f2.x;
            K_smem[k_col8 + i * 2 + 1][kv_local ^ k_swz] = f2.y;
        }

        __syncthreads();

        int q_swz = (ty & 7) * 4;
        #pragma unroll
        for (int k = 0; k < 32; k += 4) {
            int k_rd_swz = ((k >> 3) & 3) * 8;
            float4 qv0[4], qv1[4];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                qv0[h] = *reinterpret_cast<const float4*>(&Q_smem[q_l0 * 4 + h][k ^ q_swz]);
                qv1[h] = *reinterpret_cast<const float4*>(&Q_smem[q_l1 * 4 + h][k ^ q_swz]);
            }
            float4 kv0 = *reinterpret_cast<const float4*>(&K_smem[k + 0][kv_l_base ^ k_rd_swz]);
            float4 kv1 = *reinterpret_cast<const float4*>(&K_smem[k + 1][kv_l_base ^ k_rd_swz]);
            float4 kv2 = *reinterpret_cast<const float4*>(&K_smem[k + 2][kv_l_base ^ k_rd_swz]);
            float4 kv3 = *reinterpret_cast<const float4*>(&K_smem[k + 3][kv_l_base ^ k_rd_swz]);

            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc0[h][0] += qv0[h].x * kv0.x + qv0[h].y * kv1.x + qv0[h].z * kv2.x + qv0[h].w * kv3.x;
                acc0[h][1] += qv0[h].x * kv0.y + qv0[h].y * kv1.y + qv0[h].z * kv2.y + qv0[h].w * kv3.y;
                acc0[h][2] += qv0[h].x * kv0.z + qv0[h].y * kv1.z + qv0[h].z * kv2.z + qv0[h].w * kv3.z;
                acc0[h][3] += qv0[h].x * kv0.w + qv0[h].y * kv1.w + qv0[h].z * kv2.w + qv0[h].w * kv3.w;

                acc1[h][0] += qv1[h].x * kv0.x + qv1[h].y * kv1.x + qv1[h].z * kv2.x + qv1[h].w * kv3.x;
                acc1[h][1] += qv1[h].x * kv0.y + qv1[h].y * kv1.y + qv1[h].z * kv2.y + qv1[h].w * kv3.y;
                acc1[h][2] += qv1[h].x * kv0.z + qv1[h].y * kv1.z + qv1[h].z * kv2.z + qv1[h].w * kv3.z;
                acc1[h][3] += qv1[h].x * kv0.w + qv1[h].y * kv1.w + qv1[h].z * kv2.w + qv1[h].w * kv3.w;
            }
        }

        __syncthreads();
    }

    int qi0 = q_base + q_l0;
    int qi1 = q_base + q_l1;
    int sub_chunk = chunk2 * 2 + (tx >> 4);

    if (qi0 < n_q) {
        float4 wv0 = *reinterpret_cast<const float4*>(w + (size_t)qi0 * 4);
        float s0_0 = (acc0[0][0] > 0.0f ? wv0.x * acc0[0][0] : 0.0f)
                   + (acc0[1][0] > 0.0f ? wv0.y * acc0[1][0] : 0.0f)
                   + (acc0[2][0] > 0.0f ? wv0.z * acc0[2][0] : 0.0f)
                   + (acc0[3][0] > 0.0f ? wv0.w * acc0[3][0] : 0.0f);
        float s0_1 = (acc0[0][1] > 0.0f ? wv0.x * acc0[0][1] : 0.0f)
                   + (acc0[1][1] > 0.0f ? wv0.y * acc0[1][1] : 0.0f)
                   + (acc0[2][1] > 0.0f ? wv0.z * acc0[2][1] : 0.0f)
                   + (acc0[3][1] > 0.0f ? wv0.w * acc0[3][1] : 0.0f);
        float s0_2 = (acc0[0][2] > 0.0f ? wv0.x * acc0[0][2] : 0.0f)
                   + (acc0[1][2] > 0.0f ? wv0.y * acc0[1][2] : 0.0f)
                   + (acc0[2][2] > 0.0f ? wv0.z * acc0[2][2] : 0.0f)
                   + (acc0[3][2] > 0.0f ? wv0.w * acc0[3][2] : 0.0f);
        float s0_3 = (acc0[0][3] > 0.0f ? wv0.x * acc0[0][3] : 0.0f)
                   + (acc0[1][3] > 0.0f ? wv0.y * acc0[1][3] : 0.0f)
                   + (acc0[2][3] > 0.0f ? wv0.z * acc0[2][3] : 0.0f)
                   + (acc0[3][3] > 0.0f ? wv0.w * acc0[3][3] : 0.0f);

        *reinterpret_cast<float4*>(scores + (size_t)qi0 * N_kv + kv_base + kv_l_base) =
            make_float4(s0_0, s0_1, s0_2, s0_3);

        float m0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s0_2, s0_3));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffffffffffULL, m0, 8, 64));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffffffffffULL, m0, 4, 64));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffffffffffULL, m0, 2, 64));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffffffffffULL, m0, 1, 64));
        if ((tx & 15) == 0) {
            chunk_max[(size_t)qi0 * n_chunks + sub_chunk] = m0;
        }
    }

    if (qi1 < n_q) {
        float4 wv1 = *reinterpret_cast<const float4*>(w + (size_t)qi1 * 4);
        float s1_0 = (acc1[0][0] > 0.0f ? wv1.x * acc1[0][0] : 0.0f)
                   + (acc1[1][0] > 0.0f ? wv1.y * acc1[1][0] : 0.0f)
                   + (acc1[2][0] > 0.0f ? wv1.z * acc1[2][0] : 0.0f)
                   + (acc1[3][0] > 0.0f ? wv1.w * acc1[3][0] : 0.0f);
        float s1_1 = (acc1[0][1] > 0.0f ? wv1.x * acc1[0][1] : 0.0f)
                   + (acc1[1][1] > 0.0f ? wv1.y * acc1[1][1] : 0.0f)
                   + (acc1[2][1] > 0.0f ? wv1.z * acc1[2][1] : 0.0f)
                   + (acc1[3][1] > 0.0f ? wv1.w * acc1[3][1] : 0.0f);
        float s1_2 = (acc1[0][2] > 0.0f ? wv1.x * acc1[0][2] : 0.0f)
                   + (acc1[1][2] > 0.0f ? wv1.y * acc1[1][2] : 0.0f)
                   + (acc1[2][2] > 0.0f ? wv1.z * acc1[2][2] : 0.0f)
                   + (acc1[3][2] > 0.0f ? wv1.w * acc1[3][2] : 0.0f);
        float s1_3 = (acc1[0][3] > 0.0f ? wv1.x * acc1[0][3] : 0.0f)
                   + (acc1[1][3] > 0.0f ? wv1.y * acc1[1][3] : 0.0f)
                   + (acc1[2][3] > 0.0f ? wv1.z * acc1[2][3] : 0.0f)
                   + (acc1[3][3] > 0.0f ? wv1.w * acc1[3][3] : 0.0f);

        *reinterpret_cast<float4*>(scores + (size_t)qi1 * N_kv + kv_base + kv_l_base) =
            make_float4(s1_0, s1_1, s1_2, s1_3);

        float m1 = fmaxf(fmaxf(s1_0, s1_1), fmaxf(s1_2, s1_3));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffffffffffULL, m1, 8, 64));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffffffffffULL, m1, 4, 64));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffffffffffULL, m1, 2, 64));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffffffffffULL, m1, 1, 64));
        if ((tx & 15) == 0) {
            chunk_max[(size_t)qi1 * n_chunks + sub_chunk] = m1;
        }
    }
}

void launch_op4_indexer(
    const float* q, const half* k_cache, const float* w,
    float* scores, float* chunk_max,
    int n_q, int N_kv, int H_idx, int D_idx, cudaStream_t stream
) {
    if (H_idx == 4 && D_idx == 128 && (N_kv & 63) == 0 && n_q > 0 && N_kv > 0) {
        int n_chunks = N_kv >> 6;
        if (n_q == 1) {
            op4_fused_q1_kernel<<<n_chunks, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, N_kv);
        } else if (n_q <= 4) {
            op4_fused_4x64_kernel<<<n_chunks, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
        } else if (n_q <= 8) {
            op4_fused_8x64_kernel<<<n_chunks, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
        } else if (n_q <= 16) {
            op4_fused_16x64_kernel<<<n_chunks, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
        } else if ((N_kv & 127) == 0 && (n_chunks >> 1) * ((n_q + 31) >> 5) >= 112) {
            dim3 g(N_kv >> 7, (n_q + 31) >> 5);
            op4_fused_tiled_32x128_kernel<<<g, 512, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
        } else {
            dim3 g(n_chunks, (n_q + 31) >> 5);
            op4_fused_tiled_32x64_kernel<<<g, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
        }
        return;
    }

    dim3 g1(N_kv, n_q);
    op4_stage1_score_kernel<<<g1, 64, 0, stream>>>(q, k_cache, w, scores, n_q, N_kv, H_idx, D_idx);
    dim3 g2(N_kv / 64, n_q);
    op4_stage2_chunk_max_kernel<<<g2, 64, 0, stream>>>(scores, chunk_max, n_q, N_kv);
}
