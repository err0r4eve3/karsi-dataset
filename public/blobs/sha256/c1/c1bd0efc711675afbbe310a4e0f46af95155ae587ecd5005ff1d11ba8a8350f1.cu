// op4_lightning_indexer: Multi-regime Wave64 Fused Indexer
// - n_q == 1 or low-chunk small-n_q: batched-prefetch register-cached 16-lane/key + float4 epilogue
// - 2 <= n_q <= 8 (when n_chunks >= 56): software-pipelined 8x64 tiled fused kernel
// - 9 <= n_q <= 16: software-pipelined 16x64 tiled fused kernel
// - n_q > 16: software-pipelined 32x64 tiled fused kernel with XOR-swizzled bank-conflict-free K_smem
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

__global__ void __launch_bounds__(256) op4_fused_small_q_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int n_q, int N_kv
) {
    int tid = threadIdx.x;
    int chunk = blockIdx.x;
    int qi = blockIdx.y;
    int n_chunks = N_kv >> 6;
    if (chunk >= n_chunks || qi >= n_q) return;

    int lane16 = tid & 15;
    int key_in_pass = tid >> 4;
    int d_base = lane16 * 8;

    float4 q0[4], q1[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qp = q + ((size_t)qi * 4 + h) * 128 + d_base;
        q0[h] = *reinterpret_cast<const float4*>(qp);
        q1[h] = *reinterpret_cast<const float4*>(qp + 4);
    }

    float4 wv = *reinterpret_cast<const float4*>(w + (size_t)qi * 4);
    float w_arr[4] = {wv.x, wv.y, wv.z, wv.w};

    // Issue all 4 K loads in parallel to hide memory latency
    uint4 raw[4];
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int kv = chunk * 64 + step * 16 + key_in_pass;
        raw[step] = *reinterpret_cast<const uint4*>(k_cache + (size_t)kv * 128 + d_base);
    }

    __shared__ float smem_scores[64];

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int kv_local = step * 16 + key_in_pass;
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
            smem_scores[kv_local] = total;
        }
    }

    __syncthreads();
    if (tid < 16) {
        float4 sv = *reinterpret_cast<const float4*>(&smem_scores[tid * 4]);
        *reinterpret_cast<float4*>(scores + (size_t)qi * N_kv + chunk * 64 + tid * 4) = sv;
        float m = fmaxf(fmaxf(sv.x, sv.y), fmaxf(sv.z, sv.w));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 8, 64));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 4, 64));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 2, 64));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 1, 64));
        if (tid == 0) {
            chunk_max[(size_t)qi * n_chunks + chunk] = m;
        }
    }
}

__global__ void __launch_bounds__(256) op4_fused_tiled_8x64_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int n_q, int N_kv
) {
    int tid = threadIdx.x;
    int chunk = blockIdx.x;
    int n_chunks = N_kv >> 6;
    int q_base = blockIdx.y * 8;
    int kv_base = chunk * 64;

    int ty = tid >> 5; // 0..7
    int tx = tid & 31; // 0..31

    __shared__ float Q_smem[32][36];
    __shared__ float K_smem[32][68];

    float acc[4][2];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        acc[h][0] = 0.0f;
        acc[h][1] = 0.0f;
    }

    int q_col4 = (tid & 7) * 4;
    int q_row = tid >> 3; // 0..31 (32 rows = 8 queries * 4 heads)
    int q_local = q_row >> 2;
    int q_head = q_row & 3;
    int qi_load = q_base + q_local;

    int kv_local = tid >> 2; // 0..63
    int kv_chunk4 = kv_local >> 2;
    int kv_sub = kv_local & 3;
    int k_slot_xor = tid & 3;
    int k_col8 = k_slot_xor * 8;
    int k_col_store = ((kv_chunk4 ^ k_slot_xor) << 2) | kv_sub;

    float4 q_pref = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (qi_load < n_q) {
        q_pref = *reinterpret_cast<const float4*>(
            q + ((size_t)qi_load * 4 + q_head) * 128 + q_col4
        );
    }
    uint4 k_pref = *reinterpret_cast<const uint4*>(
        k_cache + (size_t)(kv_base + kv_local) * 128 + k_col8
    );

    *reinterpret_cast<float4*>(&Q_smem[q_row][q_col4]) = q_pref;
    {
        const half2* h2 = reinterpret_cast<const half2*>(&k_pref);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f2 = __half22float2(h2[i]);
            K_smem[k_col8 + i * 2 + 0][k_col_store] = f2.x;
            K_smem[k_col8 + i * 2 + 1][k_col_store] = f2.y;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int k_base = 0; k_base < 128; k_base += 32) {
        if (k_base + 32 < 128) {
            q_pref = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi_load < n_q) {
                q_pref = *reinterpret_cast<const float4*>(
                    q + ((size_t)qi_load * 4 + q_head) * 128 + (k_base + 32) + q_col4
                );
            }
            k_pref = *reinterpret_cast<const uint4*>(
                k_cache + (size_t)(kv_base + kv_local) * 128 + (k_base + 32) + k_col8
            );
        }

        int tx_chunk4 = tx >> 1;
        int tx_sub2 = (tx & 1) << 1;

        #pragma unroll
        for (int k = 0; k < 32; k += 4) {
            float4 qv[4];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                qv[h] = *reinterpret_cast<const float4*>(&Q_smem[ty * 4 + h][k]);
            }
            int k_col_read = ((tx_chunk4 ^ ((k >> 3) & 3)) << 2) | tx_sub2;
            float2 kv0 = *reinterpret_cast<const float2*>(&K_smem[k + 0][k_col_read]);
            float2 kv1 = *reinterpret_cast<const float2*>(&K_smem[k + 1][k_col_read]);
            float2 kv2 = *reinterpret_cast<const float2*>(&K_smem[k + 2][k_col_read]);
            float2 kv3 = *reinterpret_cast<const float2*>(&K_smem[k + 3][k_col_read]);

            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc[h][0] += qv[h].x * kv0.x + qv[h].y * kv1.x + qv[h].z * kv2.x + qv[h].w * kv3.x;
                acc[h][1] += qv[h].x * kv0.y + qv[h].y * kv1.y + qv[h].z * kv2.y + qv[h].w * kv3.y;
            }
        }

        if (k_base + 32 < 128) {
            __syncthreads();
            *reinterpret_cast<float4*>(&Q_smem[q_row][q_col4]) = q_pref;
            const half2* h2 = reinterpret_cast<const half2*>(&k_pref);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f2 = __half22float2(h2[i]);
                K_smem[k_col8 + i * 2 + 0][k_col_store] = f2.x;
                K_smem[k_col8 + i * 2 + 1][k_col_store] = f2.y;
            }
            __syncthreads();
        }
    }

    int qi = q_base + ty;
    float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (qi < n_q) wv = *reinterpret_cast<const float4*>(w + (size_t)qi * 4);

    float s0 = (acc[0][0] > 0.0f ? wv.x * acc[0][0] : 0.0f)
             + (acc[1][0] > 0.0f ? wv.y * acc[1][0] : 0.0f)
             + (acc[2][0] > 0.0f ? wv.z * acc[2][0] : 0.0f)
             + (acc[3][0] > 0.0f ? wv.w * acc[3][0] : 0.0f);
    float s1 = (acc[0][1] > 0.0f ? wv.x * acc[0][1] : 0.0f)
             + (acc[1][1] > 0.0f ? wv.y * acc[1][1] : 0.0f)
             + (acc[2][1] > 0.0f ? wv.z * acc[2][1] : 0.0f)
             + (acc[3][1] > 0.0f ? wv.w * acc[3][1] : 0.0f);

    float m = fmaxf(s0, s1);
    m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 16, 64));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 8, 64));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 4, 64));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 2, 64));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 1, 64));

    if (qi < n_q) {
        *reinterpret_cast<float2*>(scores + (size_t)qi * N_kv + kv_base + tx * 2) =
            make_float2(s0, s1);
        if (tx == 0) {
            chunk_max[(size_t)qi * n_chunks + chunk] = m;
        }
    }
}

__global__ void __launch_bounds__(256) op4_fused_tiled_16x64_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int n_q, int N_kv
) {
    int tid = threadIdx.x;
    int chunk = blockIdx.x;
    int n_chunks = N_kv >> 6;
    int q_base = blockIdx.y * 16;
    int kv_base = chunk * 64;

    int ty = tid >> 4; // 0..15
    int tx = tid & 15; // 0..15
    int kv_l_base = tx * 4;

    __shared__ float Q_smem[64][36];
    __shared__ float K_smem[32][68];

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

    int kv_local = tid >> 2;
    int kv_chunk4 = kv_local >> 2;
    int kv_sub = kv_local & 3;
    int k_slot_xor = tid & 3;
    int k_col8 = k_slot_xor * 8;
    int k_col_store = ((kv_chunk4 ^ k_slot_xor) << 2) | kv_sub;

    float4 q_pref[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int row = r * 32 + q_row_base;
        int qi = q_base + (row >> 2);
        int h = row & 3;
        q_pref[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qi < n_q) {
            q_pref[r] = *reinterpret_cast<const float4*>(
                q + ((size_t)qi * 4 + h) * 128 + q_col4
            );
        }
    }
    uint4 k_pref = *reinterpret_cast<const uint4*>(
        k_cache + (size_t)(kv_base + kv_local) * 128 + k_col8
    );

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        *reinterpret_cast<float4*>(&Q_smem[r * 32 + q_row_base][q_col4]) = q_pref[r];
    }
    {
        const half2* h2 = reinterpret_cast<const half2*>(&k_pref);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f2 = __half22float2(h2[i]);
            K_smem[k_col8 + i * 2 + 0][k_col_store] = f2.x;
            K_smem[k_col8 + i * 2 + 1][k_col_store] = f2.y;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int k_base = 0; k_base < 128; k_base += 32) {
        if (k_base + 32 < 128) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                int row = r * 32 + q_row_base;
                int qi = q_base + (row >> 2);
                int h = row & 3;
                q_pref[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (qi < n_q) {
                    q_pref[r] = *reinterpret_cast<const float4*>(
                        q + ((size_t)qi * 4 + h) * 128 + (k_base + 32) + q_col4
                    );
                }
            }
            k_pref = *reinterpret_cast<const uint4*>(
                k_cache + (size_t)(kv_base + kv_local) * 128 + (k_base + 32) + k_col8
            );
        }

        #pragma unroll
        for (int k = 0; k < 32; k += 4) {
            float4 qv[4];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                qv[h] = *reinterpret_cast<const float4*>(&Q_smem[ty * 4 + h][k]);
            }
            int k_col_read = (tx ^ ((k >> 3) & 3)) << 2;
            float4 kv0 = *reinterpret_cast<const float4*>(&K_smem[k + 0][k_col_read]);
            float4 kv1 = *reinterpret_cast<const float4*>(&K_smem[k + 1][k_col_read]);
            float4 kv2 = *reinterpret_cast<const float4*>(&K_smem[k + 2][k_col_read]);
            float4 kv3 = *reinterpret_cast<const float4*>(&K_smem[k + 3][k_col_read]);

            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc[h][0] += qv[h].x * kv0.x + qv[h].y * kv1.x + qv[h].z * kv2.x + qv[h].w * kv3.x;
                acc[h][1] += qv[h].x * kv0.y + qv[h].y * kv1.y + qv[h].z * kv2.y + qv[h].w * kv3.y;
                acc[h][2] += qv[h].x * kv0.z + qv[h].y * kv1.z + qv[h].z * kv2.z + qv[h].w * kv3.z;
                acc[h][3] += qv[h].x * kv0.w + qv[h].y * kv1.w + qv[h].z * kv2.w + qv[h].w * kv3.w;
            }
        }

        if (k_base + 32 < 128) {
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                *reinterpret_cast<float4*>(&Q_smem[r * 32 + q_row_base][q_col4]) = q_pref[r];
            }
            const half2* h2 = reinterpret_cast<const half2*>(&k_pref);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f2 = __half22float2(h2[i]);
                K_smem[k_col8 + i * 2 + 0][k_col_store] = f2.x;
                K_smem[k_col8 + i * 2 + 1][k_col_store] = f2.y;
            }
            __syncthreads();
        }
    }

    int qi = q_base + ty;
    float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (qi < n_q) wv = *reinterpret_cast<const float4*>(w + (size_t)qi * 4);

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

    float m = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 8, 64));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 4, 64));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 2, 64));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 1, 64));

    if (qi < n_q) {
        *reinterpret_cast<float4*>(scores + (size_t)qi * N_kv + kv_base + kv_l_base) =
            make_float4(s0, s1, s2, s3);
        if (tx == 0) {
            chunk_max[(size_t)qi * n_chunks + chunk] = m;
        }
    }
}

__global__ void __launch_bounds__(256) op4_fused_tiled_32x64_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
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

    __shared__ float Q_smem[128][36];
    __shared__ float K_smem[32][68];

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

    int kv_local = tid >> 2; // 0..63
    int kv_chunk4 = kv_local >> 2;
    int kv_sub = kv_local & 3;
    int k_slot_xor = tid & 3;
    int k_col8 = k_slot_xor * 8;
    int k_col_store = ((kv_chunk4 ^ k_slot_xor) << 2) | kv_sub;

    // Prologue: load k_base = 0
    float4 q_pref[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = r * 32 + q_row_base;
        int qi = q_base + (row >> 2);
        int h = row & 3;
        q_pref[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qi < n_q) {
            q_pref[r] = *reinterpret_cast<const float4*>(
                q + ((size_t)qi * 4 + h) * 128 + q_col4
            );
        }
    }
    uint4 k_pref = *reinterpret_cast<const uint4*>(
        k_cache + (size_t)(kv_base + kv_local) * 128 + k_col8
    );

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        *reinterpret_cast<float4*>(&Q_smem[r * 32 + q_row_base][q_col4]) = q_pref[r];
    }
    {
        const half2* h2 = reinterpret_cast<const half2*>(&k_pref);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f2 = __half22float2(h2[i]);
            K_smem[k_col8 + i * 2 + 0][k_col_store] = f2.x;
            K_smem[k_col8 + i * 2 + 1][k_col_store] = f2.y;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int k_base = 0; k_base < 128; k_base += 32) {
        if (k_base + 32 < 128) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row = r * 32 + q_row_base;
                int qi = q_base + (row >> 2);
                int h = row & 3;
                q_pref[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (qi < n_q) {
                    q_pref[r] = *reinterpret_cast<const float4*>(
                        q + ((size_t)qi * 4 + h) * 128 + (k_base + 32) + q_col4
                    );
                }
            }
            k_pref = *reinterpret_cast<const uint4*>(
                k_cache + (size_t)(kv_base + kv_local) * 128 + (k_base + 32) + k_col8
            );
        }

        #pragma unroll
        for (int k = 0; k < 32; k += 4) {
            float4 qv0[4], qv1[4];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                qv0[h] = *reinterpret_cast<const float4*>(&Q_smem[q_l0 * 4 + h][k]);
                qv1[h] = *reinterpret_cast<const float4*>(&Q_smem[q_l1 * 4 + h][k]);
            }
            int k_col_read = (tx ^ ((k >> 3) & 3)) << 2;
            float4 kv0 = *reinterpret_cast<const float4*>(&K_smem[k + 0][k_col_read]);
            float4 kv1 = *reinterpret_cast<const float4*>(&K_smem[k + 1][k_col_read]);
            float4 kv2 = *reinterpret_cast<const float4*>(&K_smem[k + 2][k_col_read]);
            float4 kv3 = *reinterpret_cast<const float4*>(&K_smem[k + 3][k_col_read]);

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

        if (k_base + 32 < 128) {
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                *reinterpret_cast<float4*>(&Q_smem[r * 32 + q_row_base][q_col4]) = q_pref[r];
            }
            const half2* h2 = reinterpret_cast<const half2*>(&k_pref);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f2 = __half22float2(h2[i]);
                K_smem[k_col8 + i * 2 + 0][k_col_store] = f2.x;
                K_smem[k_col8 + i * 2 + 1][k_col_store] = f2.y;
            }
            __syncthreads();
        }
    }

    int qi0 = q_base + q_l0;
    int qi1 = q_base + q_l1;

    float4 wv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 wv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (qi0 < n_q) wv0 = *reinterpret_cast<const float4*>(w + (size_t)qi0 * 4);
    if (qi1 < n_q) wv1 = *reinterpret_cast<const float4*>(w + (size_t)qi1 * 4);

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

    float m0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s0_2, s0_3));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffffffffffULL, m0, 8, 64));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffffffffffULL, m0, 4, 64));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffffffffffULL, m0, 2, 64));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffffffffffULL, m0, 1, 64));

    if (qi0 < n_q) {
        *reinterpret_cast<float4*>(scores + (size_t)qi0 * N_kv + kv_base + kv_l_base) =
            make_float4(s0_0, s0_1, s0_2, s0_3);
        if (tx == 0) {
            chunk_max[(size_t)qi0 * n_chunks + chunk] = m0;
        }
    }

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

    float m1 = fmaxf(fmaxf(s1_0, s1_1), fmaxf(s1_2, s1_3));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffffffffffULL, m1, 8, 64));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffffffffffULL, m1, 4, 64));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffffffffffULL, m1, 2, 64));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffffffffffULL, m1, 1, 64));

    if (qi1 < n_q) {
        *reinterpret_cast<float4*>(scores + (size_t)qi1 * N_kv + kv_base + kv_l_base) =
            make_float4(s1_0, s1_1, s1_2, s1_3);
        if (tx == 0) {
            chunk_max[(size_t)qi1 * n_chunks + chunk] = m1;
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
        if (n_q == 1 || (n_q <= 8 && n_chunks < 56)) {
            dim3 g(n_chunks, n_q);
            op4_fused_small_q_kernel<<<g, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
        } else if (n_q <= 8) {
            dim3 g(n_chunks, 1);
            op4_fused_tiled_8x64_kernel<<<g, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
        } else if (n_q <= 16) {
            dim3 g(n_chunks, 1);
            op4_fused_tiled_16x64_kernel<<<g, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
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
