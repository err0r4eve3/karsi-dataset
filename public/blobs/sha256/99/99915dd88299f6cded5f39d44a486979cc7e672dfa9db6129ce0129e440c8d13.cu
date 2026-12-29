// op4_lightning_indexer: Fused Stage 1 + Stage 2 (Q*K^T weighted ReLU + chunk_max)
// Optimized for xcore1020 (Wave64, 56 CUs, 64 KiB LDS/CU, 8 MiB L2)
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

// Fallback kernels for non-(H_idx=4, D_idx=128) shapes
__global__ void op4_stage1_score_fallback(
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

__global__ void op4_stage2_chunk_max_fallback(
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
    v = idx_warp_max64(v);
    if (lane == 0) {
        chunk_max[(size_t)qi * n_chunks + chunk] = v;
    }
}

// Small n_q (1..4): 256 threads (4 waves) split D_idx=128 (32 per wave) for 1 chunk of 64 keys
__global__ __launch_bounds__(256)
void op4_fused_small_nq_kernel(
    const float* __restrict__ q,      // [n_q, 4, 128]
    const half* __restrict__ k_cache, // [N_kv, 128]
    const float* __restrict__ w,      // [n_q, 4]
    float* __restrict__ scores,       // [n_q, N_kv]
    float* __restrict__ chunk_max,    // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    int chunk = blockIdx.x;
    int k_base = chunk * 64;
    if (k_base >= N_kv) return;

    int tid = threadIdx.x;
    int wg = tid >> 6;     // 0..3 (D slice)
    int lane = tid & 63;   // 0..63 (K lane)

    __shared__ union {
        half k_buf[4][64][34];      // 17408 bytes, stride 34 halfs = 17 banks (0 conflicts on half2)
        float red[4][4][4][64];     // 16384 bytes: [wg][qi][h][lane]
    } smem;

    int d_base = wg * 32;

    // Cooperatively load K[64, 32] per wave (4 steps of 16 rows, 4 threads per row = 8 halfs/thread)
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int k_local = step * 16 + (lane >> 2);
        int col8 = (lane & 3) << 3;
        int kv_load = k_base + k_local;
        uint4 kv_vec = make_uint4(0, 0, 0, 0);
        if (kv_load < N_kv) {
            kv_vec = *reinterpret_cast<const uint4*>(k_cache + (size_t)kv_load * 128 + d_base + col8);
        }
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem.k_buf[wg][k_local][col8]);
        dst[0] = kv_vec.x;
        dst[1] = kv_vec.y;
        dst[2] = kv_vec.z;
        dst[3] = kv_vec.w;
    }
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            acc[qi][h] = 0.0f;
        }
    }

    // Compute partial dots for d_base .. d_base+31
    #pragma unroll
    for (int d4 = 0; d4 < 32; d4 += 4) {
        const uint32_t* kp = reinterpret_cast<const uint32_t*>(&smem.k_buf[wg][lane][d4]);
        uint32_t kh0 = kp[0];
        uint32_t kh1 = kp[1];
        const half* hp0 = reinterpret_cast<const half*>(&kh0);
        const half* hp1 = reinterpret_cast<const half*>(&kh1);
        float k0 = __half2float(hp0[0]);
        float k1 = __half2float(hp0[1]);
        float k2 = __half2float(hp1[0]);
        float k3 = __half2float(hp1[1]);

        for (int qi = 0; qi < n_q; ++qi) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float4 qv = *reinterpret_cast<const float4*>(q + ((size_t)qi * 4 + h) * 128 + d_base + d4);
                acc[qi][h] = fmaf(qv.x, k0, acc[qi][h]);
                acc[qi][h] = fmaf(qv.y, k1, acc[qi][h]);
                acc[qi][h] = fmaf(qv.z, k2, acc[qi][h]);
                acc[qi][h] = fmaf(qv.w, k3, acc[qi][h]);
            }
        }
    }

    __syncthreads();
    for (int qi = 0; qi < n_q; ++qi) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            smem.red[wg][qi][h][lane] = acc[qi][h];
        }
    }
    __syncthreads();

    // Wave wg handles query qi = wg
    if (wg < n_q) {
        int qi = wg;
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float s = smem.red[0][qi][h][lane]
                    + smem.red[1][qi][h][lane]
                    + smem.red[2][qi][h][lane]
                    + smem.red[3][qi][h][lane];
            if (s > 0.0f) {
                total += w[(size_t)qi * 4 + h] * s;
            }
        }
        int kv = k_base + lane;
        if (kv < N_kv) {
            scores[(size_t)qi * N_kv + kv] = total;
        }
        int n_chunks = N_kv / 64;
        if (chunk < n_chunks) {
            float mx = idx_warp_max64(total);
            if (lane == 0) {
                chunk_max[(size_t)qi * n_chunks + chunk] = mx;
            }
        }
    }
}

// General n_q > 4: 256 threads (4 waves), B_Q = 4 * R_Q queries, B_K = 128 keys (2 chunks of 64)
template <int R_Q>
__global__ __launch_bounds__(256)
void op4_fused_tiled_kernel(
    const float* __restrict__ q,      // [n_q, 4, 128]
    const half* __restrict__ k_cache, // [N_kv, 128]
    const float* __restrict__ w,      // [n_q, 4]
    float* __restrict__ scores,       // [n_q, N_kv]
    float* __restrict__ chunk_max,    // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    constexpr int B_Q = 4 * R_Q;
    int k_base = blockIdx.x * 128;
    int q_base = blockIdx.y * B_Q;
    if (k_base >= N_kv || q_base >= n_q) return;

    int tid = threadIdx.x;
    int wg = tid >> 6;     // 0..3
    int lane = tid & 63;   // 0..63

    __shared__ float smem_Q[B_Q][4][32];  // 4*R_Q*4*32*4 = 4 KiB (R_Q=2) or 8 KiB (R_Q=4)
    __shared__ half  smem_K[128][34];     // 8704 bytes (~8.5 KiB)

    float acc0[R_Q][4];
    float acc1[R_Q][4];
    #pragma unroll
    for (int r = 0; r < R_Q; ++r) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            acc0[r][h] = 0.0f;
            acc1[r][h] = 0.0f;
        }
    }

    for (int d_base = 0; d_base < 128; d_base += 32) {
        // Load Q[B_Q, 4, 32] -> (B_Q * 4 * 8) float4s
        constexpr int Q_VEC4 = B_Q * 4 * 8;
        #pragma unroll
        for (int idx = tid; idx < Q_VEC4; idx += 256) {
            int row_qh = idx >> 3;
            int q_local = row_qh >> 2;
            int h = row_qh & 3;
            int col4 = (idx & 7) << 2;
            int qi = q_base + q_local;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi < n_q) {
                qv = *reinterpret_cast<const float4*>(q + ((size_t)qi * 4 + h) * 128 + d_base + col4);
            }
            *reinterpret_cast<float4*>(&smem_Q[q_local][h][col4]) = qv;
        }

        // Load K[128, 32] -> 512 uint4s (2 per thread)
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int idx = tid + step * 256;
            int k_local = idx >> 2;
            int col8 = (idx & 3) << 3;
            int kv = k_base + k_local;
            uint4 kv_vec = make_uint4(0, 0, 0, 0);
            if (kv < N_kv) {
                kv_vec = *reinterpret_cast<const uint4*>(k_cache + (size_t)kv * 128 + d_base + col8);
            }
            uint32_t* dst = reinterpret_cast<uint32_t*>(&smem_K[k_local][col8]);
            dst[0] = kv_vec.x;
            dst[1] = kv_vec.y;
            dst[2] = kv_vec.z;
            dst[3] = kv_vec.w;
        }

        __syncthreads();

        #pragma unroll
        for (int d4 = 0; d4 < 32; d4 += 4) {
            const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(&smem_K[lane][d4]);
            uint32_t kh0a = kp0[0], kh0b = kp0[1];
            const half* hp0a = reinterpret_cast<const half*>(&kh0a);
            const half* hp0b = reinterpret_cast<const half*>(&kh0b);
            float k0_0 = __half2float(hp0a[0]);
            float k0_1 = __half2float(hp0a[1]);
            float k0_2 = __half2float(hp0b[0]);
            float k0_3 = __half2float(hp0b[1]);

            const uint32_t* kp1 = reinterpret_cast<const uint32_t*>(&smem_K[lane + 64][d4]);
            uint32_t kh1a = kp1[0], kh1b = kp1[1];
            const half* hp1a = reinterpret_cast<const half*>(&kh1a);
            const half* hp1b = reinterpret_cast<const half*>(&kh1b);
            float k1_0 = __half2float(hp1a[0]);
            float k1_1 = __half2float(hp1a[1]);
            float k1_2 = __half2float(hp1b[0]);
            float k1_3 = __half2float(hp1b[1]);

            #pragma unroll
            for (int r = 0; r < R_Q; ++r) {
                int q_local = wg * R_Q + r;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float4 qv = *reinterpret_cast<const float4*>(&smem_Q[q_local][h][d4]);
                    acc0[r][h] = fmaf(qv.x, k0_0, acc0[r][h]);
                    acc0[r][h] = fmaf(qv.y, k0_1, acc0[r][h]);
                    acc0[r][h] = fmaf(qv.z, k0_2, acc0[r][h]);
                    acc0[r][h] = fmaf(qv.w, k0_3, acc0[r][h]);

                    acc1[r][h] = fmaf(qv.x, k1_0, acc1[r][h]);
                    acc1[r][h] = fmaf(qv.y, k1_1, acc1[r][h]);
                    acc1[r][h] = fmaf(qv.z, k1_2, acc1[r][h]);
                    acc1[r][h] = fmaf(qv.w, k1_3, acc1[r][h]);
                }
            }
        }

        __syncthreads();
    }

    int n_chunks = N_kv / 64;
    int chunk0 = blockIdx.x * 2;
    int chunk1 = chunk0 + 1;
    int kv0 = k_base + lane;
    int kv1 = k_base + 64 + lane;

    #pragma unroll
    for (int r = 0; r < R_Q; ++r) {
        int qi = q_base + wg * R_Q + r;
        if (qi < n_q) {
            float total0 = 0.0f;
            float total1 = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float wh = w[(size_t)qi * 4 + h];
                if (acc0[r][h] > 0.0f) total0 = fmaf(wh, acc0[r][h], total0);
                if (acc1[r][h] > 0.0f) total1 = fmaf(wh, acc1[r][h], total1);
            }
            if (kv0 < N_kv) {
                scores[(size_t)qi * N_kv + kv0] = total0;
            }
            if (chunk0 < n_chunks) {
                float mx0 = idx_warp_max64(total0);
                if (lane == 0) {
                    chunk_max[(size_t)qi * n_chunks + chunk0] = mx0;
                }
            }
            if (kv1 < N_kv) {
                scores[(size_t)qi * N_kv + kv1] = total1;
            }
            if (chunk1 < n_chunks) {
                float mx1 = idx_warp_max64(total1);
                if (lane == 0) {
                    chunk_max[(size_t)qi * n_chunks + chunk1] = mx1;
                }
            }
        }
    }
}

void launch_op4_indexer(
    const float* q, const half* k_cache, const float* w,
    float* scores, float* chunk_max,
    int n_q, int N_kv, int H_idx, int D_idx, cudaStream_t stream
) {
    if (H_idx == 4 && D_idx == 128) {
        if (n_q <= 4) {
            int grid_x = (N_kv + 63) / 64;
            op4_fused_small_nq_kernel<<<grid_x, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        }
        if (n_q <= 8) {
            dim3 grid((N_kv + 127) / 128, (n_q + 7) / 8);
            op4_fused_tiled_kernel<2><<<grid, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        }
        dim3 grid((N_kv + 127) / 128, (n_q + 15) / 16);
        op4_fused_tiled_kernel<4><<<grid, 256, 0, stream>>>(
            q, k_cache, w, scores, chunk_max, n_q, N_kv
        );
        return;
    }

    dim3 g1(N_kv, n_q);
    op4_stage1_score_fallback<<<g1, 64, 0, stream>>>(q, k_cache, w, scores, n_q, N_kv, H_idx, D_idx);
    dim3 g2(N_kv / 64, n_q);
    op4_stage2_chunk_max_fallback<<<g2, 64, 0, stream>>>(scores, chunk_max, n_q, N_kv);
}
