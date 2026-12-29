// op4_lightning_indexer: Fused Stage 1 + Stage 2 (Q*K^T weighted ReLU + chunk_max)
// v3: uint2 (64-bit) bank-conflict-free LDS K loads, B_K=64/B_D=64 high-occupancy kernel for medium n_q/N_kv,
//     and wave-capped persistent kernel for small n_q<=4.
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

static __device__ __forceinline__ float idx_subwave16_sum(float x) {
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 8, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 4, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 2, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 1, 64);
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

// Small n_q (1..4), small N_kv (total_chunks < 224)
template <int NQ>
__global__ __launch_bounds__(256)
void op4_small_nq_cta_chunk_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int N_kv
) {
    int chunk = blockIdx.x;
    int k_base = chunk * 64;
    if (k_base >= N_kv) return;

    int tid = threadIdx.x;
    int wg = tid >> 6;
    int lane = tid & 63;
    int sub = lane >> 4;
    int t = lane & 15;

    __shared__ float smem_scores[NQ][64];

    float4 q_lo[NQ][4];
    float4 q_hi[NQ][4];
    float w_reg[NQ][4];
    #pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float* qp = q + ((size_t)qi * 4 + h) * 128 + t * 8;
            q_lo[qi][h] = *reinterpret_cast<const float4*>(qp);
            q_hi[qi][h] = *reinterpret_cast<const float4*>(qp + 4);
            w_reg[qi][h] = w[(size_t)qi * 4 + h];
        }
    }

    int kv_wave_base = k_base + wg * 16;

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int kv = kv_wave_base + sub * 4 + step;
        uint4 kv_vec = make_uint4(0, 0, 0, 0);
        if (kv < N_kv) {
            kv_vec = *reinterpret_cast<const uint4*>(k_cache + (size_t)kv * 128 + t * 8);
        }
        const half* hp0 = reinterpret_cast<const half*>(&kv_vec.x);
        const half* hp1 = reinterpret_cast<const half*>(&kv_vec.y);
        const half* hp2 = reinterpret_cast<const half*>(&kv_vec.z);
        const half* hp3 = reinterpret_cast<const half*>(&kv_vec.w);
        float k0 = __half2float(hp0[0]), k1 = __half2float(hp0[1]);
        float k2 = __half2float(hp1[0]), k3 = __half2float(hp1[1]);
        float k4 = __half2float(hp2[0]), k5 = __half2float(hp2[1]);
        float k6 = __half2float(hp3[0]), k7 = __half2float(hp3[1]);

        #pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            float total = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = q_lo[qi][h].x * k0;
                dot = fmaf(q_lo[qi][h].y, k1, dot);
                dot = fmaf(q_lo[qi][h].z, k2, dot);
                dot = fmaf(q_lo[qi][h].w, k3, dot);
                dot = fmaf(q_hi[qi][h].x, k4, dot);
                dot = fmaf(q_hi[qi][h].y, k5, dot);
                dot = fmaf(q_hi[qi][h].z, k6, dot);
                dot = fmaf(q_hi[qi][h].w, k7, dot);
                float s = idx_subwave16_sum(dot);
                if (s > 0.0f) {
                    total = fmaf(w_reg[qi][h], s, total);
                }
            }
            if (t == 0) {
                smem_scores[qi][wg * 16 + sub * 4 + step] = total;
            }
        }
    }

    __syncthreads();

    if (wg < NQ) {
        int qi = wg;
        float val = smem_scores[qi][lane];
        int kv = k_base + lane;
        if (kv < N_kv) {
            scores[(size_t)qi * N_kv + kv] = val;
        }
        int n_chunks = N_kv / 64;
        if (chunk < n_chunks) {
            float mx = idx_warp_max64(val);
            if (lane == 0) {
                chunk_max[(size_t)qi * n_chunks + chunk] = mx;
            }
        }
    }
}

// Small n_q (1..4), larger N_kv (total_chunks >= 224)
template <int NQ>
__global__ __launch_bounds__(256)
void op4_small_nq_wave_persistent_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int N_kv, int total_chunks
) {
    int tid = threadIdx.x;
    int wave_id = (blockIdx.x * 4) + (tid >> 6);
    if (wave_id >= total_chunks) return;
    int total_waves = gridDim.x * 4;
    int lane = tid & 63;
    int sub = lane >> 4;
    int t = lane & 15;

    float4 q_lo[NQ][4];
    float4 q_hi[NQ][4];
    float w_reg[NQ][4];
    #pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float* qp = q + ((size_t)qi * 4 + h) * 128 + t * 8;
            q_lo[qi][h] = *reinterpret_cast<const float4*>(qp);
            q_hi[qi][h] = *reinterpret_cast<const float4*>(qp + 4);
            w_reg[qi][h] = w[(size_t)qi * 4 + h];
        }
    }

    int n_chunks = N_kv / 64;

    for (int chunk = wave_id; chunk < total_chunks; chunk += total_waves) {
        int k_base = chunk * 64;
        float my_score[NQ];
        #pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            my_score[qi] = 0.0f;
        }

        #pragma unroll
        for (int step = 0; step < 16; ++step) {
            int kv = k_base + sub * 16 + step;
            uint4 kv_vec = make_uint4(0, 0, 0, 0);
            if (kv < N_kv) {
                kv_vec = *reinterpret_cast<const uint4*>(k_cache + (size_t)kv * 128 + t * 8);
            }
            const half* hp0 = reinterpret_cast<const half*>(&kv_vec.x);
            const half* hp1 = reinterpret_cast<const half*>(&kv_vec.y);
            const half* hp2 = reinterpret_cast<const half*>(&kv_vec.z);
            const half* hp3 = reinterpret_cast<const half*>(&kv_vec.w);
            float k0 = __half2float(hp0[0]), k1 = __half2float(hp0[1]);
            float k2 = __half2float(hp1[0]), k3 = __half2float(hp1[1]);
            float k4 = __half2float(hp2[0]), k5 = __half2float(hp2[1]);
            float k6 = __half2float(hp3[0]), k7 = __half2float(hp3[1]);

            #pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                float total = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float dot = q_lo[qi][h].x * k0;
                    dot = fmaf(q_lo[qi][h].y, k1, dot);
                    dot = fmaf(q_lo[qi][h].z, k2, dot);
                    dot = fmaf(q_lo[qi][h].w, k3, dot);
                    dot = fmaf(q_hi[qi][h].x, k4, dot);
                    dot = fmaf(q_hi[qi][h].y, k5, dot);
                    dot = fmaf(q_hi[qi][h].z, k6, dot);
                    dot = fmaf(q_hi[qi][h].w, k7, dot);
                    float s = idx_subwave16_sum(dot);
                    if (s > 0.0f) {
                        total = fmaf(w_reg[qi][h], s, total);
                    }
                }
                if (t == step) {
                    my_score[qi] = total;
                }
            }
        }

        int kv_out = k_base + lane;
        #pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            float val = my_score[qi];
            if (kv_out < N_kv) {
                scores[(size_t)qi * N_kv + kv_out] = val;
            }
            if (chunk < n_chunks) {
                float mx = idx_warp_max64(val);
                if (lane == 0) {
                    chunk_max[(size_t)qi * n_chunks + chunk] = mx;
                }
            }
        }
    }
}

// Medium n_q (5..31) with small/medium grid:
// 128 threads (2 waves), B_Q = 8 (4 queries per wave), B_K = 64 (1 chunk), B_D = 64 (2 steps = 4 barriers total)
// smem_Q[8][4][64] = 8 KiB, smem_K[64][68] = 8.5 KiB (17 uint2/row -> 0 bank conflicts) -> 16.5 KiB total
__global__ __launch_bounds__(128)
void op4_fused_bk64_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int n_q, int N_kv
) {
    int chunk = blockIdx.x;
    int k_base = chunk * 64;
    int q_base = blockIdx.y * 8;
    if (k_base >= N_kv || q_base >= n_q) return;

    int tid = threadIdx.x;
    int wg = tid >> 6;   // 0..1
    int lane = tid & 63; // 0..63

    __shared__ float smem_Q[8][4][64];
    __shared__ half  smem_K[64][68]; // stride 68 halfs = 136 bytes = 17 uint2s (8-byte aligned, 0 bank conflicts)

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            acc[r][h] = 0.0f;
        }
    }

    #pragma unroll
    for (int d_base = 0; d_base < 128; d_base += 64) {
        // Load Q[8, 4, 64] -> 32 * 16 = 512 float4s (4 per thread)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int idx = tid + step * 128;
            int row_qh = idx >> 4;
            int q_local = row_qh >> 2;
            int h = row_qh & 3;
            int col4 = (idx & 15) << 2;
            int qi = q_base + q_local;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi < n_q) {
                qv = *reinterpret_cast<const float4*>(q + ((size_t)qi * 4 + h) * 128 + d_base + col4);
            }
            *reinterpret_cast<float4*>(&smem_Q[q_local][h][col4]) = qv;
        }

        // Load K[64, 64] -> 64 * 8 = 512 uint4s (4 per thread)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int idx = tid + step * 128;
            int k_local = idx >> 3;
            int col8 = (idx & 7) << 3;
            int kv = k_base + k_local;
            uint4 kv_vec = make_uint4(0, 0, 0, 0);
            if (kv < N_kv) {
                kv_vec = *reinterpret_cast<const uint4*>(k_cache + (size_t)kv * 128 + d_base + col8);
            }
            uint2* dst = reinterpret_cast<uint2*>(&smem_K[k_local][col8]);
            dst[0] = make_uint2(kv_vec.x, kv_vec.y);
            dst[1] = make_uint2(kv_vec.z, kv_vec.w);
        }

        __syncthreads();

        #pragma unroll
        for (int d4 = 0; d4 < 64; d4 += 4) {
            uint2 k_pair = *reinterpret_cast<const uint2*>(&smem_K[lane][d4]);
            const half* hp0 = reinterpret_cast<const half*>(&k_pair.x);
            const half* hp1 = reinterpret_cast<const half*>(&k_pair.y);
            float k0 = __half2float(hp0[0]);
            float k1 = __half2float(hp0[1]);
            float k2 = __half2float(hp1[0]);
            float k3 = __half2float(hp1[1]);

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int q_local = wg * 4 + r;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float4 qv = *reinterpret_cast<const float4*>(&smem_Q[q_local][h][d4]);
                    acc[r][h] = fmaf(qv.x, k0, acc[r][h]);
                    acc[r][h] = fmaf(qv.y, k1, acc[r][h]);
                    acc[r][h] = fmaf(qv.z, k2, acc[r][h]);
                    acc[r][h] = fmaf(qv.w, k3, acc[r][h]);
                }
            }
        }

        __syncthreads();
    }

    int n_chunks = N_kv / 64;
    int kv = k_base + lane;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qi = q_base + wg * 4 + r;
        if (qi < n_q) {
            float total = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                if (acc[r][h] > 0.0f) {
                    total = fmaf(w[(size_t)qi * 4 + h], acc[r][h], total);
                }
            }
            if (kv < N_kv) {
                scores[(size_t)qi * N_kv + kv] = total;
            }
            if (chunk < n_chunks) {
                float mx = idx_warp_max64(total);
                if (lane == 0) {
                    chunk_max[(size_t)qi * n_chunks + chunk] = mx;
                }
            }
        }
    }
}

// General n_q: 256 threads (4 waves), B_Q = 4 * R_Q queries, B_K = 128 keys (2 chunks of 64)
// smem_K stride 36 halfs = 72 bytes = 9 uint2s (8-byte aligned, 0 bank conflicts on uint2 loads)
template <int R_Q>
__global__ __launch_bounds__(256)
void op4_fused_tiled_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int n_q, int N_kv
) {
    constexpr int B_Q = 4 * R_Q;
    int k_base = blockIdx.x * 128;
    int q_base = blockIdx.y * B_Q;
    if (k_base >= N_kv || q_base >= n_q) return;

    int tid = threadIdx.x;
    int wg = tid >> 6;
    int lane = tid & 63;

    __shared__ float smem_Q[B_Q][4][32];
    __shared__ half  smem_K[128][36];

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

    #pragma unroll
    for (int d_base = 0; d_base < 128; d_base += 32) {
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
            uint2* dst = reinterpret_cast<uint2*>(&smem_K[k_local][col8]);
            dst[0] = make_uint2(kv_vec.x, kv_vec.y);
            dst[1] = make_uint2(kv_vec.z, kv_vec.w);
        }

        __syncthreads();

        #pragma unroll
        for (int d4 = 0; d4 < 32; d4 += 4) {
            uint2 k0_pair = *reinterpret_cast<const uint2*>(&smem_K[lane][d4]);
            const half* hp0a = reinterpret_cast<const half*>(&k0_pair.x);
            const half* hp0b = reinterpret_cast<const half*>(&k0_pair.y);
            float k0_0 = __half2float(hp0a[0]);
            float k0_1 = __half2float(hp0a[1]);
            float k0_2 = __half2float(hp0b[0]);
            float k0_3 = __half2float(hp0b[1]);

            uint2 k1_pair = *reinterpret_cast<const uint2*>(&smem_K[lane + 64][d4]);
            const half* hp1a = reinterpret_cast<const half*>(&k1_pair.x);
            const half* hp1b = reinterpret_cast<const half*>(&k1_pair.y);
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
    if (n_q <= 0 || N_kv <= 0) return;
    if (H_idx == 4 && D_idx == 128) {
        if (n_q <= 4) {
            int total_chunks = (N_kv + 63) / 64;
            if (total_chunks < 224) {
                if (n_q == 1) op4_small_nq_cta_chunk_kernel<1><<<total_chunks, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, N_kv);
                else if (n_q == 2) op4_small_nq_cta_chunk_kernel<2><<<total_chunks, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, N_kv);
                else if (n_q == 3) op4_small_nq_cta_chunk_kernel<3><<<total_chunks, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, N_kv);
                else op4_small_nq_cta_chunk_kernel<4><<<total_chunks, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, N_kv);
            } else {
                int num_waves = total_chunks < 896 ? total_chunks : 896;
                int blocks = (num_waves + 3) / 4;
                if (n_q == 1) op4_small_nq_wave_persistent_kernel<1><<<blocks, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, N_kv, total_chunks);
                else if (n_q == 2) op4_small_nq_wave_persistent_kernel<2><<<blocks, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, N_kv, total_chunks);
                else if (n_q == 3) op4_small_nq_wave_persistent_kernel<3><<<blocks, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, N_kv, total_chunks);
                else op4_small_nq_wave_persistent_kernel<4><<<blocks, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, N_kv, total_chunks);
            }
            return;
        }
        if (n_q <= 24) {
            int total_chunks = (N_kv + 63) / 64;
            int q_blocks_8 = (n_q + 7) / 8;
            if (total_chunks * q_blocks_8 <= 1024) {
                dim3 grid(total_chunks, q_blocks_8);
                op4_fused_bk64_kernel<<<grid, 128, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
                return;
            }
            if (n_q <= 8) {
                dim3 grid((N_kv + 127) / 128, q_blocks_8);
                op4_fused_tiled_kernel<2><<<grid, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
                return;
            }
            dim3 grid((N_kv + 127) / 128, (n_q + 15) / 16);
            op4_fused_tiled_kernel<4><<<grid, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
            return;
        }
        if (n_q < 32) {
            dim3 grid((N_kv + 127) / 128, (n_q + 15) / 16);
            op4_fused_tiled_kernel<4><<<grid, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
            return;
        }
        dim3 grid((N_kv + 127) / 128, (n_q + 31) / 32);
        op4_fused_tiled_kernel<8><<<grid, 256, 0, stream>>>(q, k_cache, w, scores, chunk_max, n_q, N_kv);
        return;
    }

    dim3 g1(N_kv, n_q);
    op4_stage1_score_fallback<<<g1, 64, 0, stream>>>(q, k_cache, w, scores, n_q, N_kv, H_idx, D_idx);
    dim3 g2(N_kv / 64, n_q);
    op4_stage2_chunk_max_fallback<<<g2, 64, 0, stream>>>(scores, chunk_max, n_q, N_kv);
}
