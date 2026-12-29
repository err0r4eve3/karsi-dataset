// op4_lightning_indexer: Low-register-pressure fused 2-stage DSA Lightning Indexer for xcore1020 (Wave64)
// Optimizations over s0001:
// 1. One-pass D=128 load for n_q <= 4 (cuts barriers from 6 to 3, eliminates kt loop)
// 2. float4 LDS reads for Q + #pragma unroll 1 on dp4 inner loop to drop MTregisters
//    from 154-200 down to ~60-80, boosting staticMaxWarps/PEU from 2-3x to 5-6x.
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
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffULL, v, offset, 64));
    }
    if (lane == 0) {
        chunk_max[(size_t)qi * n_chunks + chunk] = v;
    }
}

// One-pass D=128 fused kernel for n_q <= 4: 4 waves = 4 heads, 3 barriers total.
template <int NQ_TILE>
__global__ __launch_bounds__(256) void op4_fused_small_nq_1pass_kernel(
    const float* __restrict__ q,      // [n_q, 4, 128]
    const half* __restrict__ k_cache, // [N_kv, 128]
    const float* __restrict__ w,      // [n_q, 4]
    float* __restrict__ scores,       // [n_q, N_kv]
    float* __restrict__ chunk_max,    // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    int chunk = blockIdx.x;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    __shared__ union {
        struct {
            uint32_t k[64][65];
            float4 q[NQ_TILE][4][32];
        } st;
        float reduce[4][NQ_TILE][64];
    } smem;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx = s * 256 + tid;
        int kv_r = idx >> 4;
        int vec_c = idx & 15;
        int kv_g = chunk * 64 + kv_r;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (kv_g < N_kv) {
            v = *reinterpret_cast<const uint4*>(
                k_cache + (size_t)kv_g * 128 + vec_c * 8
            );
        }
        smem.st.k[vec_c * 4 + 0][kv_r] = v.x;
        smem.st.k[vec_c * 4 + 1][kv_r] = v.y;
        smem.st.k[vec_c * 4 + 2][kv_r] = v.z;
        smem.st.k[vec_c * 4 + 3][kv_r] = v.w;
    }

    constexpr int TOTAL_Q_VECS = NQ_TILE * 4 * 32;
    for (int idx = tid; idx < TOTAL_Q_VECS; idx += 256) {
        int vec_c = idx & 31;
        int row = idx >> 5;
        int h = row & 3;
        int qi = row >> 2;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qi < n_q) {
            qv = *reinterpret_cast<const float4*>(
                q + ((size_t)qi * 4 + h) * 128 + vec_c * 4
            );
        }
        smem.st.q[qi][h][vec_c] = qv;
    }

    __syncthreads();

    float acc[NQ_TILE];
    #pragma unroll
    for (int qi = 0; qi < NQ_TILE; ++qi) {
        acc[qi] = 0.0f;
    }

    #pragma unroll 1
    for (int dp4 = 0; dp4 < 32; ++dp4) {
        uint32_t k_pk0 = smem.st.k[dp4 * 2 + 0][lane];
        uint32_t k_pk1 = smem.st.k[dp4 * 2 + 1][lane];
        float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&k_pk0));
        float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&k_pk1));
        #pragma unroll
        for (int qi = 0; qi < NQ_TILE; ++qi) {
            float4 qf = smem.st.q[qi][wave_id][dp4];
            acc[qi] = fmaf(qf.x, kf0.x, acc[qi]);
            acc[qi] = fmaf(qf.y, kf0.y, acc[qi]);
            acc[qi] = fmaf(qf.z, kf1.x, acc[qi]);
            acc[qi] = fmaf(qf.w, kf1.y, acc[qi]);
        }
    }

    __syncthreads();

    #pragma unroll
    for (int qi = 0; qi < NQ_TILE; ++qi) {
        if (qi < n_q) {
            float s = acc[qi];
            float contrib = (s > 0.0f) ? (w[(size_t)qi * 4 + wave_id] * s) : 0.0f;
            smem.reduce[wave_id][qi][lane] = contrib;
        }
    }
    __syncthreads();

    int kv_g = chunk * 64 + lane;
    int n_chunks = N_kv / 64;
    bool kv_valid = (kv_g < N_kv);
    bool chunk_valid = (chunk < n_chunks);

    for (int qi = wave_id; qi < n_q; qi += 4) {
        float total = smem.reduce[0][qi][lane]
                    + smem.reduce[1][qi][lane]
                    + smem.reduce[2][qi][lane]
                    + smem.reduce[3][qi][lane];
        if (kv_valid) {
            scores[(size_t)qi * N_kv + kv_g] = total;
        }
        if (chunk_valid) {
            float m = total;
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, off, 64));
            }
            if (lane == 0) {
                chunk_max[(size_t)qi * n_chunks + chunk] = m;
            }
        }
    }
}

// 2-pass BK=64 fused kernel for 5 <= n_q <= 8
template <int NQ_TILE>
__global__ __launch_bounds__(256) void op4_fused_small_nq_2pass_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int n_q, int N_kv
) {
    int chunk = blockIdx.x;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    __shared__ union {
        struct {
            uint32_t k[32][65];
            float4 q[NQ_TILE][4][16];
        } st;
        float reduce[4][NQ_TILE][64];
    } smem;

    float acc[NQ_TILE];
    #pragma unroll
    for (int qi = 0; qi < NQ_TILE; ++qi) {
        acc[qi] = 0.0f;
    }

    constexpr int TOTAL_Q_VECS = NQ_TILE * 4 * 16;

    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = s * 256 + tid;
            int kv_r = idx >> 3;
            int vec_c = idx & 7;
            int kv_g = chunk * 64 + kv_r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (kv_g < N_kv) {
                v = *reinterpret_cast<const uint4*>(
                    k_cache + (size_t)kv_g * 128 + kt * 64 + vec_c * 8
                );
            }
            smem.st.k[vec_c * 4 + 0][kv_r] = v.x;
            smem.st.k[vec_c * 4 + 1][kv_r] = v.y;
            smem.st.k[vec_c * 4 + 2][kv_r] = v.z;
            smem.st.k[vec_c * 4 + 3][kv_r] = v.w;
        }

        for (int idx = tid; idx < TOTAL_Q_VECS; idx += 256) {
            int vec_c = idx & 15;
            int row = idx >> 4;
            int h = row & 3;
            int qi = row >> 2;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi < n_q) {
                qv = *reinterpret_cast<const float4*>(
                    q + ((size_t)qi * 4 + h) * 128 + kt * 64 + vec_c * 4
                );
            }
            smem.st.q[qi][h][vec_c] = qv;
        }

        __syncthreads();

        #pragma unroll 1
        for (int dp4 = 0; dp4 < 16; ++dp4) {
            uint32_t k_pk0 = smem.st.k[dp4 * 2 + 0][lane];
            uint32_t k_pk1 = smem.st.k[dp4 * 2 + 1][lane];
            float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&k_pk0));
            float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&k_pk1));
            #pragma unroll
            for (int qi = 0; qi < NQ_TILE; ++qi) {
                float4 qf = smem.st.q[qi][wave_id][dp4];
                acc[qi] = fmaf(qf.x, kf0.x, acc[qi]);
                acc[qi] = fmaf(qf.y, kf0.y, acc[qi]);
                acc[qi] = fmaf(qf.z, kf1.x, acc[qi]);
                acc[qi] = fmaf(qf.w, kf1.y, acc[qi]);
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int qi = 0; qi < NQ_TILE; ++qi) {
        if (qi < n_q) {
            float s = acc[qi];
            float contrib = (s > 0.0f) ? (w[(size_t)qi * 4 + wave_id] * s) : 0.0f;
            smem.reduce[wave_id][qi][lane] = contrib;
        }
    }
    __syncthreads();

    int kv_g = chunk * 64 + lane;
    int n_chunks = N_kv / 64;
    bool kv_valid = (kv_g < N_kv);
    bool chunk_valid = (chunk < n_chunks);

    for (int qi = wave_id; qi < n_q; qi += 4) {
        float total = smem.reduce[0][qi][lane]
                    + smem.reduce[1][qi][lane]
                    + smem.reduce[2][qi][lane]
                    + smem.reduce[3][qi][lane];
        if (kv_valid) {
            scores[(size_t)qi * N_kv + kv_g] = total;
        }
        if (chunk_valid) {
            float m = total;
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, off, 64));
            }
            if (lane == 0) {
                chunk_max[(size_t)qi * n_chunks + chunk] = m;
            }
        }
    }
}

// Medium/Large n_q fused 2D-tiled kernel: [BM, 64] per CTA, BK=32 K-slice loop
// Uses float4 Q reads + #pragma unroll 1 on dp4 to keep MTregisters low and occupancy high.
template <int BM>
__global__ __launch_bounds__(256) void op4_fused_tiled_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int n_q, int N_kv
) {
    constexpr int R = BM / 4;
    int qi_base = blockIdx.x * BM;
    int chunk = blockIdx.y;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    __shared__ uint32_t s_k[16][65];
    __shared__ float4 s_q[BM][4][8];

    float acc[R][4];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            acc[r][h] = 0.0f;
        }
    }

    constexpr int TOTAL_Q_VECS = BM * 4 * 8;

    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        {
            int kv_r = tid >> 2;
            int vec_c = tid & 3;
            int kv_g = chunk * 64 + kv_r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (kv_g < N_kv) {
                v = *reinterpret_cast<const uint4*>(
                    k_cache + (size_t)kv_g * 128 + kt * 32 + vec_c * 8
                );
            }
            s_k[vec_c * 4 + 0][kv_r] = v.x;
            s_k[vec_c * 4 + 1][kv_r] = v.y;
            s_k[vec_c * 4 + 2][kv_r] = v.z;
            s_k[vec_c * 4 + 3][kv_r] = v.w;
        }

        #pragma unroll
        for (int idx = tid; idx < TOTAL_Q_VECS; idx += 256) {
            int vec_c = idx & 7;
            int row = idx >> 3;
            int h = row & 3;
            int qi_l = row >> 2;
            int qi_g = qi_base + qi_l;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi_g < n_q) {
                qv = *reinterpret_cast<const float4*>(
                    q + ((size_t)qi_g * 4 + h) * 128 + kt * 32 + vec_c * 4
                );
            }
            s_q[qi_l][h][vec_c] = qv;
        }

        __syncthreads();

        #pragma unroll 1
        for (int dp4 = 0; dp4 < 8; ++dp4) {
            uint32_t k_pk0 = s_k[dp4 * 2 + 0][lane];
            uint32_t k_pk1 = s_k[dp4 * 2 + 1][lane];
            float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&k_pk0));
            float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&k_pk1));
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    float4 qf = s_q[wave_id * R + r][h][dp4];
                    acc[r][h] = fmaf(qf.x, kf0.x, acc[r][h]);
                    acc[r][h] = fmaf(qf.y, kf0.y, acc[r][h]);
                    acc[r][h] = fmaf(qf.z, kf1.x, acc[r][h]);
                    acc[r][h] = fmaf(qf.w, kf1.y, acc[r][h]);
                }
            }
        }

        __syncthreads();
    }

    int kv_g = chunk * 64 + lane;
    int n_chunks = N_kv / 64;
    bool kv_valid = (kv_g < N_kv);
    bool chunk_valid = (chunk < n_chunks);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int qi = qi_base + wave_id * R + r;
        if (qi < n_q) {
            float total = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float s = acc[r][h];
                if (s > 0.0f) {
                    total = fmaf(w[(size_t)qi * 4 + h], s, total);
                }
            }
            if (kv_valid) {
                scores[(size_t)qi * N_kv + kv_g] = total;
            }
            if (chunk_valid) {
                float m = total;
                #pragma unroll
                for (int off = 32; off > 0; off >>= 1) {
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, off, 64));
                }
                if (lane == 0) {
                    chunk_max[(size_t)qi * n_chunks + chunk] = m;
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

    bool aligned16 = ((((uintptr_t)q | (uintptr_t)k_cache) & 15) == 0);
    if (H_idx == 4 && D_idx == 128 && aligned16) {
        int num_chunks = (N_kv + 63) / 64;
        if (n_q == 1) {
            op4_fused_small_nq_1pass_kernel<1><<<num_chunks, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        } else if (n_q == 2) {
            op4_fused_small_nq_1pass_kernel<2><<<num_chunks, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        } else if (n_q <= 4) {
            op4_fused_small_nq_1pass_kernel<4><<<num_chunks, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        } else if (n_q <= 8) {
            op4_fused_small_nq_2pass_kernel<8><<<num_chunks, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        } else if (n_q < 24) {
            dim3 grid((n_q + 15) / 16, num_chunks);
            op4_fused_tiled_kernel<16><<<grid, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        } else {
            dim3 grid((n_q + 31) / 32, num_chunks);
            op4_fused_tiled_kernel<32><<<grid, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv
            );
            return;
        }
    }

    dim3 g1(N_kv, n_q);
    op4_stage1_score_kernel<<<g1, 64, 0, stream>>>(q, k_cache, w, scores, n_q, N_kv, H_idx, D_idx);
    dim3 g2(N_kv / 64, n_q);
    op4_stage2_chunk_max_kernel<<<g2, 64, 0, stream>>>(scores, chunk_max, n_q, N_kv);
}
