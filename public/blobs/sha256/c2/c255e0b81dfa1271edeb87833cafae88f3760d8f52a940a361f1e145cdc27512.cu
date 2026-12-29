// op1_gated_delta_net: Multi-warp LDS-staged half-wave float4 vectorized kernel
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float gdn_warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

__global__ void op1_gdn_control_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ init_state,
    float* __restrict__ out,
    float* __restrict__ final_state,
    int H, int S_v, int n_tok, int n_seq, float eps, float qk_scale
) {
    const int h = blockIdx.x;
    const int seq = blockIdx.y;
    const int col_base = blockIdx.z * 4;
    if (h >= H || seq >= n_seq || col_base >= S_v) return;

    const int lane = threadIdx.x;
    const float* s_in = init_state + (((size_t)seq * H + h) * S_v * S_v);
    float* s_out = final_state + (((size_t)seq * H + h) * S_v * S_v);

    float st0[4], st1[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col = col_base + c;
        st0[c] = s_in[col * S_v + lane];
        st1[c] = s_in[col * S_v + lane + 64];
    }

    for (int t = 0; t < n_tok; ++t) {
        const size_t base = (((size_t)seq * n_tok + t) * H + h) * S_v;
        float q0 = q[base + lane];
        float q1 = q[base + lane + 64];
        float k0 = k[base + lane];
        float k1 = k[base + lane + 64];

        float qs = gdn_warp_sum64(q0 * q0 + q1 * q1);
        float ks = gdn_warp_sum64(k0 * k0 + k1 * k1);
        float q_inv = rsqrtf(qs + eps) * qk_scale;
        float k_inv = rsqrtf(ks + eps);
        q0 *= q_inv; q1 *= q_inv;
        k0 *= k_inv; k1 *= k_inv;

        float g_val = g[((size_t)seq * n_tok + t) * H + h];
        float b_val = beta[((size_t)seq * n_tok + t) * H + h];
        float decay = expf(g_val);

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col = col_base + c;
            float s0 = st0[c] * decay;
            float s1 = st1[c] * decay;
            float kv = gdn_warp_sum64(s0 * k0 + s1 * k1);
            float delta = (v[base + col] - kv) * b_val;
            s0 = fmaf(k0, delta, s0);
            s1 = fmaf(k1, delta, s1);
            st0[c] = s0;
            st1[c] = s1;
            float o_val = gdn_warp_sum64(s0 * q0 + s1 * q1);
            if (lane == 0) {
                out[base + col] = o_val;
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col = col_base + c;
        s_out[col * S_v + lane] = st0[c];
        s_out[col * S_v + lane + 64] = st1[c];
    }
}

template <int COLS>
struct GdnColsHelper;

template <>
struct GdnColsHelper<2> {
    static __device__ __forceinline__ void reduce_kv(const float a[2], float kv_red[2], int sub) {
        float v_red = gdn_reduce_o2(a[0], a[1], sub);
        float other = __shfl_xor_sync(0xffffffffffffffffULL, v_red, 1, 64);
        kv_red[0] = ((sub & 1) == 0) ? v_red : other;
        kv_red[1] = ((sub & 1) == 0) ? other : v_red;
    }
    static __device__ __forceinline__ float reduce_o(const float b[2], int sub) {
        return gdn_reduce_o2(b[0], b[1], sub);
    }
};

template <>
struct GdnColsHelper<4> {
    static __device__ __forceinline__ void reduce_kv(const float a[4], float kv_red[4], int sub) {
        float v_red = gdn_reduce_o4(a[0], a[1], a[2], a[3], sub);
        float v_p = __shfl_xor_sync(0xffffffffffffffffULL, v_red, 1, 64);
        float p02 = ((sub & 1) == 0) ? v_red : v_p;
        float p13 = ((sub & 1) == 0) ? v_p : v_red;
        float o02 = __shfl_xor_sync(0xffffffffffffffffULL, p02, 2, 64);
        float o13 = __shfl_xor_sync(0xffffffffffffffffULL, p13, 2, 64);
        kv_red[0] = ((sub & 2) == 0) ? p02 : o02;
        kv_red[1] = ((sub & 2) == 0) ? p13 : o13;
        kv_red[2] = ((sub & 2) == 0) ? o02 : p02;
        kv_red[3] = ((sub & 2) == 0) ? o13 : p13;
    }
    static __device__ __forceinline__ float reduce_o(const float b[4], int sub) {
        return gdn_reduce_o4(b[0], b[1], b[2], b[3], sub);
    }
};

template <int B_COL, int T_TILE>
struct __align__(16) GdnShared {
    float q[T_TILE][128];
    float k[T_TILE][128];
    float v[T_TILE][B_COL];
    float out[T_TILE][B_COL];
    float decay[T_TILE];
    float beta[T_TILE];
};

static __device__ __forceinline__ float gdn_reduce_o2(float a0, float a1, int sub) {
    float send = ((sub & 1) == 0) ? a1 : a0;
    float keep = ((sub & 1) == 0) ? a0 : a1;
    float v = keep + __shfl_xor_sync(0xffffffffffffffffULL, send, 1, 64);
    #pragma unroll
    for (int offset = 2; offset <= 16; offset <<= 1) {
        v += __shfl_xor_sync(0xffffffffffffffffULL, v, offset, 64);
    }
    return v;
}

static __device__ __forceinline__ float gdn_reduce_o4(float a0, float a1, float a2, float a3, int sub) {
    float send01 = ((sub & 1) == 0) ? a1 : a0;
    float keep01 = ((sub & 1) == 0) ? a0 : a1;
    float s01 = keep01 + __shfl_xor_sync(0xffffffffffffffffULL, send01, 1, 64);

    float send23 = ((sub & 1) == 0) ? a3 : a2;
    float keep23 = ((sub & 1) == 0) ? a2 : a3;
    float s23 = keep23 + __shfl_xor_sync(0xffffffffffffffffULL, send23, 1, 64);

    float send_p = ((sub & 2) == 0) ? s23 : s01;
    float keep_p = ((sub & 2) == 0) ? s01 : s23;
    float v = keep_p + __shfl_xor_sync(0xffffffffffffffffULL, send_p, 2, 64);

    #pragma unroll
    for (int offset = 4; offset <= 16; offset <<= 1) {
        v += __shfl_xor_sync(0xffffffffffffffffULL, v, offset, 64);
    }
    return v;
}

template <int COLS>
struct GdnColsHelper;

template <>
struct GdnColsHelper<2> {
    static __device__ __forceinline__ void reduce_kv(const float a[2], float kv_red[2], int sub) {
        float v_red = gdn_reduce_o2(a[0], a[1], sub);
        float other = __shfl_xor_sync(0xffffffffffffffffULL, v_red, 1, 64);
        kv_red[0] = ((sub & 1) == 0) ? v_red : other;
        kv_red[1] = ((sub & 1) == 0) ? other : v_red;
    }
    static __device__ __forceinline__ float reduce_o(const float b[2], int sub) {
        return gdn_reduce_o2(b[0], b[1], sub);
    }
};

template <>
struct GdnColsHelper<4> {
    static __device__ __forceinline__ void reduce_kv(const float a[4], float kv_red[4], int sub) {
        float v_red = gdn_reduce_o4(a[0], a[1], a[2], a[3], sub);
        float v_p = __shfl_xor_sync(0xffffffffffffffffULL, v_red, 1, 64);
        float p02 = ((sub & 1) == 0) ? v_red : v_p;
        float p13 = ((sub & 1) == 0) ? v_p : v_red;
        float o02 = __shfl_xor_sync(0xffffffffffffffffULL, p02, 2, 64);
        float o13 = __shfl_xor_sync(0xffffffffffffffffULL, p13, 2, 64);
        kv_red[0] = ((sub & 2) == 0) ? p02 : o02;
        kv_red[1] = ((sub & 2) == 0) ? p13 : o13;
        kv_red[2] = ((sub & 2) == 0) ? o02 : p02;
        kv_red[3] = ((sub & 2) == 0) ? o13 : p13;
    }
    static __device__ __forceinline__ float reduce_o(const float b[4], int sub) {
        return gdn_reduce_o4(b[0], b[1], b[2], b[3], sub);
    }
};

template <int B_COL, int T_TILE>
__global__ void __launch_bounds__(256) op1_gdn_tiled_smem_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ init_state,
    float* __restrict__ out,
    float* __restrict__ final_state,
    int H, int n_tok, int n_seq, float eps, float qk_scale
) {
    constexpr int COLS_PER_HALF = B_COL / 8; // 4 warps * 2 halves = 8 half-waves
    constexpr int TOK_PER_WARP = T_TILE / 4; // 4 warps
    constexpr int V_F4_PER_TOK = B_COL / 4;

    const int col_block = blockIdx.x;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int half = lane >> 5;
    const int sub = lane & 31;

    const int cta_col_base = col_block * B_COL;
    const int local_col_base = warp_id * (2 * COLS_PER_HALF) + half * COLS_PER_HALF;
    const int my_col_base = cta_col_base + local_col_base;

    __shared__ GdnShared<B_COL, T_TILE> smem;

    const float* s_in = init_state + (((size_t)seq * H + h) * 128 * 128);
    float* s_out = final_state + (((size_t)seq * H + h) * 128 * 128);

    float4 st[COLS_PER_HALF];
    #pragma unroll
    for (int c = 0; c < COLS_PER_HALF; ++c) {
        st[c] = *reinterpret_cast<const float4*>(&s_in[(size_t)(my_col_base + c) * 128 + sub * 4]);
    }

    for (int t0 = 0; t0 < n_tok; t0 += T_TILE) {
        const int tile_len = (n_tok - t0 < T_TILE) ? (n_tok - t0) : T_TILE;

        // Issue global loads for q/k (all warps), v (tid < tile_len * V_F4_PER_TOK), g/beta (tid < tile_len)
        float4 qk_vec[TOK_PER_WARP];
        #pragma unroll
        for (int m = 0; m < TOK_PER_WARP; ++m) {
            int tt = warp_id * TOK_PER_WARP + m;
            if (tt < tile_len) {
                const size_t base = (((size_t)seq * n_tok + t0 + tt) * H + h) * 128;
                const float* src = (half == 0) ? q : k;
                qk_vec[m] = *reinterpret_cast<const float4*>(&src[base + sub * 4]);
            }
        }

        if (tid < tile_len * V_F4_PER_TOK) {
            int tt = tid / V_F4_PER_TOK;
            int f4 = tid - tt * V_F4_PER_TOK;
            const size_t base = (((size_t)seq * n_tok + t0 + tt) * H + h) * 128 + cta_col_base;
            *reinterpret_cast<float4*>(&smem.v[tt][f4 * 4]) =
                *reinterpret_cast<const float4*>(&v[base + f4 * 4]);
        }

        if (tid < tile_len) {
            const size_t gb_idx = ((size_t)seq * n_tok + t0 + tid) * H + h;
            smem.decay[tid] = expf(g[gb_idx]);
            smem.beta[tid] = beta[gb_idx];
        }

        #pragma unroll
        for (int m = 0; m < TOK_PER_WARP; ++m) {
            int tt = warp_id * TOK_PER_WARP + m;
            if (tt < tile_len) {
                float ss = qk_vec[m].x * qk_vec[m].x + qk_vec[m].y * qk_vec[m].y
                         + qk_vec[m].z * qk_vec[m].z + qk_vec[m].w * qk_vec[m].w;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, offset, 64);
                }
                float inv = rsqrtf(ss + eps) * ((half == 0) ? qk_scale : 1.0f);
                qk_vec[m].x *= inv;
                qk_vec[m].y *= inv;
                qk_vec[m].z *= inv;
                qk_vec[m].w *= inv;
                float* dst = (half == 0) ? &smem.q[tt][sub * 4] : &smem.k[tt][sub * 4];
                *reinterpret_cast<float4*>(dst) = qk_vec[m];
            }
        }

        __syncthreads();

        for (int tt = 0; tt < tile_len; ++tt) {
            const float4 qv = *reinterpret_cast<const float4*>(&smem.q[tt][sub * 4]);
            const float4 kv_vec = *reinterpret_cast<const float4*>(&smem.k[tt][sub * 4]);
            const float decay_val = smem.decay[tt];
            const float b_val = smem.beta[tt];

            float v_val[COLS_PER_HALF];
            #pragma unroll
            for (int c = 0; c < COLS_PER_HALF; ++c) {
                v_val[c] = smem.v[tt][local_col_base + c];
            }

            float a[COLS_PER_HALF];
            #pragma unroll
            for (int c = 0; c < COLS_PER_HALF; ++c) {
                st[c].x *= decay_val;
                st[c].y *= decay_val;
                st[c].z *= decay_val;
                st[c].w *= decay_val;
                a[c] = st[c].x * kv_vec.x + st[c].y * kv_vec.y + st[c].z * kv_vec.z + st[c].w * kv_vec.w;
            }

            float kv_red[COLS_PER_HALF];
            GdnColsHelper<COLS_PER_HALF>::reduce_kv(a, kv_red, sub);

            float b_dot[COLS_PER_HALF];
            #pragma unroll
            for (int c = 0; c < COLS_PER_HALF; ++c) {
                float delta = (v_val[c] - kv_red[c]) * b_val;
                st[c].x = fmaf(kv_vec.x, delta, st[c].x);
                st[c].y = fmaf(kv_vec.y, delta, st[c].y);
                st[c].z = fmaf(kv_vec.z, delta, st[c].z);
                st[c].w = fmaf(kv_vec.w, delta, st[c].w);
                b_dot[c] = st[c].x * qv.x + st[c].y * qv.y + st[c].z * qv.z + st[c].w * qv.w;
            }

            float o_val = GdnColsHelper<COLS_PER_HALF>::reduce_o(b_dot, sub);

            if (sub < COLS_PER_HALF) {
                smem.out[tt][local_col_base + sub] = o_val;
            }
        }

        __syncthreads();

        if (tid < tile_len * V_F4_PER_TOK) {
            int tt = tid / V_F4_PER_TOK;
            int f4 = tid - tt * V_F4_PER_TOK;
            const size_t base = (((size_t)seq * n_tok + t0 + tt) * H + h) * 128 + cta_col_base;
            *reinterpret_cast<float4*>(&out[base + f4 * 4]) =
                *reinterpret_cast<const float4*>(&smem.out[tt][f4 * 4]);
        }

        if (t0 + T_TILE < n_tok) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int c = 0; c < COLS_PER_HALF; ++c) {
        *reinterpret_cast<float4*>(&s_out[(size_t)(my_col_base + c) * 128 + sub * 4]) = st[c];
    }
}

void launch_op1_gdn(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* init_state,
    float* out, float* final_state,
    int H, int S_v, int n_tok, int n_seq, float eps, float qk_scale,
    cudaStream_t stream
) {
    if (S_v == 128) {
        if (n_seq <= 2) {
            constexpr int B_COL = 16;
            constexpr int T_TILE = 16;
            dim3 grid(128 / B_COL, H, n_seq);
            dim3 block(256);
            op1_gdn_tiled_smem_kernel<B_COL, T_TILE><<<grid, block, 0, stream>>>(
                q, k, v, g, beta, init_state, out, final_state,
                H, n_tok, n_seq, eps, qk_scale
            );
        } else {
            constexpr int B_COL = 32;
            constexpr int T_TILE = 16;
            dim3 grid(128 / B_COL, H, n_seq);
            dim3 block(256);
            op1_gdn_tiled_smem_kernel<B_COL, T_TILE><<<grid, block, 0, stream>>>(
                q, k, v, g, beta, init_state, out, final_state,
                H, n_tok, n_seq, eps, qk_scale
            );
        }
        return;
    }

    dim3 grid(H, n_seq, S_v / 4);
    dim3 block(64);
    op1_gdn_control_kernel<<<grid, block, 0, stream>>>(
        q, k, v, g, beta, init_state, out, final_state,
        H, S_v, n_tok, n_seq, eps, qk_scale
    );
}
