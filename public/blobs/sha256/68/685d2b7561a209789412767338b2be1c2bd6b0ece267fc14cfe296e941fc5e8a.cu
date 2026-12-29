// op1_gated_delta_net: Low-reg multi-warp LDS-staged T_TILE=8 B_COL=16 half-wave float4 kernel
// Exact IEEE double sqrt/exp for per-token normalization & decay to eliminate rsqrtf/expf radial ULP bias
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

struct __align__(16) GdnShared16x8 {
    float q[8][128];
    float k[8][128];
    float v[8][16];
    float out[8][16];
    float decay[8];
    float beta[8];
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

__global__ void __launch_bounds__(256) op1_gdn_fast16x8_kernel(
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
    constexpr int B_COL = 16;
    constexpr int T_TILE = 8;

    const int col_block = blockIdx.x;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int half = lane >> 5;
    const int sub = lane & 31;

    const int cta_col_base = col_block * B_COL;
    const int local_col_base = warp_id * 4 + half * 2;
    const int my_col_base = cta_col_base + local_col_base;

    __shared__ GdnShared16x8 smem;

    const float* s_in = init_state + (((size_t)seq * H + h) * 128 * 128);
    float* s_out = final_state + (((size_t)seq * H + h) * 128 * 128);

    float4 st0 = *reinterpret_cast<const float4*>(&s_in[(size_t)(my_col_base + 0) * 128 + sub * 4]);
    float4 st1 = *reinterpret_cast<const float4*>(&s_in[(size_t)(my_col_base + 1) * 128 + sub * 4]);

    for (int t0 = 0; t0 < n_tok; t0 += T_TILE) {
        const int tile_len = (n_tok - t0 < T_TILE) ? (n_tok - t0) : T_TILE;

        float4 qk_vec0, qk_vec1;
        int tt0 = warp_id * 2 + 0;
        int tt1 = warp_id * 2 + 1;
        if (tt0 < tile_len) {
            const size_t base = (((size_t)seq * n_tok + t0 + tt0) * H + h) * 128;
            const float* src = (half == 0) ? q : k;
            qk_vec0 = *reinterpret_cast<const float4*>(&src[base + sub * 4]);
        }
        if (tt1 < tile_len) {
            const size_t base = (((size_t)seq * n_tok + t0 + tt1) * H + h) * 128;
            const float* src = (half == 0) ? q : k;
            qk_vec1 = *reinterpret_cast<const float4*>(&src[base + sub * 4]);
        }

        if (tid < tile_len * 4) {
            int tt = tid >> 2;
            int f4 = tid & 3;
            const size_t base = (((size_t)seq * n_tok + t0 + tt) * H + h) * 128 + cta_col_base;
            *reinterpret_cast<float4*>(&smem.v[tt][f4 * 4]) =
                *reinterpret_cast<const float4*>(&v[base + f4 * 4]);
        }

        if (tid < tile_len) {
            const size_t gb_idx = ((size_t)seq * n_tok + t0 + tid) * H + h;
            smem.decay[tid] = (float)exp((double)g[gb_idx]);
            smem.beta[tid] = beta[gb_idx];
        }

        if (tt0 < tile_len) {
            float ss = __fadd_rn(__fadd_rn(__fmul_rn(qk_vec0.x, qk_vec0.x), __fmul_rn(qk_vec0.y, qk_vec0.y)),
                                 __fadd_rn(__fmul_rn(qk_vec0.z, qk_vec0.z), __fmul_rn(qk_vec0.w, qk_vec0.w)));
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, offset, 64);
            }
            float inv = (float)(((half == 0) ? (double)qk_scale : 1.0) / sqrt((double)ss + (double)eps));
            qk_vec0.x *= inv; qk_vec0.y *= inv; qk_vec0.z *= inv; qk_vec0.w *= inv;
            float* dst = (half == 0) ? &smem.q[tt0][sub * 4] : &smem.k[tt0][sub * 4];
            *reinterpret_cast<float4*>(dst) = qk_vec0;
        }
        if (tt1 < tile_len) {
            float ss = __fadd_rn(__fadd_rn(__fmul_rn(qk_vec1.x, qk_vec1.x), __fmul_rn(qk_vec1.y, qk_vec1.y)),
                                 __fadd_rn(__fmul_rn(qk_vec1.z, qk_vec1.z), __fmul_rn(qk_vec1.w, qk_vec1.w)));
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, offset, 64);
            }
            float inv = (float)(((half == 0) ? (double)qk_scale : 1.0) / sqrt((double)ss + (double)eps));
            qk_vec1.x *= inv; qk_vec1.y *= inv; qk_vec1.z *= inv; qk_vec1.w *= inv;
            float* dst = (half == 0) ? &smem.q[tt1][sub * 4] : &smem.k[tt1][sub * 4];
            *reinterpret_cast<float4*>(dst) = qk_vec1;
        }

        __syncthreads();

        for (int tt = 0; tt < tile_len; ++tt) {
            const float4 qv = *reinterpret_cast<const float4*>(&smem.q[tt][sub * 4]);
            const float4 kv_vec = *reinterpret_cast<const float4*>(&smem.k[tt][sub * 4]);
            const float decay_val = smem.decay[tt];
            const float b_val = smem.beta[tt];
            const float v0 = smem.v[tt][local_col_base + 0];
            const float v1 = smem.v[tt][local_col_base + 1];

            st0.x *= decay_val; st0.y *= decay_val; st0.z *= decay_val; st0.w *= decay_val;
            st1.x *= decay_val; st1.y *= decay_val; st1.z *= decay_val; st1.w *= decay_val;

            float a0 = __fadd_rn(__fadd_rn(__fmul_rn(st0.x, kv_vec.x), __fmul_rn(st0.y, kv_vec.y)),
                                 __fadd_rn(__fmul_rn(st0.z, kv_vec.z), __fmul_rn(st0.w, kv_vec.w)));
            float a1 = __fadd_rn(__fadd_rn(__fmul_rn(st1.x, kv_vec.x), __fmul_rn(st1.y, kv_vec.y)),
                                 __fadd_rn(__fmul_rn(st1.z, kv_vec.z), __fmul_rn(st1.w, kv_vec.w)));

            float v_red = gdn_reduce_o2(a0, a1, sub);
            float other = __shfl_xor_sync(0xffffffffffffffffULL, v_red, 1, 64);
            float kv0 = ((sub & 1) == 0) ? v_red : other;
            float kv1 = ((sub & 1) == 0) ? other : v_red;

            float d0 = (v0 - kv0) * b_val;
            float d1 = (v1 - kv1) * b_val;

            st0.x = fmaf(kv_vec.x, d0, st0.x);
            st0.y = fmaf(kv_vec.y, d0, st0.y);
            st0.z = fmaf(kv_vec.z, d0, st0.z);
            st0.w = fmaf(kv_vec.w, d0, st0.w);

            st1.x = fmaf(kv_vec.x, d1, st1.x);
            st1.y = fmaf(kv_vec.y, d1, st1.y);
            st1.z = fmaf(kv_vec.z, d1, st1.z);
            st1.w = fmaf(kv_vec.w, d1, st1.w);

            float b0 = __fadd_rn(__fadd_rn(__fmul_rn(st0.x, qv.x), __fmul_rn(st0.y, qv.y)),
                                 __fadd_rn(__fmul_rn(st0.z, qv.z), __fmul_rn(st0.w, qv.w)));
            float b1 = __fadd_rn(__fadd_rn(__fmul_rn(st1.x, qv.x), __fmul_rn(st1.y, qv.y)),
                                 __fadd_rn(__fmul_rn(st1.z, qv.z), __fmul_rn(st1.w, qv.w)));

            float o_val = gdn_reduce_o2(b0, b1, sub);
            if (sub < 2) {
                smem.out[tt][local_col_base + sub] = o_val;
            }
        }

        __syncthreads();

        if (tid < tile_len * 4) {
            int tt = tid >> 2;
            int f4 = tid & 3;
            const size_t base = (((size_t)seq * n_tok + t0 + tt) * H + h) * 128 + cta_col_base;
            *reinterpret_cast<float4*>(&out[base + f4 * 4]) =
                *reinterpret_cast<const float4*>(&smem.out[tt][f4 * 4]);
        }

        if (t0 + T_TILE < n_tok) {
            __syncthreads();
        }
    }

    *reinterpret_cast<float4*>(&s_out[(size_t)(my_col_base + 0) * 128 + sub * 4]) = st0;
    *reinterpret_cast<float4*>(&s_out[(size_t)(my_col_base + 1) * 128 + sub * 4]) = st1;
}

void launch_op1_gdn(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* init_state,
    float* out, float* final_state,
    int H, int S_v, int n_tok, int n_seq, float eps, float qk_scale,
    cudaStream_t stream
) {
    if (S_v == 128) {
        dim3 grid(128 / 16, H, n_seq);
        dim3 block(256);
        op1_gdn_fast16x8_kernel<<<grid, block, 0, stream>>>(
            q, k, v, g, beta, init_state, out, final_state,
            H, n_tok, n_seq, eps, qk_scale
        );
        return;
    }

    dim3 grid(H, n_seq, S_v / 4);
    dim3 block(64);
    op1_gdn_control_kernel<<<grid, block, 0, stream>>>(
        q, k, v, g, beta, init_state, out, final_state,
        H, S_v, n_tok, n_seq, eps, qk_scale
    );
}
