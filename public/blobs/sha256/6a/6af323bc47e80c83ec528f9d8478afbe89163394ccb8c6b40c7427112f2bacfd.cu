// op1_gated_delta_net: NemoChonk (Mistral-5) Gated DeltaNet SSM
// Zero-LDS, zero-barrier single-warp CTA with L2-aligned grid(S_v/C, n_seq, H),
// float2 coalesced memory accesses, NR-refined rsqrtf, and packed C-way Wave64 reductions.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float gdn_warp_sum64(float x) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

static __device__ __forceinline__ float fast_rsqrt_nr(float x) {
    float r = rsqrtf(x);
    return r * fmaf(-0.5f * x, r * r, 1.5f);
}

static __device__ __forceinline__ float gdn_warp_sum64_2(float p0, float p1, int lane) {
    const unsigned long long mask = 0xffffffffffffffffULL;
    float acc = ((lane & 1) ? p1 : p0) + __shfl_xor_sync(mask, (lane & 1) ? p0 : p1, 1, 64);
    acc += __shfl_xor_sync(mask, acc, 2, 64);
    acc += __shfl_xor_sync(mask, acc, 4, 64);
    acc += __shfl_xor_sync(mask, acc, 8, 64);
    acc += __shfl_xor_sync(mask, acc, 16, 64);
    acc += __shfl_xor_sync(mask, acc, 32, 64);
    return acc;
}

static __device__ __forceinline__ float gdn_warp_sum64_4(float p0, float p1, float p2, float p3, int lane) {
    const unsigned long long mask = 0xffffffffffffffffULL;
    float s01 = ((lane & 1) ? p1 : p0) + __shfl_xor_sync(mask, (lane & 1) ? p0 : p1, 1, 64);
    float s23 = ((lane & 1) ? p3 : p2) + __shfl_xor_sync(mask, (lane & 1) ? p2 : p3, 1, 64);
    float acc = ((lane & 2) ? s23 : s01) + __shfl_xor_sync(mask, (lane & 2) ? s01 : s23, 2, 64);
    acc += __shfl_xor_sync(mask, acc, 4, 64);
    acc += __shfl_xor_sync(mask, acc, 8, 64);
    acc += __shfl_xor_sync(mask, acc, 16, 64);
    acc += __shfl_xor_sync(mask, acc, 32, 64);
    return acc;
}

static __device__ __forceinline__ float gdn_warp_sum64_8(const float p[8], int lane) {
    const unsigned long long mask = 0xffffffffffffffffULL;
    const bool b0 = (lane & 1) != 0;
    const bool b1 = (lane & 2) != 0;
    const bool b2 = (lane & 4) != 0;
    float s01 = (b0 ? p[1] : p[0]) + __shfl_xor_sync(mask, b0 ? p[0] : p[1], 1, 64);
    float s23 = (b0 ? p[3] : p[2]) + __shfl_xor_sync(mask, b0 ? p[2] : p[3], 1, 64);
    float s45 = (b0 ? p[5] : p[4]) + __shfl_xor_sync(mask, b0 ? p[4] : p[5], 1, 64);
    float s67 = (b0 ? p[7] : p[6]) + __shfl_xor_sync(mask, b0 ? p[6] : p[7], 1, 64);
    float t01 = (b1 ? s23 : s01) + __shfl_xor_sync(mask, b1 ? s01 : s23, 2, 64);
    float t23 = (b1 ? s67 : s45) + __shfl_xor_sync(mask, b1 ? s45 : s67, 2, 64);
    float acc = (b2 ? t23 : t01) + __shfl_xor_sync(mask, b2 ? t01 : t23, 4, 64);
    acc += __shfl_xor_sync(mask, acc, 8, 64);
    acc += __shfl_xor_sync(mask, acc, 16, 64);
    acc += __shfl_xor_sync(mask, acc, 32, 64);
    return acc;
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
    const float* s_in = init_state + ((size_t)(seq * H + h) * S_v * S_v);
    float* s_out = final_state + ((size_t)(seq * H + h) * S_v * S_v);

    float st0[4], st1[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col = col_base + c;
        st0[c] = s_in[col * S_v + lane];
        st1[c] = s_in[col * S_v + lane + 64];
    }

    for (int t = 0; t < n_tok; ++t) {
        const size_t base = ((size_t)(seq * n_tok + t) * H + h) * S_v;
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

        float g_val = g[(size_t)(seq * n_tok + t) * H + h];
        float b_val = beta[(size_t)(seq * n_tok + t) * H + h];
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

template <int COLS_PER_WARP>
__global__ __launch_bounds__(64)
void op1_gdn_fast_128_kernel(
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
    const int col_base = blockIdx.x * COLS_PER_WARP;
    const int seq = blockIdx.y;
    const int h = blockIdx.z;
    if (h >= H || seq >= n_seq || col_base >= 128) return;

    const int lane = threadIdx.x;
    const unsigned long long mask = 0xffffffffffffffffULL;
    const float* s_in = init_state + ((size_t)(seq * H + h) * 128 * 128);
    float* s_out = final_state + ((size_t)(seq * H + h) * 128 * 128);

    float st0[COLS_PER_WARP], st1[COLS_PER_WARP];
    #pragma unroll
    for (int c = 0; c < COLS_PER_WARP; ++c) {
        int col = col_base + c;
        float2 sv = reinterpret_cast<const float2*>(s_in + (size_t)col * 128)[lane];
        st0[c] = sv.x;
        st1[c] = sv.y;
    }

    for (int t = 0; t < n_tok; ++t) {
        const size_t base = ((size_t)(seq * n_tok + t) * H + h) * 128;
        const size_t gb_idx = (size_t)(seq * n_tok + t) * H + h;

        float2 qv = reinterpret_cast<const float2*>(q + base)[lane];
        float2 kv_in = reinterpret_cast<const float2*>(k + base)[lane];
        float g_val = g[gb_idx];
        float b_val = beta[gb_idx];

        float my_v = 0.0f;
        if (lane < COLS_PER_WARP) {
            my_v = v[base + col_base + lane];
        }

        float qs = gdn_warp_sum64(qv.x * qv.x + qv.y * qv.y);
        float ks = gdn_warp_sum64(kv_in.x * kv_in.x + kv_in.y * kv_in.y);
        float q_inv = fast_rsqrt_nr(qs + eps) * qk_scale;
        float k_inv = fast_rsqrt_nr(ks + eps);
        float q0 = qv.x * q_inv, q1 = qv.y * q_inv;
        float k0 = kv_in.x * k_inv, k1 = kv_in.y * k_inv;
        float decay = expf(g_val);

        float p[COLS_PER_WARP];
        #pragma unroll
        for (int c = 0; c < COLS_PER_WARP; ++c) {
            st0[c] *= decay;
            st1[c] *= decay;
            p[c] = st0[c] * k0 + st1[c] * k1;
        }

        float kv_lane;
        if constexpr (COLS_PER_WARP == 2) {
            kv_lane = gdn_warp_sum64_2(p[0], p[1], lane);
        } else if constexpr (COLS_PER_WARP == 4) {
            kv_lane = gdn_warp_sum64_4(p[0], p[1], p[2], p[3], lane);
        } else {
            kv_lane = gdn_warp_sum64_8(p, lane);
        }

        float my_delta = (my_v - kv_lane) * b_val;

        float oq[COLS_PER_WARP];
        #pragma unroll
        for (int c = 0; c < COLS_PER_WARP; ++c) {
            float d = __shfl_sync(mask, my_delta, c, 64);
            st0[c] = fmaf(k0, d, st0[c]);
            st1[c] = fmaf(k1, d, st1[c]);
            oq[c] = st0[c] * q0 + st1[c] * q1;
        }

        float o_lane;
        if constexpr (COLS_PER_WARP == 2) {
            o_lane = gdn_warp_sum64_2(oq[0], oq[1], lane);
        } else if constexpr (COLS_PER_WARP == 4) {
            o_lane = gdn_warp_sum64_4(oq[0], oq[1], oq[2], oq[3], lane);
        } else {
            o_lane = gdn_warp_sum64_8(oq, lane);
        }

        if (lane < COLS_PER_WARP) {
            out[base + col_base + lane] = o_lane;
        }
    }

    #pragma unroll
    for (int c = 0; c < COLS_PER_WARP; ++c) {
        int col = col_base + c;
        reinterpret_cast<float2*>(s_out + (size_t)col * 128)[lane] = make_float2(st0[c], st1[c]);
    }
}

void launch_op1_gdn(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* init_state,
    float* out, float* final_state,
    int H, int S_v, int n_tok, int n_seq, float eps, float qk_scale,
    cudaStream_t stream
) {
    bool aligned = ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)init_state | (uintptr_t)final_state) & 7ULL) == 0ULL);
    if (S_v == 128 && aligned) {
        if (n_seq <= 2 && n_tok <= 4) {
            dim3 grid(64, n_seq, H);
            dim3 block(64);
            op1_gdn_fast_128_kernel<2><<<grid, block, 0, stream>>>(
                q, k, v, g, beta, init_state, out, final_state,
                H, n_tok, n_seq, eps, qk_scale
            );
        } else if (n_seq >= 2) {
            dim3 grid(16, n_seq, H);
            dim3 block(64);
            op1_gdn_fast_128_kernel<8><<<grid, block, 0, stream>>>(
                q, k, v, g, beta, init_state, out, final_state,
                H, n_tok, n_seq, eps, qk_scale
            );
        } else {
            dim3 grid(32, n_seq, H);
            dim3 block(64);
            op1_gdn_fast_128_kernel<4><<<grid, block, 0, stream>>>(
                q, k, v, g, beta, init_state, out, final_state,
                H, n_tok, n_seq, eps, qk_scale
            );
        }
    } else {
        dim3 grid(H, n_seq, (S_v + 3) / 4);
        dim3 block(64);
        op1_gdn_control_kernel<<<grid, block, 0, stream>>>(
            q, k, v, g, beta, init_state, out, final_state,
            H, S_v, n_tok, n_seq, eps, qk_scale
        );
    }
}
