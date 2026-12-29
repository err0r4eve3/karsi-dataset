// op1_gated_delta_net: Candidate 4 — Multi-warp CTA (TK=8 batched WSM q/k/v sharing, half-wave float4 direct state, FP32 IEEE sqrtf+fdiv) + zero-WSM small-tok path
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float gdn_warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

static __device__ __forceinline__ float gdn_half_sum32(float x) {
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 16, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 8, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 4, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 2, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 1, 64);
    return x;
}

static __device__ __forceinline__ float dot4_pair(float4 a, float4 b) {
    float p0 = a.x * b.x + a.y * b.y;
    float p1 = a.z * b.z + a.w * b.w;
    return p0 + p1;
}

// Path A: Single-wave zero-WSM zero-barrier half-wave float4 kernel (for n_tok <= 4)
__global__ __launch_bounds__(64) void op1_gdn_halfwave_vec4_8col_fp32_kernel(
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
    const int col_base = blockIdx.x * 8;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;
    if (col_base >= 128 || h >= H || seq >= n_seq) return;

    const int lane = threadIdx.x;
    const int half = lane >> 5;
    const int l32 = lane & 31;

    const size_t state_offset = ((size_t)seq * H + h) * (128 * 128) + (size_t)col_base * 128;
    const float4* s_in4 = reinterpret_cast<const float4*>(init_state + state_offset);
    float4* s_out4 = reinterpret_cast<float4*>(final_state + state_offset);

    float4 st[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        st[p] = s_in4[p * 64 + lane];
    }

    const size_t tok_stride = (size_t)H * 128;
    size_t base = ((size_t)seq * n_tok * H + h) * 128;
    size_t gb_idx = (size_t)seq * n_tok * H + h;

    for (int t = 0; t < n_tok; ++t) {
        const float4* qk_ptr = reinterpret_cast<const float4*>((half == 0 ? q : k) + base);
        float4 qk_mine = qk_ptr[l32];

        float v_mine = (lane < 8) ? v[base + col_base + lane] : 0.0f;

        float sq = gdn_half_sum32(dot4_pair(qk_mine, qk_mine));
        float inv_d = 1.0f / sqrtf(sq + eps);
        float inv_norm = (half == 0) ? (inv_d * qk_scale) : inv_d;
        qk_mine.x *= inv_norm;
        qk_mine.y *= inv_norm;
        qk_mine.z *= inv_norm;
        qk_mine.w *= inv_norm;

        float4 other;
        other.x = __shfl_xor_sync(0xffffffffffffffffULL, qk_mine.x, 32, 64);
        other.y = __shfl_xor_sync(0xffffffffffffffffULL, qk_mine.y, 32, 64);
        other.z = __shfl_xor_sync(0xffffffffffffffffULL, qk_mine.z, 32, 64);
        other.w = __shfl_xor_sync(0xffffffffffffffffULL, qk_mine.w, 32, 64);

        float4 qv = (half == 0) ? qk_mine : other;
        float4 kv_vec = (half == 0) ? other : qk_mine;

        float g_val = g[gb_idx];
        float b_val = beta[gb_idx];
        float decay = expf(g_val);

        float dk[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            st[p].x *= decay;
            st[p].y *= decay;
            st[p].z *= decay;
            st[p].w *= decay;
            dk[p] = dot4_pair(st[p], kv_vec);
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                dk[p] += __shfl_xor_sync(0xffffffffffffffffULL, dk[p], off, 64);
            }
        }

        float dq[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float vp = __shfl_sync(0xffffffffffffffffULL, v_mine, 2 * p + half, 64);
            float delta = (vp - dk[p]) * b_val;
            st[p].x = fmaf(kv_vec.x, delta, st[p].x);
            st[p].y = fmaf(kv_vec.y, delta, st[p].y);
            st[p].z = fmaf(kv_vec.z, delta, st[p].z);
            st[p].w = fmaf(kv_vec.w, delta, st[p].w);
            dq[p] = dot4_pair(st[p], qv);
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                dq[p] += __shfl_xor_sync(0xffffffffffffffffULL, dq[p], off, 64);
            }
        }

        float o_01 = ((lane >> 1) & 1) ? dq[1] : dq[0];
        float o_23 = ((lane >> 1) & 1) ? dq[3] : dq[2];
        float o_sel = ((lane >> 2) & 1) ? o_23 : o_01;
        float o_other = __shfl_xor_sync(0xffffffffffffffffULL, o_sel, 32, 64);
        if (lane < 8) {
            out[base + col_base + lane] = (lane & 1) ? o_other : o_sel;
        }

        base += tok_stride;
        gb_idx += H;
    }

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        s_out4[p * 64 + lane] = st[p];
    }
}

// Path B: 4-warp CTA sharing normalized q/k/v/g/beta across TK=8 tokens in WSM,
// with direct float4 register state and half-wave float4 5-shuffle reductions.
template <int PAIRS_PER_WARP, int TK>
struct CtaTokSmem {
    float q[TK][128];
    float k[TK][128];
    float v[TK][8 * PAIRS_PER_WARP];
    float decay[TK];
    float beta[TK];
};

template <int PAIRS_PER_WARP, int TK>
__global__ __launch_bounds__(256) void op1_gdn_cta4w_halfwave_kernel(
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
    constexpr int COLS_PER_WARP = 2 * PAIRS_PER_WARP;
    constexpr int COLS_PER_CTA = 4 * COLS_PER_WARP;
    __shared__ CtaTokSmem<PAIRS_PER_WARP, TK> smem;

    const int col_base = blockIdx.x * COLS_PER_CTA;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;
    if (col_base >= 128 || h >= H || seq >= n_seq) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6; // 0..3
    const int lane = tid & 63;    // 0..63
    const int half = lane >> 5;   // 0 or 1
    const int l32 = lane & 31;    // 0..31

    const int warp_col_base = col_base + warp_id * COLS_PER_WARP;
    const size_t state_offset = ((size_t)seq * H + h) * (128 * 128) + (size_t)warp_col_base * 128;
    const float4* s_in4 = reinterpret_cast<const float4*>(init_state + state_offset);
    float4* s_out4 = reinterpret_cast<float4*>(final_state + state_offset);

    float4 st[PAIRS_PER_WARP];
    #pragma unroll
    for (int p = 0; p < PAIRS_PER_WARP; ++p) {
        st[p] = s_in4[p * 64 + lane];
    }

    const size_t seq_tok_base = (size_t)seq * n_tok * H + h;

    for (int t0 = 0; t0 < n_tok; t0 += TK) {
        if (t0 > 0) __syncthreads();
        int rem = n_tok - t0;
        int chunk = (rem < TK) ? rem : TK;

        // Stage 1: Cooperative normalization of up to TK tokens across 4 warps
        for (int wt = warp_id; wt < chunk; wt += 4) {
            size_t gb_t = seq_tok_base + (size_t)(t0 + wt) * H;
            size_t t_base = gb_t * 128;

            const float4* qk_ptr = reinterpret_cast<const float4*>((half == 0 ? q : k) + t_base);
            float4 qk_mine = qk_ptr[l32];

            float sq = gdn_half_sum32(dot4_pair(qk_mine, qk_mine));
            float inv_d = 1.0f / sqrtf(sq + eps);
            float inv_norm = (half == 0) ? (inv_d * qk_scale) : inv_d;
            qk_mine.x *= inv_norm;
            qk_mine.y *= inv_norm;
            qk_mine.z *= inv_norm;
            qk_mine.w *= inv_norm;

            if (half == 0) {
                reinterpret_cast<float4*>(smem.q[wt])[l32] = qk_mine;
            } else {
                reinterpret_cast<float4*>(smem.k[wt])[l32] = qk_mine;
            }

            if (lane < (COLS_PER_CTA / 4)) {
                reinterpret_cast<float4*>(smem.v[wt])[lane] =
                    reinterpret_cast<const float4*>(v + t_base + col_base)[lane];
            }
            if (lane == 0) {
                smem.decay[wt] = expf(g[gb_t]);
                smem.beta[wt] = beta[gb_t];
            }
        }
        __syncthreads();

        // Stage 2 & 3: Sequential token recurrence on shared q/k/v
        for (int tt = 0; tt < chunk; ++tt) {
            float4 qv = reinterpret_cast<const float4*>(smem.q[tt])[l32];
            float4 kv_vec = reinterpret_cast<const float4*>(smem.k[tt])[l32];
            float decay = smem.decay[tt];
            float b_val = smem.beta[tt];

            float dk[PAIRS_PER_WARP];
            #pragma unroll
            for (int p = 0; p < PAIRS_PER_WARP; ++p) {
                st[p].x *= decay;
                st[p].y *= decay;
                st[p].z *= decay;
                st[p].w *= decay;
                dk[p] = dot4_pair(st[p], kv_vec);
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int p = 0; p < PAIRS_PER_WARP; ++p) {
                    dk[p] += __shfl_xor_sync(0xffffffffffffffffULL, dk[p], off, 64);
                }
            }

            float dq[PAIRS_PER_WARP];
            #pragma unroll
            for (int p = 0; p < PAIRS_PER_WARP; ++p) {
                float vp = smem.v[tt][warp_id * COLS_PER_WARP + 2 * p + half];
                float delta = (vp - dk[p]) * b_val;
                st[p].x = fmaf(kv_vec.x, delta, st[p].x);
                st[p].y = fmaf(kv_vec.y, delta, st[p].y);
                st[p].z = fmaf(kv_vec.z, delta, st[p].z);
                st[p].w = fmaf(kv_vec.w, delta, st[p].w);
                dq[p] = dot4_pair(st[p], qv);
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int p = 0; p < PAIRS_PER_WARP; ++p) {
                    dq[p] += __shfl_xor_sync(0xffffffffffffffffULL, dq[p], off, 64);
                }
            }

            if constexpr (PAIRS_PER_WARP == 4) {
                float o_01 = ((lane >> 1) & 1) ? dq[1] : dq[0];
                float o_23 = ((lane >> 1) & 1) ? dq[3] : dq[2];
                float o_sel = ((lane >> 2) & 1) ? o_23 : o_01;
                float o_other = __shfl_xor_sync(0xffffffffffffffffULL, o_sel, 32, 64);
                if (lane < 8) {
                    size_t out_idx = (seq_tok_base + (size_t)(t0 + tt) * H) * 128 + warp_col_base + lane;
                    out[out_idx] = (lane & 1) ? o_other : o_sel;
                }
            } else {
                float o_sel = ((lane >> 1) & 1) ? dq[1] : dq[0];
                float o_other = __shfl_xor_sync(0xffffffffffffffffULL, o_sel, 32, 64);
                if (lane < 4) {
                    size_t out_idx = (seq_tok_base + (size_t)(t0 + tt) * H) * 128 + warp_col_base + lane;
                    out[out_idx] = (lane & 1) ? o_other : o_sel;
                }
            }
        }
    }

    #pragma unroll
    for (int p = 0; p < PAIRS_PER_WARP; ++p) {
        s_out4[p * 64 + lane] = st[p];
    }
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

    const int lane = threadIdx.x; // 0..63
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

void launch_op1_gdn(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* init_state,
    float* out, float* final_state,
    int H, int S_v, int n_tok, int n_seq, float eps, float qk_scale,
    cudaStream_t stream
) {
    bool aligned16 = ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)v | (uintptr_t)init_state | (uintptr_t)final_state) & 15) == 0);
    if (S_v == 128 && aligned16) {
        if (n_tok <= 4) {
            dim3 grid(16, H, n_seq);
            dim3 block(64);
            op1_gdn_halfwave_vec4_8col_fp32_kernel<<<grid, block, 0, stream>>>(
                q, k, v, g, beta, init_state, out, final_state,
                H, n_tok, n_seq, eps, qk_scale
            );
            return;
        }
        if (n_seq == 1) {
            dim3 grid(8, H, n_seq);
            dim3 block(256);
            op1_gdn_cta4w_halfwave_kernel<2, 8><<<grid, block, 0, stream>>>(
                q, k, v, g, beta, init_state, out, final_state,
                H, n_tok, n_seq, eps, qk_scale
            );
            return;
        }
        dim3 grid(4, H, n_seq);
        dim3 block(256);
        op1_gdn_cta4w_halfwave_kernel<4, 8><<<grid, block, 0, stream>>>(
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
