// op1_gated_delta_net: Candidate 2 — 4-warp CTA (16 cols), float4 state staging, TK=4 shared q/k norm, interleaved 4-col recurrence
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float gdn_warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

template <int TK>
struct Op1Smem {
    float state[16][132];
    float q[TK][128];
    float k[TK][128];
    float v[TK][16];
    float decay[TK];
    float beta[TK];
};

__global__ __launch_bounds__(256) void op1_gdn_cta4w_16col_kernel(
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
    constexpr int TK = 4;
    __shared__ Op1Smem<TK> smem;

    const int col_base = blockIdx.x * 16;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;
    if (col_base >= 128 || h >= H || seq >= n_seq) return;

    const int tid = threadIdx.x;   // 0..255
    const int warp_id = tid >> 6;  // 0..3
    const int lane = tid & 63;     // 0..63

    const size_t state_offset = ((size_t)seq * H + h) * (128 * 128) + (size_t)col_base * 128;
    const float4* s_in4 = reinterpret_cast<const float4*>(init_state + state_offset);
    float4* s_out4 = reinterpret_cast<float4*>(final_state + state_offset);

    // Coalesced 128-bit load of 16x128 state tile into WSM
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int idx4 = p * 256 + tid;
        int r = idx4 >> 5;
        int c4 = idx4 & 31;
        float4 v4 = s_in4[idx4];
        smem.state[r][c4 * 4 + 0] = v4.x;
        smem.state[r][c4 * 4 + 1] = v4.y;
        smem.state[r][c4 * 4 + 2] = v4.z;
        smem.state[r][c4 * 4 + 3] = v4.w;
    }
    __syncthreads();

    float st0[4], st1[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int r = warp_id * 4 + c;
        st0[c] = smem.state[r][lane];
        st1[c] = smem.state[r][lane + 64];
    }

    const size_t seq_tok_base = (size_t)seq * n_tok * H + h;
    const size_t tok_stride = (size_t)H * 128;

    for (int t0 = 0; t0 < n_tok; t0 += TK) {
        if (t0 > 0) __syncthreads();
        int rem = n_tok - t0;
        int chunk = (rem < TK) ? rem : TK;

        // Stage 1: Each warp normalizes 1 token in parallel (exact baseline arithmetic)
        if (warp_id < chunk) {
            size_t gb_t = seq_tok_base + (size_t)(t0 + warp_id) * H;
            size_t t_base = gb_t * 128;

            float q0 = q[t_base + lane];
            float q1 = q[t_base + lane + 64];
            float k0 = k[t_base + lane];
            float k1 = k[t_base + lane + 64];

            float qs = gdn_warp_sum64(q0 * q0 + q1 * q1);
            float ks = gdn_warp_sum64(k0 * k0 + k1 * k1);
            float q_inv = rsqrtf(qs + eps) * qk_scale;
            float k_inv = rsqrtf(ks + eps);

            smem.q[warp_id][lane] = q0 * q_inv;
            smem.q[warp_id][lane + 64] = q1 * q_inv;
            smem.k[warp_id][lane] = k0 * k_inv;
            smem.k[warp_id][lane + 64] = k1 * k_inv;

            if (lane < 4) {
                float4 vv = reinterpret_cast<const float4*>(v + t_base + col_base)[lane];
                smem.v[warp_id][lane * 4 + 0] = vv.x;
                smem.v[warp_id][lane * 4 + 1] = vv.y;
                smem.v[warp_id][lane * 4 + 2] = vv.z;
                smem.v[warp_id][lane * 4 + 3] = vv.w;
            }
            if (lane == 0) {
                smem.decay[warp_id] = expf(g[gb_t]);
                smem.beta[warp_id] = beta[gb_t];
            }
        }
        __syncthreads();

        // Stage 2 & 3: Recurrence across chunk tokens with interleaved 4-column reductions
        for (int tt = 0; tt < chunk; ++tt) {
            float q0 = smem.q[tt][lane];
            float q1 = smem.q[tt][lane + 64];
            float k0 = smem.k[tt][lane];
            float k1 = smem.k[tt][lane + 64];
            float decay = smem.decay[tt];
            float b_val = smem.beta[tt];

            float kv[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                st0[c] *= decay;
                st1[c] *= decay;
                kv[c] = st0[c] * k0 + st1[c] * k1;
            }

            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    kv[c] += __shfl_xor_sync(0xffffffffffffffffULL, kv[c], off, 64);
                }
            }

            float dq[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float v_val = smem.v[tt][warp_id * 4 + c];
                float delta = (v_val - kv[c]) * b_val;
                st0[c] = fmaf(k0, delta, st0[c]);
                st1[c] = fmaf(k1, delta, st1[c]);
                dq[c] = st0[c] * q0 + st1[c] * q1;
            }

            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    dq[c] += __shfl_xor_sync(0xffffffffffffffffULL, dq[c], off, 64);
                }
            }

            if (lane == 0) {
                size_t out_idx = (seq_tok_base + (size_t)(t0 + tt) * H) * 128 + col_base + warp_id * 4;
                *reinterpret_cast<float4*>(out + out_idx) = make_float4(dq[0], dq[1], dq[2], dq[3]);
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int r = warp_id * 4 + c;
        smem.state[r][lane] = st0[c];
        smem.state[r][lane + 64] = st1[c];
    }
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int idx4 = p * 256 + tid;
        int r = idx4 >> 5;
        int c4 = idx4 & 31;
        s_out4[idx4] = make_float4(
            smem.state[r][c4 * 4 + 0],
            smem.state[r][c4 * 4 + 1],
            smem.state[r][c4 * 4 + 2],
            smem.state[r][c4 * 4 + 3]
        );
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
    bool aligned16 = ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)v | (uintptr_t)init_state | (uintptr_t)out | (uintptr_t)final_state) & 15) == 0);
    if (S_v == 128 && aligned16) {
        dim3 grid(8, H, n_seq);
        dim3 block(256);
        op1_gdn_cta4w_16col_kernel<<<grid, block, 0, stream>>>(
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
