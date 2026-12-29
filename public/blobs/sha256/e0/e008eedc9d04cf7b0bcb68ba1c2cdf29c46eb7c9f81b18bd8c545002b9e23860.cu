// op1_gated_delta_net: NemoChonk (Mistral-5) Gated DeltaNet SSM
// Optimized Wave64 kernel:
// 1. Grid fast-axis aligned to col_tile so CTAs for same (h, seq) hit L2 concurrently
// 2. cols_per_warp=8 (halves redundant q/k/g/beta work & improves ILP)
// 3. Vectorized 64-bit float2 loads/stores for s_in, s_out, q, k
// 4. Fused algebraic readout (o = decay*(s.q) + delta*(k.q)) + packed reduce-scatter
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

__global__ void __launch_bounds__(64) op1_gdn_opt128_kernel(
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

    const int lane = threadIdx.x; // 0..63
    const size_t state_off = (size_t)(seq * H + h) * 128 * 128;
    const float2* s_in2 = reinterpret_cast<const float2*>(init_state + state_off);
    float2* s_out2 = reinterpret_cast<float2*>(final_state + state_off);

    float st0[8], st1[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        float2 sv = s_in2[(col_base + c) * 64 + lane];
        st0[c] = sv.x;
        st1[c] = sv.y;
    }

    const bool hi32 = (lane & 32) != 0;
    const bool hi16 = (lane & 16) != 0;
    const bool hi8 = (lane & 8) != 0;
    const int col_group = lane >> 3;
    const int my_col = col_base + col_group;
    const bool is_group_leader = (lane & 7) == 0;

    for (int t = 0; t < n_tok; ++t) {
        const size_t tok_h = (size_t)(seq * n_tok + t) * H + h;
        const size_t base = tok_h * 128;

        const float2 qv = reinterpret_cast<const float2*>(q + base)[lane];
        const float2 kv_in = reinterpret_cast<const float2*>(k + base)[lane];
        float q0 = qv.x, q1 = qv.y;
        float k0 = kv_in.x, k1 = kv_in.y;

        const float g_val = g[tok_h];
        const float b_val = beta[tok_h];
        const float v_mine = v[base + my_col];
        const float decay = expf(g_val);

        // Compute partial norms & k.q dot product
        const float q_sq = q0 * q0 + q1 * q1;
        const float k_sq = k0 * k0 + k1 * k1;
        const float kq_dot = q0 * k0 + q1 * k1;

        // 3-way reduce-scatter for (q_sq, k_sq, kq_dot)
        float r0 = (hi32 ? kq_dot : q_sq) + __shfl_xor_sync(0xffffffffffffffffULL, hi32 ? q_sq : kq_dot, 32, 64);
        float r1 = (hi32 ? 0.0f : k_sq) + __shfl_xor_sync(0xffffffffffffffffULL, hi32 ? k_sq : 0.0f, 32, 64);
        float r = (hi16 ? r1 : r0) + __shfl_xor_sync(0xffffffffffffffffULL, hi16 ? r0 : r1, 16, 64);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            r += __shfl_xor_sync(0xffffffffffffffffULL, r, off, 64);
        }
        const float qs = __shfl_sync(0xffffffffffffffffULL, r, 0, 64);
        const float ks = __shfl_sync(0xffffffffffffffffULL, r, 16, 64);
        const float kq_raw = __shfl_sync(0xffffffffffffffffULL, r, 32, 64);

        const float q_inv = rsqrtf(qs + eps) * qk_scale;
        const float k_inv = rsqrtf(ks + eps);
        q0 *= q_inv; q1 *= q_inv;
        k0 *= k_inv; k1 *= k_inv;
        const float kq = kq_raw * q_inv * k_inv;

        // Compute all 8 columns' partial dot products (s.k) and (s.q)
        float sk[8], sq[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            sk[c] = st0[c] * k0 + st1[c] * k1;
            sq[c] = st0[c] * q0 + st1[c] * q1;
        }

        // Fused 16-value reduce-scatter across 8 groups of 8 lanes
        float sk4[4], sq4[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sk4[i] = (hi32 ? sk[i + 4] : sk[i]) + __shfl_xor_sync(0xffffffffffffffffULL, hi32 ? sk[i] : sk[i + 4], 32, 64);
            sq4[i] = (hi32 ? sq[i + 4] : sq[i]) + __shfl_xor_sync(0xffffffffffffffffULL, hi32 ? sq[i] : sq[i + 4], 32, 64);
        }
        float sk2[2], sq2[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            sk2[i] = (hi16 ? sk4[i + 2] : sk4[i]) + __shfl_xor_sync(0xffffffffffffffffULL, hi16 ? sk4[i] : sk4[i + 2], 16, 64);
            sq2[i] = (hi16 ? sq4[i + 2] : sq4[i]) + __shfl_xor_sync(0xffffffffffffffffULL, hi16 ? sq4[i] : sq4[i + 2], 16, 64);
        }
        float sk1 = (hi8 ? sk2[1] : sk2[0]) + __shfl_xor_sync(0xffffffffffffffffULL, hi8 ? sk2[0] : sk2[1], 8, 64);
        float sq1 = (hi8 ? sq2[1] : sq2[0]) + __shfl_xor_sync(0xffffffffffffffffULL, hi8 ? sq2[0] : sq2[1], 8, 64);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sk1 += __shfl_xor_sync(0xffffffffffffffffULL, sk1, off, 64);
            sq1 += __shfl_xor_sync(0xffffffffffffffffULL, sq1, off, 64);
        }

        const float kv_c = decay * sk1;
        const float delta_mine = (v_mine - kv_c) * b_val;
        const float o_mine = fmaf(delta_mine, kq, decay * sq1);
        if (is_group_leader) {
            out[base + my_col] = o_mine;
        }

        float delta[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            delta[c] = __shfl_sync(0xffffffffffffffffULL, delta_mine, c * 8, 64);
        }

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            st0[c] = fmaf(k0, delta[c], st0[c] * decay);
            st1[c] = fmaf(k1, delta[c], st1[c] * decay);
        }
    }

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        s_out2[(col_base + c) * 64 + lane] = make_float2(st0[c], st1[c]);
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

void launch_op1_gdn(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* init_state,
    float* out, float* final_state,
    int H, int S_v, int n_tok, int n_seq, float eps, float qk_scale,
    cudaStream_t stream
) {
    if (S_v == 128) {
        dim3 grid(16, H, n_seq);
        dim3 block(64);
        op1_gdn_opt128_kernel<<<grid, block, 0, stream>>>(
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
