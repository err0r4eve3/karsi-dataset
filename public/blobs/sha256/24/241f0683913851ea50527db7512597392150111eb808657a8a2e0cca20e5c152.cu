// op1_gated_delta_net: NemoChonk (Mistral-5) Gated DeltaNet SSM
// Exact (lane, lane+64) pairing (0 ULP drift), float4 v/out, interleaved x2/x4 reductions, software-pipelined next-token loads, col-fast grid
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ void gdn_warp_sum64_x2(float& a, float& b) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xffffffffffffffffULL, a, offset, 64);
        b += __shfl_xor_sync(0xffffffffffffffffULL, b, offset, 64);
    }
}

static __device__ __forceinline__ void gdn_warp_sum64_x4(float& a, float& b, float& c, float& d) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xffffffffffffffffULL, a, offset, 64);
        b += __shfl_xor_sync(0xffffffffffffffffULL, b, offset, 64);
        c += __shfl_xor_sync(0xffffffffffffffffULL, c, offset, 64);
        d += __shfl_xor_sync(0xffffffffffffffffULL, d, offset, 64);
    }
}

__global__ __launch_bounds__(64) void op1_gdn_pipe_kernel(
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
    const int col_base = blockIdx.x * 4;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;
    if (h >= H || seq >= n_seq || col_base >= S_v) return;

    const int lane = threadIdx.x; // 0..63
    const float* s_in = init_state + ((size_t)(seq * H + h) * S_v * S_v);
    float* s_out = final_state + ((size_t)(seq * H + h) * S_v * S_v);

    float st0[4], st1[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col = col_base + c;
        st0[c] = s_in[(size_t)col * S_v + lane];
        st1[c] = s_in[(size_t)col * S_v + lane + 64];
    }

    if (n_tok > 0) {
        size_t hb_idx = (size_t)(seq * n_tok) * H + h;
        size_t base = hb_idx * S_v;

        float nq0 = q[base + lane];
        float nq1 = q[base + lane + 64];
        float nk0 = k[base + lane];
        float nk1 = k[base + lane + 64];
        float4 nv4 = reinterpret_cast<const float4*>(v + base + col_base)[0];
        float ng = g[hb_idx];
        float nb = beta[hb_idx];

        for (int t = 0; t < n_tok; ++t) {
            float q0 = nq0, q1 = nq1;
            float k0 = nk0, k1 = nk1;
            float4 v4 = nv4;
            float g_val = ng;
            float b_val = nb;
            size_t cur_base = base;

            float qs = q0 * q0 + q1 * q1;
            float ks = k0 * k0 + k1 * k1;
            gdn_warp_sum64_x2(qs, ks);

            float q_inv = rsqrtf(qs + eps) * qk_scale;
            float k_inv = rsqrtf(ks + eps);
            float decay = expf(g_val);
            q0 *= q_inv; q1 *= q_inv;
            k0 *= k_inv; k1 *= k_inv;

            float s0_0 = st0[0] * decay, s1_0 = st1[0] * decay;
            float s0_1 = st0[1] * decay, s1_1 = st1[1] * decay;
            float s0_2 = st0[2] * decay, s1_2 = st1[2] * decay;
            float s0_3 = st0[3] * decay, s1_3 = st1[3] * decay;

            float kv0 = s0_0 * k0 + s1_0 * k1;
            float kv1 = s0_1 * k0 + s1_1 * k1;
            float kv2 = s0_2 * k0 + s1_2 * k1;
            float kv3 = s0_3 * k0 + s1_3 * k1;
            gdn_warp_sum64_x4(kv0, kv1, kv2, kv3);

            float d0 = (v4.x - kv0) * b_val;
            float d1 = (v4.y - kv1) * b_val;
            float d2 = (v4.z - kv2) * b_val;
            float d3 = (v4.w - kv3) * b_val;

            s0_0 = fmaf(k0, d0, s0_0); s1_0 = fmaf(k1, d0, s1_0);
            s0_1 = fmaf(k0, d1, s0_1); s1_1 = fmaf(k1, d1, s1_1);
            s0_2 = fmaf(k0, d2, s0_2); s1_2 = fmaf(k1, d2, s1_2);
            s0_3 = fmaf(k0, d3, s0_3); s1_3 = fmaf(k1, d3, s1_3);

            st0[0] = s0_0; st1[0] = s1_0;
            st0[1] = s0_1; st1[1] = s1_1;
            st0[2] = s0_2; st1[2] = s1_2;
            st0[3] = s0_3; st1[3] = s1_3;

            // Issue next token's global loads before computing output dot-product reduction
            if (t + 1 < n_tok) {
                hb_idx += H;
                base = hb_idx * S_v;
                nq0 = q[base + lane];
                nq1 = q[base + lane + 64];
                nk0 = k[base + lane];
                nk1 = k[base + lane + 64];
                nv4 = reinterpret_cast<const float4*>(v + base + col_base)[0];
                ng = g[hb_idx];
                nb = beta[hb_idx];
            }

            float o0 = s0_0 * q0 + s1_0 * q1;
            float o1 = s0_1 * q0 + s1_1 * q1;
            float o2 = s0_2 * q0 + s1_2 * q1;
            float o3 = s0_3 * q0 + s1_3 * q1;
            gdn_warp_sum64_x4(o0, o1, o2, o3);

            if (lane == 0) {
                reinterpret_cast<float4*>(out + cur_base + col_base)[0] = make_float4(o0, o1, o2, o3);
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col = col_base + c;
        s_out[(size_t)col * S_v + lane] = st0[c];
        s_out[(size_t)col * S_v + lane + 64] = st1[c];
    }
}

void launch_op1_gdn(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* init_state,
    float* out, float* final_state,
    int H, int S_v, int n_tok, int n_seq, float eps, float qk_scale,
    cudaStream_t stream
) {
    dim3 grid(S_v / 4, H, n_seq);
    dim3 block(64);
    op1_gdn_pipe_kernel<<<grid, block, 0, stream>>>(
        q, k, v, g, beta, init_state, out, final_state,
        H, S_v, n_tok, n_seq, eps, qk_scale
    );
}
