// op1_gated_delta_net: NemoChonk (Mistral-5) Gated DeltaNet SSM
// float2 coalesced q/k/state, float4 v/out, col-fast grid, software-pipelined loads, fp64 norm/decay to eliminate rsqrtf/expf ULP drift
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ void gdn_warp_sum64_d2(double& a, double& b) {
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

__global__ __launch_bounds__(64) void op1_gdn_vec_acc_kernel(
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

    float2 st[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col = col_base + c;
        st[c] = reinterpret_cast<const float2*>(s_in + (size_t)col * S_v)[lane];
    }

    if (n_tok > 0) {
        size_t hb_idx = (size_t)(seq * n_tok) * H + h;
        size_t base = hb_idx * S_v;

        float2 nq = reinterpret_cast<const float2*>(q + base)[lane];
        float2 nk = reinterpret_cast<const float2*>(k + base)[lane];
        float4 nv4 = reinterpret_cast<const float4*>(v + base + col_base)[0];
        float ng = g[hb_idx];
        float nb = beta[hb_idx];

        const double deps = (double)eps;
        const double dscale = (double)qk_scale;

        for (int t = 0; t < n_tok; ++t) {
            float2 qv = nq;
            float2 kv_in = nk;
            float4 v4 = nv4;
            float g_val = ng;
            float b_val = nb;
            size_t cur_base = base;

            double qs = (double)qv.x * (double)qv.x + (double)qv.y * (double)qv.y;
            double ks = (double)kv_in.x * (double)kv_in.x + (double)kv_in.y * (double)kv_in.y;
            gdn_warp_sum64_d2(qs, ks);

            float q_inv = (float)(dscale / sqrt(qs + deps));
            float k_inv = (float)(1.0 / sqrt(ks + deps));
            float decay = (float)exp((double)g_val);
            float q0 = qv.x * q_inv, q1 = qv.y * q_inv;
            float k0 = kv_in.x * k_inv, k1 = kv_in.y * k_inv;

            float s0_0 = st[0].x * decay, s1_0 = st[0].y * decay;
            float s0_1 = st[1].x * decay, s1_1 = st[1].y * decay;
            float s0_2 = st[2].x * decay, s1_2 = st[2].y * decay;
            float s0_3 = st[3].x * decay, s1_3 = st[3].y * decay;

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

            st[0].x = s0_0; st[0].y = s1_0;
            st[1].x = s0_1; st[1].y = s1_1;
            st[2].x = s0_2; st[2].y = s1_2;
            st[3].x = s0_3; st[3].y = s1_3;

            if (t + 1 < n_tok) {
                hb_idx += H;
                base = hb_idx * S_v;
                nq = reinterpret_cast<const float2*>(q + base)[lane];
                nk = reinterpret_cast<const float2*>(k + base)[lane];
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
        reinterpret_cast<float2*>(s_out + (size_t)col * S_v)[lane] = st[c];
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
    op1_gdn_vec_acc_kernel<<<grid, block, 0, stream>>>(
        q, k, v, g, beta, init_state, out, final_state,
        H, S_v, n_tok, n_seq, eps, qk_scale
    );
}
