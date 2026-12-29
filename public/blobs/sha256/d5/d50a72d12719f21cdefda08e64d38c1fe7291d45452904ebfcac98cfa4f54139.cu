// op1_gated_delta_net: NemoChonk (Mistral-5) Gated DeltaNet SSM
// BV=8 cols/wave, float2 coalesced loads/stores, reduce-scatter shuffles (35 vs 120 shuffles/8 cols), grid fast axis = col
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float gdn_reduce_scatter8(const float x[8], int lane) {
    const int b0 = lane & 1;
    const int b1 = (lane >> 1) & 1;
    const int b2 = (lane >> 2) & 1;

    float y[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float keep = b0 ? x[2 * i + 1] : x[2 * i];
        float send = b0 ? x[2 * i]     : x[2 * i + 1];
        y[i] = keep + __shfl_xor_sync(0xffffffffffffffffULL, send, 1, 64);
    }

    float z[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        float keep = b1 ? y[2 * j + 1] : y[2 * j];
        float send = b1 ? y[2 * j]     : y[2 * j + 1];
        z[j] = keep + __shfl_xor_sync(0xffffffffffffffffULL, send, 2, 64);
    }

    float keep2 = b2 ? z[1] : z[0];
    float send2 = b2 ? z[0] : z[1];
    float w = keep2 + __shfl_xor_sync(0xffffffffffffffffULL, send2, 4, 64);

    w += __shfl_xor_sync(0xffffffffffffffffULL, w, 32, 64);
    w += __shfl_xor_sync(0xffffffffffffffffULL, w, 16, 64);
    w += __shfl_xor_sync(0xffffffffffffffffULL, w, 8, 64);
    return w;
}

__global__ __launch_bounds__(64) void op1_gdn_bv8_rs_kernel(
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
    const int col_base = blockIdx.x * 8;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;
    if (h >= H || seq >= n_seq || col_base >= S_v) return;

    const int lane = threadIdx.x; // 0..63
    const int c_lane = lane & 7;
    const int group_base = lane & ~7;
    const int b0 = lane & 1;

    const float* s_in = init_state + ((size_t)(seq * H + h) * S_v * S_v);
    float* s_out = final_state + ((size_t)(seq * H + h) * S_v * S_v);

    float2 st[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        int col = col_base + c;
        st[c] = reinterpret_cast<const float2*>(s_in + (size_t)col * S_v)[lane];
    }

    for (int t = 0; t < n_tok; ++t) {
        const size_t hb_idx = (size_t)(seq * n_tok + t) * H + h;
        const size_t base = hb_idx * S_v;

        float2 qv = reinterpret_cast<const float2*>(q + base)[lane];
        float2 kv_in = reinterpret_cast<const float2*>(k + base)[lane];
        float my_v = v[base + col_base + c_lane];
        float g_val = g[hb_idx];
        float b_val = beta[hb_idx];

        float qs = qv.x * qv.x + qv.y * qv.y;
        float ks = kv_in.x * kv_in.x + kv_in.y * kv_in.y;

        // Reduce-scatter qs (even) and ks (odd) in 7 shuffles
        float keep_qk = b0 ? ks : qs;
        float send_qk = b0 ? qs : ks;
        float qk_sum = keep_qk + __shfl_xor_sync(0xffffffffffffffffULL, send_qk, 1, 64);
        qk_sum += __shfl_xor_sync(0xffffffffffffffffULL, qk_sum, 32, 64);
        qk_sum += __shfl_xor_sync(0xffffffffffffffffULL, qk_sum, 16, 64);
        qk_sum += __shfl_xor_sync(0xffffffffffffffffULL, qk_sum, 8, 64);
        qk_sum += __shfl_xor_sync(0xffffffffffffffffULL, qk_sum, 4, 64);
        qk_sum += __shfl_xor_sync(0xffffffffffffffffULL, qk_sum, 2, 64);
        float other_sum = __shfl_xor_sync(0xffffffffffffffffULL, qk_sum, 1, 64);
        float qs_tot = b0 ? other_sum : qk_sum;
        float ks_tot = b0 ? qk_sum : other_sum;

        float q_inv = rsqrtf(qs_tot + eps) * qk_scale;
        float k_inv = rsqrtf(ks_tot + eps);
        float decay = expf(g_val);

        float q0 = qv.x * q_inv;
        float q1 = qv.y * q_inv;
        float k0 = kv_in.x * k_inv;
        float k1 = kv_in.y * k_inv;

        float s0[8], s1[8], pkv[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            s0[c] = st[c].x * decay;
            s1[c] = st[c].y * decay;
            pkv[c] = s0[c] * k0 + s1[c] * k1;
        }

        float my_kv = gdn_reduce_scatter8(pkv, lane);
        float my_delta = (my_v - my_kv) * b_val;

        float d[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            d[c] = __shfl_sync(0xffffffffffffffffULL, my_delta, group_base + c, 64);
        }

        float po[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float ns0 = fmaf(k0, d[c], s0[c]);
            float ns1 = fmaf(k1, d[c], s1[c]);
            st[c].x = ns0;
            st[c].y = ns1;
            po[c] = ns0 * q0 + ns1 * q1;
        }

        float my_o = gdn_reduce_scatter8(po, lane);
        if (lane < 8) {
            out[base + col_base + lane] = my_o;
        }
    }

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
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
    dim3 grid(S_v / 8, H, n_seq);
    dim3 block(64);
    op1_gdn_bv8_rs_kernel<<<grid, block, 0, stream>>>(
        q, k, v, g, beta, init_state, out, final_state,
        H, S_v, n_tok, n_seq, eps, qk_scale
    );
}
