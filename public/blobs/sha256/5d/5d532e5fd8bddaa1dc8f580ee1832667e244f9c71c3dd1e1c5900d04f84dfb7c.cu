// op1_gated_delta_net: Fused multi-warp wave64 kernel with 128-bit float4 vectorization,
// 8-lane row shuffles (3 steps), and 8-token shared-memory staging.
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

__global__ __launch_bounds__(256) void op1_gdn_fused128_kernel(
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
    const int h = blockIdx.x;
    const int seq = blockIdx.y;
    const int col_base = blockIdx.z * 32;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int row_in_warp = lane >> 3;
    const int s = lane & 7;
    const int col_in_cta = warp_id * 8 + row_in_warp;
    const int col = col_base + col_in_cta;

    const int hw = tid >> 5;
    const int sl = tid & 31;

    __shared__ float4 smem_q[8][32];
    __shared__ float4 smem_k[8][32];
    __shared__ float smem_v[8][32];
    __shared__ float smem_out[8][32];
    __shared__ float smem_decay[8];
    __shared__ float smem_beta[8];

    const size_t state_offset = (size_t)(seq * H + h) * (128 * 128);
    const float4* s_in4 = reinterpret_cast<const float4*>(init_state + state_offset + col * 128);
    float4* s_out4 = reinterpret_cast<float4*>(final_state + state_offset + col * 128);

    float4 st[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        st[m] = s_in4[m * 8 + s];
    }

    for (int t0 = 0; t0 < n_tok; t0 += 8) {
        const int t_end = (n_tok - t0 < 8) ? (n_tok - t0) : 8;

        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 kv_in = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        size_t base_t = 0;
        if (hw < t_end) {
            base_t = ((size_t)(seq * n_tok + (t0 + hw)) * H + h) * 128;
            qv = reinterpret_cast<const float4*>(q + base_t)[sl];
            kv_in = reinterpret_cast<const float4*>(k + base_t)[sl];
        }

        float q_sq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        float k_sq = kv_in.x * kv_in.x + kv_in.y * kv_in.y + kv_in.z * kv_in.z + kv_in.w * kv_in.w;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sq += __shfl_xor_sync(0xffffffffffffffffULL, q_sq, offset, 64);
            k_sq += __shfl_xor_sync(0xffffffffffffffffULL, k_sq, offset, 64);
        }

        if (hw < t_end) {
            float q_inv = rsqrtf(q_sq + eps) * qk_scale;
            float k_inv = rsqrtf(k_sq + eps);
            qv.x *= q_inv; qv.y *= q_inv; qv.z *= q_inv; qv.w *= q_inv;
            kv_in.x *= k_inv; kv_in.y *= k_inv; kv_in.z *= k_inv; kv_in.w *= k_inv;
            smem_q[hw][sl] = qv;
            smem_k[hw][sl] = kv_in;
            smem_v[hw][sl] = v[base_t + col_base + sl];
            if (sl == 0) {
                size_t scalar_idx = (size_t)(seq * n_tok + (t0 + hw)) * H + h;
                smem_decay[hw] = expf(g[scalar_idx]);
                smem_beta[hw] = beta[scalar_idx];
            }
        }
        __syncthreads();

        for (int t_local = 0; t_local < t_end; ++t_local) {
            const float decay = smem_decay[t_local];
            const float b_val = smem_beta[t_local];
            const float v_val = smem_v[t_local][col_in_cta];

            float4 qh[4], kh[4], st_dec[4];
            float sk_raw = 0.0f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int idx = m * 8 + s;
                kh[m] = smem_k[t_local][idx];
                qh[m] = smem_q[t_local][idx];
                st_dec[m].x = st[m].x * decay;
                st_dec[m].y = st[m].y * decay;
                st_dec[m].z = st[m].z * decay;
                st_dec[m].w = st[m].w * decay;
                sk_raw += st[m].x * kh[m].x + st[m].y * kh[m].y + st[m].z * kh[m].z + st[m].w * kh[m].w;
            }
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                sk_raw += __shfl_xor_sync(0xffffffffffffffffULL, sk_raw, offset, 64);
            }

            const float delta = (v_val - decay * sk_raw) * b_val;
            float o_sum = 0.0f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                st[m].x = fmaf(kh[m].x, delta, st_dec[m].x);
                st[m].y = fmaf(kh[m].y, delta, st_dec[m].y);
                st[m].z = fmaf(kh[m].z, delta, st_dec[m].z);
                st[m].w = fmaf(kh[m].w, delta, st_dec[m].w);
                o_sum += st[m].x * qh[m].x + st[m].y * qh[m].y + st[m].z * qh[m].z + st[m].w * qh[m].w;
            }
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                o_sum += __shfl_xor_sync(0xffffffffffffffffULL, o_sum, offset, 64);
            }
            if (s == 0) {
                smem_out[t_local][col_in_cta] = o_sum;
            }
        }
        __syncthreads();

        if (hw < t_end) {
            out[base_t + col_base + sl] = smem_out[hw][sl];
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        s_out4[m * 8 + s] = st[m];
    }
}

void launch_op1_gdn(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* init_state,
    float* out, float* final_state,
    int H, int S_v, int n_tok, int n_seq, float eps, float qk_scale,
    cudaStream_t stream
) {
    if (S_v == 128 && H > 0 && n_seq > 0) {
        dim3 grid(H, n_seq, 4);
        dim3 block(256);
        op1_gdn_fused128_kernel<<<grid, block, 0, stream>>>(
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
