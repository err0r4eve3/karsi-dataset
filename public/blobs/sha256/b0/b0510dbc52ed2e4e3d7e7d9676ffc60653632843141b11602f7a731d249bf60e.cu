// op1_gated_delta_net: Candidate 5 - 16-lane subwarp + float4 loads/stores + FP64 reductions and transcendentals for oracle accuracy
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float gdn_warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

static __device__ __forceinline__ double gdn_subwarp_sum16_f64(double x) {
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 8, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 4, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 2, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 1, 64);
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

__global__ void op1_gdn_subwarp16_f64acc_sv128_kernel(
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
    const int col_base = blockIdx.x * 4;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;

    const int lane = threadIdx.x;   // 0..63
    const int sub_id = lane >> 4;   // 0..3 -> column within block
    const int k_id = lane & 15;     // 0..15 -> K slice (8 elements per thread)
    const int col = col_base + sub_id;

    const size_t state_offset = ((size_t)(seq * H + h) * 128 + col) * 128;
    const float4* s_in4 = reinterpret_cast<const float4*>(init_state + state_offset);
    float4* s_out4 = reinterpret_cast<float4*>(final_state + state_offset);

    float4 st0 = s_in4[k_id];
    float4 st1 = s_in4[16 + k_id];

    for (int t = 0; t < n_tok; ++t) {
        const size_t scalar_idx = (size_t)(seq * n_tok + t) * H + h;
        const size_t base = scalar_idx * 128;

        const float4* q4_ptr = reinterpret_cast<const float4*>(q + base);
        const float4* k4_ptr = reinterpret_cast<const float4*>(k + base);

        float4 q0 = q4_ptr[k_id];
        float4 q1 = q4_ptr[16 + k_id];
        float4 k0 = k4_ptr[k_id];
        float4 k1 = k4_ptr[16 + k_id];

        float g_val = g[scalar_idx];
        float b_val = beta[scalar_idx];
        float v_val = v[base + col];
        double decay_d = exp((double)g_val);
        float decay = (float)decay_d;

        double l_qq = (double)q0.x * (double)q0.x + (double)q1.x * (double)q1.x
                    + (double)q0.y * (double)q0.y + (double)q1.y * (double)q1.y
                    + (double)q0.z * (double)q0.z + (double)q1.z * (double)q1.z
                    + (double)q0.w * (double)q0.w + (double)q1.w * (double)q1.w;

        double l_kk = (double)k0.x * (double)k0.x + (double)k1.x * (double)k1.x
                    + (double)k0.y * (double)k0.y + (double)k1.y * (double)k1.y
                    + (double)k0.z * (double)k0.z + (double)k1.z * (double)k1.z
                    + (double)k0.w * (double)k0.w + (double)k1.w * (double)k1.w;

        double qq = gdn_subwarp_sum16_f64(l_qq);
        double kk = gdn_subwarp_sum16_f64(l_kk);

        float q_inv = (float)((1.0 / sqrt(qq + (double)eps)) * (double)qk_scale);
        float k_inv = (float)(1.0 / sqrt(kk + (double)eps));

        q0.x *= q_inv; q0.y *= q_inv; q0.z *= q_inv; q0.w *= q_inv;
        q1.x *= q_inv; q1.y *= q_inv; q1.z *= q_inv; q1.w *= q_inv;

        k0.x *= k_inv; k0.y *= k_inv; k0.z *= k_inv; k0.w *= k_inv;
        k1.x *= k_inv; k1.y *= k_inv; k1.z *= k_inv; k1.w *= k_inv;

        st0.x *= decay; st0.y *= decay; st0.z *= decay; st0.w *= decay;
        st1.x *= decay; st1.y *= decay; st1.z *= decay; st1.w *= decay;

        double l_kv = (double)st0.x * (double)k0.x + (double)st1.x * (double)k1.x
                    + (double)st0.y * (double)k0.y + (double)st1.y * (double)k1.y
                    + (double)st0.z * (double)k0.z + (double)st1.z * (double)k1.z
                    + (double)st0.w * (double)k0.w + (double)st1.w * (double)k1.w;

        double kv = gdn_subwarp_sum16_f64(l_kv);
        float delta = (float)(((double)v_val - kv) * (double)b_val);

        st0.x = fmaf(k0.x, delta, st0.x); st0.y = fmaf(k0.y, delta, st0.y);
        st0.z = fmaf(k0.z, delta, st0.z); st0.w = fmaf(k0.w, delta, st0.w);
        st1.x = fmaf(k1.x, delta, st1.x); st1.y = fmaf(k1.y, delta, st1.y);
        st1.z = fmaf(k1.z, delta, st1.z); st1.w = fmaf(k1.w, delta, st1.w);

        double l_o = (double)st0.x * (double)q0.x + (double)st1.x * (double)q1.x
                   + (double)st0.y * (double)q0.y + (double)st1.y * (double)q1.y
                   + (double)st0.z * (double)q0.z + (double)st1.z * (double)q1.z
                   + (double)st0.w * (double)q0.w + (double)st1.w * (double)q1.w;

        double o_val = gdn_subwarp_sum16_f64(l_o);
        if (k_id == 0) {
            out[base + col] = (float)o_val;
        }
    }

    s_out4[k_id] = st0;
    s_out4[16 + k_id] = st1;
}

void launch_op1_gdn(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* init_state,
    float* out, float* final_state,
    int H, int S_v, int n_tok, int n_seq, float eps, float qk_scale,
    cudaStream_t stream
) {
    if (S_v == 128 &&
        ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)init_state | (uintptr_t)final_state) & 15) == 0)) {
        dim3 grid(32, H, n_seq);
        dim3 block(64);
        op1_gdn_subwarp16_f64acc_sv128_kernel<<<grid, block, 0, stream>>>(
            q, k, v, g, beta, init_state, out, final_state,
            H, n_tok, n_seq, eps, qk_scale
        );
        return;
    }

    dim3 grid(H, n_seq, (S_v + 3) / 4);
    dim3 block(64);
    op1_gdn_control_kernel<<<grid, block, 0, stream>>>(
        q, k, v, g, beta, init_state, out, final_state,
        H, S_v, n_tok, n_seq, eps, qk_scale
    );
}
