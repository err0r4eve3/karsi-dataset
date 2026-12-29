// op1_gated_delta_net: Candidate 1 - 8-lane subwarp parallel columns + float4 vectorized loads + 1-round parallel dot reductions
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float gdn_warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

static __device__ __forceinline__ float gdn_subwarp_sum8(float x) {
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

__global__ void op1_gdn_subwarp8_sv128_kernel(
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

    const int lane = threadIdx.x; // 0..63
    const int sub_id = lane >> 3; // 0..7 -> column within block
    const int k_id = lane & 7;    // 0..7 -> K slice (16 elements per thread)
    const int col = col_base + sub_id;

    const size_t state_offset = ((size_t)(seq * H + h) * 128 + col) * 128;
    const float4* s_in4 = reinterpret_cast<const float4*>(init_state + state_offset);
    float4* s_out4 = reinterpret_cast<float4*>(final_state + state_offset);

    float4 st0 = s_in4[0 * 8 + k_id];
    float4 st1 = s_in4[1 * 8 + k_id];
    float4 st2 = s_in4[2 * 8 + k_id];
    float4 st3 = s_in4[3 * 8 + k_id];

    for (int t = 0; t < n_tok; ++t) {
        const size_t scalar_idx = (size_t)(seq * n_tok + t) * H + h;
        const size_t base = scalar_idx * 128;

        const float4* q4_ptr = reinterpret_cast<const float4*>(q + base);
        const float4* k4_ptr = reinterpret_cast<const float4*>(k + base);

        float4 q0 = q4_ptr[0 * 8 + k_id];
        float4 q1 = q4_ptr[1 * 8 + k_id];
        float4 q2 = q4_ptr[2 * 8 + k_id];
        float4 q3 = q4_ptr[3 * 8 + k_id];

        float4 k0 = k4_ptr[0 * 8 + k_id];
        float4 k1 = k4_ptr[1 * 8 + k_id];
        float4 k2 = k4_ptr[2 * 8 + k_id];
        float4 k3 = k4_ptr[3 * 8 + k_id];

        float g_val = g[scalar_idx];
        float b_val = beta[scalar_idx];
        float v_val = v[base + col];
        float decay = expf(g_val);

        float4 sd0 = make_float4(st0.x * decay, st0.y * decay, st0.z * decay, st0.w * decay);
        float4 sd1 = make_float4(st1.x * decay, st1.y * decay, st1.z * decay, st1.w * decay);
        float4 sd2 = make_float4(st2.x * decay, st2.y * decay, st2.z * decay, st2.w * decay);
        float4 sd3 = make_float4(st3.x * decay, st3.y * decay, st3.z * decay, st3.w * decay);

        float l_qq = q0.x * q0.x + q0.y * q0.y + q0.z * q0.z + q0.w * q0.w
                   + q1.x * q1.x + q1.y * q1.y + q1.z * q1.z + q1.w * q1.w
                   + q2.x * q2.x + q2.y * q2.y + q2.z * q2.z + q2.w * q2.w
                   + q3.x * q3.x + q3.y * q3.y + q3.z * q3.z + q3.w * q3.w;

        float l_kk = k0.x * k0.x + k0.y * k0.y + k0.z * k0.z + k0.w * k0.w
                   + k1.x * k1.x + k1.y * k1.y + k1.z * k1.z + k1.w * k1.w
                   + k2.x * k2.x + k2.y * k2.y + k2.z * k2.z + k2.w * k2.w
                   + k3.x * k3.x + k3.y * k3.y + k3.z * k3.z + k3.w * k3.w;

        float l_kq = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w
                   + k1.x * q1.x + k1.y * q1.y + k1.z * q1.z + k1.w * q1.w
                   + k2.x * q2.x + k2.y * q2.y + k2.z * q2.z + k2.w * q2.w
                   + k3.x * q3.x + k3.y * q3.y + k3.z * q3.z + k3.w * q3.w;

        float l_sk = sd0.x * k0.x + sd0.y * k0.y + sd0.z * k0.z + sd0.w * k0.w
                   + sd1.x * k1.x + sd1.y * k1.y + sd1.z * k1.z + sd1.w * k1.w
                   + sd2.x * k2.x + sd2.y * k2.y + sd2.z * k2.z + sd2.w * k2.w
                   + sd3.x * k3.x + sd3.y * k3.y + sd3.z * k3.z + sd3.w * k3.w;

        float l_sq = sd0.x * q0.x + sd0.y * q0.y + sd0.z * q0.z + sd0.w * q0.w
                   + sd1.x * q1.x + sd1.y * q1.y + sd1.z * q1.z + sd1.w * q1.w
                   + sd2.x * q2.x + sd2.y * q2.y + sd2.z * q2.z + sd2.w * q2.w
                   + sd3.x * q3.x + sd3.y * q3.y + sd3.z * q3.z + sd3.w * q3.w;

        float qq = gdn_subwarp_sum8(l_qq);
        float kk = gdn_subwarp_sum8(l_kk);
        float kq = gdn_subwarp_sum8(l_kq);
        float sk = gdn_subwarp_sum8(l_sk);
        float sq = gdn_subwarp_sum8(l_sq);

        float q_inv = rsqrtf(qq + eps) * qk_scale;
        float k_inv = rsqrtf(kk + eps);
        float kv = sk * k_inv;
        float delta = (v_val - kv) * b_val;
        float k_scale = k_inv * delta;

        st0.x = fmaf(k0.x, k_scale, sd0.x);
        st0.y = fmaf(k0.y, k_scale, sd0.y);
        st0.z = fmaf(k0.z, k_scale, sd0.z);
        st0.w = fmaf(k0.w, k_scale, sd0.w);

        st1.x = fmaf(k1.x, k_scale, sd1.x);
        st1.y = fmaf(k1.y, k_scale, sd1.y);
        st1.z = fmaf(k1.z, k_scale, sd1.z);
        st1.w = fmaf(k1.w, k_scale, sd1.w);

        st2.x = fmaf(k2.x, k_scale, sd2.x);
        st2.y = fmaf(k2.y, k_scale, sd2.y);
        st2.z = fmaf(k2.z, k_scale, sd2.z);
        st2.w = fmaf(k2.w, k_scale, sd2.w);

        st3.x = fmaf(k3.x, k_scale, sd3.x);
        st3.y = fmaf(k3.y, k_scale, sd3.y);
        st3.z = fmaf(k3.z, k_scale, sd3.z);
        st3.w = fmaf(k3.w, k_scale, sd3.w);

        float o_val = q_inv * fmaf(k_scale, kq, sq);
        if (k_id == 0) {
            out[base + col] = o_val;
        }
    }

    s_out4[0 * 8 + k_id] = st0;
    s_out4[1 * 8 + k_id] = st1;
    s_out4[2 * 8 + k_id] = st2;
    s_out4[3 * 8 + k_id] = st3;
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
        dim3 grid(16, H, n_seq);
        dim3 block(64);
        op1_gdn_subwarp8_sv128_kernel<<<grid, block, 0, stream>>>(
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
