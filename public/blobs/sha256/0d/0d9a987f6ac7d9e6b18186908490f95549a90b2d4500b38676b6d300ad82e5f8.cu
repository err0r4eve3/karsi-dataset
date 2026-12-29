// op1_gated_delta_net:
// - n_tok == 1: 1-warp (64 threads), 8 cols/CTA, zero smem, zero barriers, 128-bit float4 I/O
// - n_tok > 1: 4-warp (256 threads), 32 cols/CTA, 16-token smem staging,
//   FP64 norm/exp/delta scalars + 8-lane 3-step shuffles + 128-bit float4 I/O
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

static __device__ __forceinline__ double gdn_warp_sum32_d(double x) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        int lo = __double2loint(x);
        int hi = __double2hiint(x);
        lo = __shfl_xor_sync(0xffffffffffffffffULL, lo, offset, 64);
        hi = __shfl_xor_sync(0xffffffffffffffffULL, hi, offset, 64);
        x += __hiloint2double(hi, lo);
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

__global__ __launch_bounds__(64) void op1_gdn_decode1_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ init_state,
    float* __restrict__ out,
    float* __restrict__ final_state,
    int H, int n_seq, float eps, float qk_scale
) {
    const int h = blockIdx.x;
    const int seq = blockIdx.y;
    const int col_base = blockIdx.z * 8;

    const int lane = threadIdx.x;
    const int hw = lane >> 5;
    const int sl = lane & 31;
    const int row_in_warp = lane >> 3;
    const int s = lane & 7;
    const int col = col_base + row_in_warp;

    const size_t state_offset = (size_t)(seq * H + h) * (128 * 128);
    const float4* s_in4 = reinterpret_cast<const float4*>(init_state + state_offset + col * 128);
    float4* s_out4 = reinterpret_cast<float4*>(final_state + state_offset + col * 128);

    float4 st[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        st[m] = s_in4[m * 8 + s];
    }

    const size_t base = ((size_t)seq * H + h) * 128;
    const size_t scalar_idx = (size_t)seq * H + h;
    const float decay = (float)exp((double)g[scalar_idx]);
    const float b_val = beta[scalar_idx];

    float v_lane = (lane < 8) ? v[base + col_base + lane] : 0.0f;
    const float v_val = __shfl_sync(0xffffffffffffffffULL, v_lane, row_in_warp, 64);

    const float4* vec_ptr = (hw == 0)
        ? reinterpret_cast<const float4*>(q + base)
        : reinterpret_cast<const float4*>(k + base);
    float4 v4 = vec_ptr[sl];
    double sq = ((double)v4.x * (double)v4.x + (double)v4.y * (double)v4.y)
              + ((double)v4.z * (double)v4.z + (double)v4.w * (double)v4.w);
    sq = gdn_warp_sum32_d(sq);
    const float inv = (hw == 0)
        ? (float)((1.0 / sqrt(sq + (double)eps)) * (double)qk_scale)
        : (float)(1.0 / sqrt(sq + (double)eps));
    v4.x *= inv; v4.y *= inv; v4.z *= inv; v4.w *= inv;

    float4 qh[4], kh[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int src_q = m * 8 + s;
        int src_k = 32 + src_q;
        qh[m].x = __shfl_sync(0xffffffffffffffffULL, v4.x, src_q, 64);
        qh[m].y = __shfl_sync(0xffffffffffffffffULL, v4.y, src_q, 64);
        qh[m].z = __shfl_sync(0xffffffffffffffffULL, v4.z, src_q, 64);
        qh[m].w = __shfl_sync(0xffffffffffffffffULL, v4.w, src_q, 64);
        kh[m].x = __shfl_sync(0xffffffffffffffffULL, v4.x, src_k, 64);
        kh[m].y = __shfl_sync(0xffffffffffffffffULL, v4.y, src_k, 64);
        kh[m].z = __shfl_sync(0xffffffffffffffffULL, v4.z, src_k, 64);
        kh[m].w = __shfl_sync(0xffffffffffffffffULL, v4.w, src_k, 64);
    }

    float4 st_dec[4];
    float kp[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        st_dec[m].x = st[m].x * decay;
        st_dec[m].y = st[m].y * decay;
        st_dec[m].z = st[m].z * decay;
        st_dec[m].w = st[m].w * decay;
        kp[m] = (st_dec[m].x * kh[m].x + st_dec[m].y * kh[m].y)
              + (st_dec[m].z * kh[m].z + st_dec[m].w * kh[m].w);
    }
    float sk = (kp[0] + kp[1]) + (kp[2] + kp[3]);
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        sk += __shfl_xor_sync(0xffffffffffffffffULL, sk, offset, 64);
    }

    const float delta = (v_val - sk) * b_val;
    float op[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        st[m].x = fmaf(kh[m].x, delta, st_dec[m].x);
        st[m].y = fmaf(kh[m].y, delta, st_dec[m].y);
        st[m].z = fmaf(kh[m].z, delta, st_dec[m].z);
        st[m].w = fmaf(kh[m].w, delta, st_dec[m].w);
        op[m] = (st[m].x * qh[m].x + st[m].y * qh[m].y)
              + (st[m].z * qh[m].z + st[m].w * qh[m].w);
        s_out4[m * 8 + s] = st[m];
    }
    float o_sum = (op[0] + op[1]) + (op[2] + op[3]);
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        o_sum += __shfl_xor_sync(0xffffffffffffffffULL, o_sum, offset, 64);
    }
    float o_col = __shfl_sync(0xffffffffffffffffULL, o_sum, (lane & 7) << 3, 64);
    if (lane < 8) {
        out[base + col_base + lane] = o_col;
    }
}

__global__ __launch_bounds__(256) void op1_gdn_fused128_v5_kernel(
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

    __shared__ float4 smem_q[16][32];
    __shared__ float4 smem_k[16][32];
    __shared__ float smem_v[16][32];
    __shared__ float smem_out[16][32];
    __shared__ float smem_decay[16];
    __shared__ float smem_beta[16];

    const size_t state_offset = (size_t)(seq * H + h) * (128 * 128);
    const float4* s_in4 = reinterpret_cast<const float4*>(init_state + state_offset + col * 128);
    float4* s_out4 = reinterpret_cast<float4*>(final_state + state_offset + col * 128);

    float4 st[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        st[m] = s_in4[m * 8 + s];
    }

    for (int t0 = 0; t0 < n_tok; t0 += 16) {
        const int t_end = (n_tok - t0 < 16) ? (n_tok - t0) : 16;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int t_local = hw + pass * 8;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 kv_in = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t_local < t_end) {
                const size_t base_t = ((size_t)(seq * n_tok + (t0 + t_local)) * H + h) * 128;
                qv = reinterpret_cast<const float4*>(q + base_t)[sl];
                kv_in = reinterpret_cast<const float4*>(k + base_t)[sl];
                smem_v[t_local][sl] = v[base_t + col_base + sl];
            }
            double q_sq = ((double)qv.x * (double)qv.x + (double)qv.y * (double)qv.y)
                        + ((double)qv.z * (double)qv.z + (double)qv.w * (double)qv.w);
            double k_sq = ((double)kv_in.x * (double)kv_in.x + (double)kv_in.y * (double)kv_in.y)
                        + ((double)kv_in.z * (double)kv_in.z + (double)kv_in.w * (double)kv_in.w);
            q_sq = gdn_warp_sum32_d(q_sq);
            k_sq = gdn_warp_sum32_d(k_sq);
            if (t_local < t_end) {
                double q_inv = (1.0 / sqrt(q_sq + (double)eps)) * (double)qk_scale;
                double k_inv = 1.0 / sqrt(k_sq + (double)eps);
                smem_q[t_local][sl] = make_float4(
                    (float)((double)qv.x * q_inv),
                    (float)((double)qv.y * q_inv),
                    (float)((double)qv.z * q_inv),
                    (float)((double)qv.w * q_inv)
                );
                smem_k[t_local][sl] = make_float4(
                    (float)((double)kv_in.x * k_inv),
                    (float)((double)kv_in.y * k_inv),
                    (float)((double)kv_in.z * k_inv),
                    (float)((double)kv_in.w * k_inv)
                );
                if (sl == 0) {
                    const size_t scalar_idx = (size_t)(seq * n_tok + (t0 + t_local)) * H + h;
                    smem_decay[t_local] = (float)exp((double)g[scalar_idx]);
                    smem_beta[t_local] = beta[scalar_idx];
                }
            }
        }
        __syncthreads();

        for (int t_local = 0; t_local < t_end; ++t_local) {
            const float decay = smem_decay[t_local];
            const float b_val = smem_beta[t_local];
            const float v_val = smem_v[t_local][col_in_cta];

            float4 qh[4], kh[4], st_dec[4];
            float kp[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int idx = m * 8 + s;
                kh[m] = smem_k[t_local][idx];
                qh[m] = smem_q[t_local][idx];
                st_dec[m].x = st[m].x * decay;
                st_dec[m].y = st[m].y * decay;
                st_dec[m].z = st[m].z * decay;
                st_dec[m].w = st[m].w * decay;
                kp[m] = (st_dec[m].x * kh[m].x + st_dec[m].y * kh[m].y)
                      + (st_dec[m].z * kh[m].z + st_dec[m].w * kh[m].w);
            }
            float sk = (kp[0] + kp[1]) + (kp[2] + kp[3]);
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                sk += __shfl_xor_sync(0xffffffffffffffffULL, sk, offset, 64);
            }

            const float delta = (float)(((double)v_val - (double)sk) * (double)b_val);
            float op[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                st[m].x = fmaf(kh[m].x, delta, st_dec[m].x);
                st[m].y = fmaf(kh[m].y, delta, st_dec[m].y);
                st[m].z = fmaf(kh[m].z, delta, st_dec[m].z);
                st[m].w = fmaf(kh[m].w, delta, st_dec[m].w);
                op[m] = (st[m].x * qh[m].x + st[m].y * qh[m].y)
                      + (st[m].z * qh[m].z + st[m].w * qh[m].w);
            }
            float o_sum = (op[0] + op[1]) + (op[2] + op[3]);
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                o_sum += __shfl_xor_sync(0xffffffffffffffffULL, o_sum, offset, 64);
            }
            if (s == 0) {
                smem_out[t_local][col_in_cta] = o_sum;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int t_local = hw + pass * 8;
            if (t_local < t_end) {
                const size_t base_t = ((size_t)(seq * n_tok + (t0 + t_local)) * H + h) * 128;
                out[base_t + col_base + sl] = smem_out[t_local][sl];
            }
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
        if (n_tok == 1) {
            dim3 grid(H, n_seq, 16);
            dim3 block(64);
            op1_gdn_decode1_kernel<<<grid, block, 0, stream>>>(
                q, k, v, g, beta, init_state, out, final_state,
                H, n_seq, eps, qk_scale
            );
            return;
        }
        dim3 grid(H, n_seq, 4);
        dim3 block(256);
        op1_gdn_fused128_v5_kernel<<<grid, block, 0, stream>>>(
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
