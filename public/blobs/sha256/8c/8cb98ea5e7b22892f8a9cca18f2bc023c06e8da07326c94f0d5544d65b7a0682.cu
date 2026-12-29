// op1_gated_delta_net: Candidate 4 - 4-warp CTA sharing normalized q/k/v/g/beta via LDS + float4 state I/O + bit-exact root math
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

__global__ void __launch_bounds__(256) op1_gdn_lds4w_sv128_kernel(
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
    const int col_base = blockIdx.x * 16;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;

    const int tid = threadIdx.x;    // 0..255
    const int warp_id = tid >> 6;   // 0..3
    const int lane = tid & 63;      // 0..63
    const int g32 = tid >> 5;       // 0..7
    const int l32 = tid & 31;       // 0..31

    __shared__ float s_stage[16][132];

    const size_t head_state_base = (size_t)(seq * H + h) * 128 * 128;
    const float* s_in = init_state + head_state_base;
    float* s_out = final_state + head_state_base;

    // Load 16 rows of init_state via 128-bit float4 into LDS
    {
        const float4* src0 = reinterpret_cast<const float4*>(s_in + (col_base + g32) * 128);
        const float4* src1 = reinterpret_cast<const float4*>(s_in + (col_base + 8 + g32) * 128);
        reinterpret_cast<float4*>(s_stage[g32])[l32] = src0[l32];
        reinterpret_cast<float4*>(s_stage[8 + g32])[l32] = src1[l32];
    }
    __syncthreads();

    float st0[4], st1[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int r = warp_id * 4 + c;
        st0[c] = s_stage[r][lane];
        st1[c] = s_stage[r][lane + 64];
    }
    __syncthreads();

    float* q_smem = s_stage[0];
    float* k_smem = s_stage[1];
    float* v_smem = s_stage[2];
    float* meta_smem = s_stage[3]; // [0]=decay, [1]=beta

    for (int t = 0; t < n_tok; ++t) {
        const size_t scalar_idx = (size_t)(seq * n_tok + t) * H + h;
        const size_t base = scalar_idx * 128;

        if (warp_id == 0) {
            float q0 = q[base + lane];
            float q1 = q[base + lane + 64];
            float qs = gdn_warp_sum64(q0 * q0 + q1 * q1);
            float q_inv = rsqrtf(qs + eps) * qk_scale;
            q_smem[lane] = q0 * q_inv;
            q_smem[lane + 64] = q1 * q_inv;
        } else if (warp_id == 1) {
            float k0 = k[base + lane];
            float k1 = k[base + lane + 64];
            float ks = gdn_warp_sum64(k0 * k0 + k1 * k1);
            float k_inv = rsqrtf(ks + eps);
            k_smem[lane] = k0 * k_inv;
            k_smem[lane + 64] = k1 * k_inv;
        } else if (warp_id == 2) {
            if (lane < 16) {
                v_smem[lane] = v[base + col_base + lane];
            } else if (lane == 16) {
                meta_smem[0] = expf(g[scalar_idx]);
            } else if (lane == 17) {
                meta_smem[1] = beta[scalar_idx];
            }
        }
        __syncthreads();

        float q0 = q_smem[lane];
        float q1 = q_smem[lane + 64];
        float k0 = k_smem[lane];
        float k1 = k_smem[lane + 64];
        float decay = meta_smem[0];
        float b_val = meta_smem[1];

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col_local = warp_id * 4 + c;
            float s0 = st0[c] * decay;
            float s1 = st1[c] * decay;
            float kv = gdn_warp_sum64(s0 * k0 + s1 * k1);
            float delta = (v_smem[col_local] - kv) * b_val;
            s0 = fmaf(k0, delta, s0);
            s1 = fmaf(k1, delta, s1);
            st0[c] = s0;
            st1[c] = s1;
            float o_val = gdn_warp_sum64(s0 * q0 + s1 * q1);
            if (lane == 0) {
                out[base + col_base + col_local] = o_val;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int r = warp_id * 4 + c;
        s_stage[r][lane] = st0[c];
        s_stage[r][lane + 64] = st1[c];
    }
    __syncthreads();

    {
        float4* dst0 = reinterpret_cast<float4*>(s_out + (col_base + g32) * 128);
        float4* dst1 = reinterpret_cast<float4*>(s_out + (col_base + 8 + g32) * 128);
        dst0[l32] = reinterpret_cast<const float4*>(s_stage[g32])[l32];
        dst1[l32] = reinterpret_cast<const float4*>(s_stage[8 + g32])[l32];
    }
}

void launch_op1_gdn(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* init_state,
    float* out, float* final_state,
    int H, int S_v, int n_tok, int n_seq, float eps, float qk_scale,
    cudaStream_t stream
) {
    if (S_v == 128 &&
        ((((uintptr_t)init_state | (uintptr_t)final_state) & 15) == 0)) {
        dim3 grid(8, H, n_seq);
        dim3 block(256);
        op1_gdn_lds4w_sv128_kernel<<<grid, block, 0, stream>>>(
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
