// op1_gated_delta_net: NemoChonk (Mistral-5) Gated DeltaNet SSM
// Multi-warp CTA (4 warps x 4 cols = 16 cols/CTA) with double-buffered LDS sharing
// of normalized q/k/v/g/beta, float2 coalesced loads/stores, and 4-way packed Wave64 reductions.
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

static __device__ __forceinline__ float gdn_warp_sum64_4(float p0, float p1, float p2, float p3) {
    const unsigned int lane = threadIdx.x & 63;
    const unsigned long long mask = 0xffffffffffffffffULL;
    float s01 = ((lane & 1) ? p1 : p0) + __shfl_xor_sync(mask, (lane & 1) ? p0 : p1, 1, 64);
    float s23 = ((lane & 1) ? p3 : p2) + __shfl_xor_sync(mask, (lane & 1) ? p2 : p3, 1, 64);
    float acc = ((lane & 2) ? s23 : s01) + __shfl_xor_sync(mask, (lane & 2) ? s01 : s23, 2, 64);
    acc += __shfl_xor_sync(mask, acc, 4, 64);
    acc += __shfl_xor_sync(mask, acc, 8, 64);
    acc += __shfl_xor_sync(mask, acc, 16, 64);
    acc += __shfl_xor_sync(mask, acc, 32, 64);
    return acc;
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

__global__ __launch_bounds__(256)
void op1_gdn_multiwarp_lds_128_kernel(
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
    // Grid: (S_v / 16 = 8, H, n_seq) so CTAs sharing (h, seq) launch consecutively on fast axis
    const int cta_col_base = blockIdx.x * 16;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;
    if (h >= H || seq >= n_seq) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;   // 0..3
    const int lane = tid & 63;      // 0..63
    const int warp_col_base = cta_col_base + warp_id * 4;

    __shared__ float smem_q[2][128];
    __shared__ float smem_k[2][128];
    __shared__ float smem_v[2][16];
    __shared__ float smem_decay[2];
    __shared__ float smem_beta[2];

    const float* s_in = init_state + ((size_t)(seq * H + h) * 128 * 128);
    float* s_out = final_state + ((size_t)(seq * H + h) * 128 * 128);

    float st0[4], st1[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col = warp_col_base + c;
        float2 sv = reinterpret_cast<const float2*>(s_in + (size_t)col * 128)[lane];
        st0[c] = sv.x;
        st1[c] = sv.y;
    }

    for (int t = 0; t < n_tok; ++t) {
        const int buf = t & 1;
        const size_t base = ((size_t)(seq * n_tok + t) * H + h) * 128;

        if (warp_id == 0) {
            float2 qv = reinterpret_cast<const float2*>(q + base)[lane];
            float qs = gdn_warp_sum64(qv.x * qv.x + qv.y * qv.y);
            float q_inv = rsqrtf(qs + eps) * qk_scale;
            reinterpret_cast<float2*>(smem_q[buf])[lane] = make_float2(qv.x * q_inv, qv.y * q_inv);
        } else if (warp_id == 1) {
            float2 kv = reinterpret_cast<const float2*>(k + base)[lane];
            float ks = gdn_warp_sum64(kv.x * kv.x + kv.y * kv.y);
            float k_inv = rsqrtf(ks + eps);
            reinterpret_cast<float2*>(smem_k[buf])[lane] = make_float2(kv.x * k_inv, kv.y * k_inv);
        } else if (warp_id == 2) {
            if (lane < 16) {
                smem_v[buf][lane] = v[base + cta_col_base + lane];
            }
            if (lane == 0) {
                size_t gb_idx = (size_t)(seq * n_tok + t) * H + h;
                smem_decay[buf] = expf(g[gb_idx]);
                smem_beta[buf] = beta[gb_idx];
            }
        }

        __syncthreads();

        float2 qv = reinterpret_cast<const float2*>(smem_q[buf])[lane];
        float2 kv = reinterpret_cast<const float2*>(smem_k[buf])[lane];
        float q0 = qv.x, q1 = qv.y;
        float k0 = kv.x, k1 = kv.y;
        float decay = smem_decay[buf];
        float b_val = smem_beta[buf];
        float my_v = smem_v[buf][warp_id * 4 + (lane & 3)];

        float p0, p1, p2, p3;
        st0[0] *= decay; st1[0] *= decay; p0 = st0[0] * k0 + st1[0] * k1;
        st0[1] *= decay; st1[1] *= decay; p1 = st0[1] * k0 + st1[1] * k1;
        st0[2] *= decay; st1[2] *= decay; p2 = st0[2] * k0 + st1[2] * k1;
        st0[3] *= decay; st1[3] *= decay; p3 = st0[3] * k0 + st1[3] * k1;

        float kv_lane = gdn_warp_sum64_4(p0, p1, p2, p3);
        float my_delta = (my_v - kv_lane) * b_val;

        const unsigned long long mask = 0xffffffffffffffffULL;
        float d0 = __shfl_sync(mask, my_delta, 0, 64);
        float d1 = __shfl_sync(mask, my_delta, 1, 64);
        float d2 = __shfl_sync(mask, my_delta, 2, 64);
        float d3 = __shfl_sync(mask, my_delta, 3, 64);

        float oq0, oq1, oq2, oq3;
        st0[0] = fmaf(k0, d0, st0[0]); st1[0] = fmaf(k1, d0, st1[0]); oq0 = st0[0] * q0 + st1[0] * q1;
        st0[1] = fmaf(k0, d1, st0[1]); st1[1] = fmaf(k1, d1, st1[1]); oq1 = st0[1] * q0 + st1[1] * q1;
        st0[2] = fmaf(k0, d2, st0[2]); st1[2] = fmaf(k1, d2, st1[2]); oq2 = st0[2] * q0 + st1[2] * q1;
        st0[3] = fmaf(k0, d3, st0[3]); st1[3] = fmaf(k1, d3, st1[3]); oq3 = st0[3] * q0 + st1[3] * q1;

        float o_lane = gdn_warp_sum64_4(oq0, oq1, oq2, oq3);
        if (lane < 4) {
            out[base + warp_col_base + lane] = o_lane;
        }
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col = warp_col_base + c;
        reinterpret_cast<float2*>(s_out + (size_t)col * 128)[lane] = make_float2(st0[c], st1[c]);
    }
}

void launch_op1_gdn(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* init_state,
    float* out, float* final_state,
    int H, int S_v, int n_tok, int n_seq, float eps, float qk_scale,
    cudaStream_t stream
) {
    bool aligned = ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)init_state | (uintptr_t)final_state) & 7ULL) == 0ULL);
    if (S_v == 128 && aligned) {
        dim3 grid(8, H, n_seq);
        dim3 block(256);
        op1_gdn_multiwarp_lds_128_kernel<<<grid, block, 0, stream>>>(
            q, k, v, g, beta, init_state, out, final_state,
            H, n_tok, n_seq, eps, qk_scale
        );
    } else {
        dim3 grid(H, n_seq, (S_v + 3) / 4);
        dim3 block(64);
        op1_gdn_control_kernel<<<grid, block, 0, stream>>>(
            q, k, v, g, beta, init_state, out, final_state,
            H, S_v, n_tok, n_seq, eps, qk_scale
        );
    }
}
