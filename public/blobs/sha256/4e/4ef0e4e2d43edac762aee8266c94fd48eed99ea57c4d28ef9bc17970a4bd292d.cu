// op1_gated_delta_net: NemoChonk (Mistral-5) Gated DeltaNet SSM
// FP64-accurate q/k L2 norm and decay=exp(g) in parallel producer warps + double-buffered LDS,
// bit-exact 32->16->8->4->2->1 packed 4-way Wave64 reduction, and L2 fast-axis grid(8,H,n_seq).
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

static __device__ __forceinline__ double gdn_warp_sum64_d(double x) {
    const unsigned long long mask = 0xffffffffffffffffULL;
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        int lo = __double2loint(x);
        int hi = __double2hiint(x);
        lo = __shfl_xor_sync(mask, lo, offset, 64);
        hi = __shfl_xor_sync(mask, hi, offset, 64);
        x += __hiloint2double(hi, lo);
    }
    return x;
}

static __device__ __forceinline__ float gdn_warp_sum64_4_exact(float p0, float p1, float p2, float p3) {
    const unsigned int lane = threadIdx.x & 63;
    const unsigned long long mask = 0xffffffffffffffffULL;
    const bool hi32 = (lane & 32) != 0;
    float s0 = (hi32 ? p1 : p0) + __shfl_xor_sync(mask, hi32 ? p0 : p1, 32, 64);
    float s2 = (hi32 ? p3 : p2) + __shfl_xor_sync(mask, hi32 ? p2 : p3, 32, 64);
    const bool hi16 = (lane & 16) != 0;
    float acc = (hi16 ? s2 : s0) + __shfl_xor_sync(mask, hi16 ? s0 : s2, 16, 64);
    acc += __shfl_xor_sync(mask, acc, 8, 64);
    acc += __shfl_xor_sync(mask, acc, 4, 64);
    acc += __shfl_xor_sync(mask, acc, 2, 64);
    acc += __shfl_xor_sync(mask, acc, 1, 64);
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
    const int cta_col_base = blockIdx.x * 16;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;
    if (h >= H || seq >= n_seq) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;   // 0..3
    const int lane = tid & 63;      // 0..63
    const int warp_col_base = cta_col_base + warp_id * 4;
    const int my_c = ((lane >> 5) & 1) | (((lane >> 4) & 1) << 1);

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
        st0[c] = s_in[(size_t)col * 128 + lane];
        st1[c] = s_in[(size_t)col * 128 + lane + 64];
    }

    const unsigned long long mask = 0xffffffffffffffffULL;

    for (int t = 0; t < n_tok; ++t) {
        const int buf = t & 1;
        const size_t base = ((size_t)(seq * n_tok + t) * H + h) * 128;

        if (warp_id == 0) {
            double q0 = (double)q[base + lane];
            double q1 = (double)q[base + lane + 64];
            double qs = gdn_warp_sum64_d(q0 * q0 + q1 * q1);
            double q_inv = (1.0 / sqrt(qs + (double)eps)) * (double)qk_scale;
            smem_q[buf][lane] = (float)(q0 * q_inv);
            smem_q[buf][lane + 64] = (float)(q1 * q_inv);
        } else if (warp_id == 1) {
            double k0 = (double)k[base + lane];
            double k1 = (double)k[base + lane + 64];
            double ks = gdn_warp_sum64_d(k0 * k0 + k1 * k1);
            double k_inv = 1.0 / sqrt(ks + (double)eps);
            smem_k[buf][lane] = (float)(k0 * k_inv);
            smem_k[buf][lane + 64] = (float)(k1 * k_inv);
        } else if (warp_id == 2) {
            if (lane < 16) {
                smem_v[buf][lane] = v[base + cta_col_base + lane];
            }
        } else {
            if (lane == 0) {
                size_t gb_idx = (size_t)(seq * n_tok + t) * H + h;
                smem_decay[buf] = (float)exp((double)g[gb_idx]);
                smem_beta[buf] = beta[gb_idx];
            }
        }

        __syncthreads();

        float q0 = smem_q[buf][lane];
        float q1 = smem_q[buf][lane + 64];
        float k0 = smem_k[buf][lane];
        float k1 = smem_k[buf][lane + 64];
        float decay = smem_decay[buf];
        float b_val = smem_beta[buf];
        float my_v = smem_v[buf][warp_id * 4 + my_c];

        float p0, p1, p2, p3;
        st0[0] *= decay; st1[0] *= decay; p0 = st0[0] * k0 + st1[0] * k1;
        st0[1] *= decay; st1[1] *= decay; p1 = st0[1] * k0 + st1[1] * k1;
        st0[2] *= decay; st1[2] *= decay; p2 = st0[2] * k0 + st1[2] * k1;
        st0[3] *= decay; st1[3] *= decay; p3 = st0[3] * k0 + st1[3] * k1;

        float kv_lane = gdn_warp_sum64_4_exact(p0, p1, p2, p3);
        float my_delta = (my_v - kv_lane) * b_val;

        float d0 = __shfl_sync(mask, my_delta, 0, 64);
        float d1 = __shfl_sync(mask, my_delta, 32, 64);
        float d2 = __shfl_sync(mask, my_delta, 16, 64);
        float d3 = __shfl_sync(mask, my_delta, 48, 64);

        float oq0, oq1, oq2, oq3;
        st0[0] = fmaf(k0, d0, st0[0]); st1[0] = fmaf(k1, d0, st1[0]); oq0 = st0[0] * q0 + st1[0] * q1;
        st0[1] = fmaf(k0, d1, st0[1]); st1[1] = fmaf(k1, d1, st1[1]); oq1 = st0[1] * q0 + st1[1] * q1;
        st0[2] = fmaf(k0, d2, st0[2]); st1[2] = fmaf(k1, d2, st1[2]); oq2 = st0[2] * q0 + st1[2] * q1;
        st0[3] = fmaf(k0, d3, st0[3]); st1[3] = fmaf(k1, d3, st1[3]); oq3 = st0[3] * q0 + st1[3] * q1;

        float o_lane = gdn_warp_sum64_4_exact(oq0, oq1, oq2, oq3);
        if ((lane & 15) == 0) {
            out[base + warp_col_base + my_c] = o_lane;
        }
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col = warp_col_base + c;
        s_out[(size_t)col * 128 + lane] = st0[c];
        s_out[(size_t)col * 128 + lane + 64] = st1[c];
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
