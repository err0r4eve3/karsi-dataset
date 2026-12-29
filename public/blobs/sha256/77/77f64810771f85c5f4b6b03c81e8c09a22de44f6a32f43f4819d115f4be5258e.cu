// op1_gated_delta_net: Bit-exact multi-warp LDS-staged T_TILE=8 float4 coalesced kernel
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
    const float* s_in = init_state + (((size_t)seq * H + h) * S_v * S_v);
    float* s_out = final_state + (((size_t)seq * H + h) * S_v * S_v);

    float st0[4], st1[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col = col_base + c;
        st0[c] = s_in[col * S_v + lane];
        st1[c] = s_in[col * S_v + lane + 64];
    }

    for (int t = 0; t < n_tok; ++t) {
        const size_t base = (((size_t)seq * n_tok + t) * H + h) * S_v;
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

        float g_val = g[((size_t)seq * n_tok + t) * H + h];
        float b_val = beta[((size_t)seq * n_tok + t) * H + h];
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

struct __align__(16) GdnSharedExact {
    union {
        struct {
            float q[8][128];
            float k[8][128];
        } qk;
        float state_buf[16][128];
    };
    float v[8][16];
    float out[8][16];
    float decay[8];
    float beta[8];
};

__global__ void __launch_bounds__(256) op1_gdn_tiled_exact_kernel(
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
    constexpr int B_COL = 16;
    constexpr int T_TILE = 8;

    const int col_block = blockIdx.x;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int half = lane >> 5;
    const int sub = lane & 31;

    const int cta_col_base = col_block * B_COL;

    __shared__ GdnSharedExact smem;

    const float* s_in = init_state + (((size_t)seq * H + h) * 128 * 128);
    float* s_out = final_state + (((size_t)seq * H + h) * 128 * 128);

    // Coalesced float4 load of 16x128 init_state slice (512 float4s across 256 threads = 2 per thread)
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = i * 256 + tid;
        int col = idx >> 5;
        int f4 = idx & 31;
        *reinterpret_cast<float4*>(&smem.state_buf[col][f4 * 4]) =
            *reinterpret_cast<const float4*>(&s_in[(size_t)(cta_col_base + col) * 128 + f4 * 4]);
    }
    __syncthreads();

    float st0[4], st1[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int local_col = warp_id * 4 + c;
        st0[c] = smem.state_buf[local_col][lane];
        st1[c] = smem.state_buf[local_col][lane + 64];
    }
    __syncthreads();

    for (int t0 = 0; t0 < n_tok; t0 += T_TILE) {
        const int tile_len = (n_tok - t0 < T_TILE) ? (n_tok - t0) : T_TILE;

        // Each warp loads 2 tokens of q (half=0) and k (half=1) via float4 into smem
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            int tt = warp_id * 2 + m;
            if (tt < tile_len) {
                const size_t base = (((size_t)seq * n_tok + t0 + tt) * H + h) * 128;
                const float* src = (half == 0) ? q : k;
                float4 vec = *reinterpret_cast<const float4*>(&src[base + sub * 4]);
                float* dst = (half == 0) ? &smem.qk.q[tt][sub * 4] : &smem.qk.k[tt][sub * 4];
                *reinterpret_cast<float4*>(dst) = vec;
            }
        }

        if (tid < tile_len * 4) {
            int tt = tid >> 2;
            int f4 = tid & 3;
            const size_t base = (((size_t)seq * n_tok + t0 + tt) * H + h) * 128 + cta_col_base;
            *reinterpret_cast<float4*>(&smem.v[tt][f4 * 4]) =
                *reinterpret_cast<const float4*>(&v[base + f4 * 4]);
        }

        if (tid < tile_len) {
            const size_t gb_idx = ((size_t)seq * n_tok + t0 + tid) * H + h;
            smem.decay[tid] = expf(g[gb_idx]);
            smem.beta[tid] = beta[gb_idx];
        }

        __syncwarp(0xffffffffffffffffULL);

        // Bit-exact L2 norm on q and k per warp for its 2 tokens
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            int tt = warp_id * 2 + m;
            if (tt < tile_len) {
                float q0 = smem.qk.q[tt][lane];
                float q1 = smem.qk.q[tt][lane + 64];
                float k0 = smem.qk.k[tt][lane];
                float k1 = smem.qk.k[tt][lane + 64];
                float qs = gdn_warp_sum64(q0 * q0 + q1 * q1);
                float ks = gdn_warp_sum64(k0 * k0 + k1 * k1);
                float q_inv = rsqrtf(qs + eps) * qk_scale;
                float k_inv = rsqrtf(ks + eps);
                smem.qk.q[tt][lane] = q0 * q_inv;
                smem.qk.q[tt][lane + 64] = q1 * q_inv;
                smem.qk.k[tt][lane] = k0 * k_inv;
                smem.qk.k[tt][lane + 64] = k1 * k_inv;
            }
        }

        __syncthreads();

        for (int tt = 0; tt < tile_len; ++tt) {
            float q0 = smem.qk.q[tt][lane];
            float q1 = smem.qk.q[tt][lane + 64];
            float k0 = smem.qk.k[tt][lane];
            float k1 = smem.qk.k[tt][lane + 64];
            float decay = smem.decay[tt];
            float b_val = smem.beta[tt];

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int local_col = warp_id * 4 + c;
                float s0 = st0[c] * decay;
                float s1 = st1[c] * decay;
                float kv = gdn_warp_sum64(s0 * k0 + s1 * k1);
                float delta = (smem.v[tt][local_col] - kv) * b_val;
                s0 = fmaf(k0, delta, s0);
                s1 = fmaf(k1, delta, s1);
                st0[c] = s0;
                st1[c] = s1;
                float o_val = gdn_warp_sum64(s0 * q0 + s1 * q1);
                if (lane == 0) {
                    smem.out[tt][local_col] = o_val;
                }
            }
        }

        __syncthreads();

        if (tid < tile_len * 4) {
            int tt = tid >> 2;
            int f4 = tid & 3;
            const size_t base = (((size_t)seq * n_tok + t0 + tt) * H + h) * 128 + cta_col_base;
            *reinterpret_cast<float4*>(&out[base + f4 * 4]) =
                *reinterpret_cast<const float4*>(&smem.out[tt][f4 * 4]);
        }

        if (t0 + T_TILE < n_tok) {
            __syncthreads();
        }
    }

    __syncthreads();
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int local_col = warp_id * 4 + c;
        smem.state_buf[local_col][lane] = st0[c];
        smem.state_buf[local_col][lane + 64] = st1[c];
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = i * 256 + tid;
        int col = idx >> 5;
        int f4 = idx & 31;
        *reinterpret_cast<float4*>(&s_out[(size_t)(cta_col_base + col) * 128 + f4 * 4]) =
            *reinterpret_cast<const float4*>(&smem.state_buf[col][f4 * 4]);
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
        dim3 grid(128 / 16, H, n_seq);
        dim3 block(256);
        op1_gdn_tiled_exact_kernel<<<grid, block, 0, stream>>>(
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
