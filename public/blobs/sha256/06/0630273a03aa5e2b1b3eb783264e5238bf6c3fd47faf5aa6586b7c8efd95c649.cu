#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// v1: Single-kernel fused rectangular [64 cols x 128 rows] 3-Householder GDN recurrence.
// - Eliminates all 3 workspace pre-passes (L2 norm q/k, pad q/v/g) and T*S cudaMemcpy2DAsync calls.
// - Operates only on active cols 0..63; zeros cols 64..127 in state_out via coalesced float4 stores.
// - Computes exp(g) only once per token (step 0) and q dot-product only once per token (after step 2).
// - Keeps 128-row state slice in registers (float4 s0, s1) across all T tokens.

__launch_bounds__(256)
static __global__ void gdn_fused_rect_kernel(
    const float* __restrict__ mixed,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ state_in,
    float* __restrict__ out_f32,
    float* __restrict__ state_out,
    int T, int S, float eps, float scale
) {
    const int h = blockIdx.x;        // 0..23
    const int seq = blockIdx.y;      // 0..S-1
    const int col_blk = blockIdx.z;  // 0..3 (16 cols per CTA)
    const int tid = threadIdx.x;     // 0..255 (4 Wave64s)

    const int wave_id = tid >> 6;    // 0..3
    const int lane = tid & 63;       // 0..63
    const int col_local = tid >> 4;  // 0..15
    const int col = col_blk * 16 + col_local; // 0..63
    const int lane_c = tid & 15;     // 0..15

    const size_t head_st_base = ((size_t)seq * 24 + h) * (128 * 128);
    const size_t col_st_off = head_st_base + (size_t)col * 128;

    const float4* st_in_v4 = reinterpret_cast<const float4*>(state_in + col_st_off);
    float4 s0 = st_in_v4[lane_c];
    float4 s1 = st_in_v4[lane_c + 16];

    __shared__ float sm_qk[4][128];
    __shared__ float sm_red[8];
    __shared__ float sm_v[3][16];
    __shared__ float sm_sc[4]; // g0, b0, b1, b2

    for (int t = 0; t < T; ++t) {
        const size_t ts = (size_t)seq * T + t;
        const float* mixed_base = mixed + ts * 16896;

        // 1. Parallel L2-norm of q (wave 0) and k0, k1, k2 (waves 1..3)
        const float* vec_src = (wave_id == 0)
            ? (mixed_base + h * 128)
            : (mixed_base + 3072 + ((wave_id - 1) * 24 + h) * 128);

        float a = vec_src[lane];
        float b = vec_src[lane + 64];
        float ss = a * a + b * b;

        // Wave64 half-warp butterfly reduction (0..31 and 32..63 independently)
        ss += __shfl_xor_sync(0xffffffffu, ss, 16);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);

        if ((lane & 31) == 0) {
            sm_red[wave_id * 2 + (lane >> 5)] = ss;
        }

        // Load v[0..2][col_blk*16 .. +15] into sm_v
        if (tid < 48) {
            int r = tid >> 4;
            int c = tid & 15;
            sm_v[r][c] = mixed_base[12288 + (r * 24 + h) * 64 + col_blk * 16 + c];
        }
        // Load g0, b0, b1, b2
        if (tid == 0) {
            sm_sc[0] = expf(g_in[ts * 24 + h]);
        } else if (tid >= 1 && tid <= 3) {
            sm_sc[tid] = beta_in[(ts * 3 + (tid - 1)) * 24 + h];
        }
        __syncthreads();

        float inv = rsqrtf(sm_red[wave_id * 2] + sm_red[wave_id * 2 + 1] + eps);
        sm_qk[wave_id][lane] = a * inv;
        sm_qk[wave_id][lane + 64] = b * inv;
        __syncthreads();

        const float g0 = sm_sc[0];
        const float b0 = sm_sc[1];
        const float b1 = sm_sc[2];
        const float b2 = sm_sc[3];

        // Step 0 (with decay g0)
        {
            const float4* k_v4 = reinterpret_cast<const float4*>(sm_qk[1]);
            float4 k0 = k_v4[lane_c];
            float4 k1 = k_v4[lane_c + 16];
            float kv = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w
                     + s1.x * k1.x + s1.y * k1.y + s1.z * k1.z + s1.w * k1.w;
            kv += __shfl_xor_sync(0xffffffffu, kv, 8);
            kv += __shfl_xor_sync(0xffffffffu, kv, 4);
            kv += __shfl_xor_sync(0xffffffffu, kv, 2);
            kv += __shfl_xor_sync(0xffffffffu, kv, 1);

            float delta = (sm_v[0][col_local] - g0 * kv) * b0;
            s0.x = fmaf(g0, s0.x, k0.x * delta);
            s0.y = fmaf(g0, s0.y, k0.y * delta);
            s0.z = fmaf(g0, s0.z, k0.z * delta);
            s0.w = fmaf(g0, s0.w, k0.w * delta);
            s1.x = fmaf(g0, s1.x, k1.x * delta);
            s1.y = fmaf(g0, s1.y, k1.y * delta);
            s1.z = fmaf(g0, s1.z, k1.z * delta);
            s1.w = fmaf(g0, s1.w, k1.w * delta);
        }

        // Step 1 (g = 1.0f)
        {
            const float4* k_v4 = reinterpret_cast<const float4*>(sm_qk[2]);
            float4 k0 = k_v4[lane_c];
            float4 k1 = k_v4[lane_c + 16];
            float kv = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w
                     + s1.x * k1.x + s1.y * k1.y + s1.z * k1.z + s1.w * k1.w;
            kv += __shfl_xor_sync(0xffffffffu, kv, 8);
            kv += __shfl_xor_sync(0xffffffffu, kv, 4);
            kv += __shfl_xor_sync(0xffffffffu, kv, 2);
            kv += __shfl_xor_sync(0xffffffffu, kv, 1);

            float delta = (sm_v[1][col_local] - kv) * b1;
            s0.x = fmaf(k0.x, delta, s0.x);
            s0.y = fmaf(k0.y, delta, s0.y);
            s0.z = fmaf(k0.z, delta, s0.z);
            s0.w = fmaf(k0.w, delta, s0.w);
            s1.x = fmaf(k1.x, delta, s1.x);
            s1.y = fmaf(k1.y, delta, s1.y);
            s1.z = fmaf(k1.z, delta, s1.z);
            s1.w = fmaf(k1.w, delta, s1.w);
        }

        // Step 2 (g = 1.0f) + output q dot-product
        {
            const float4* k_v4 = reinterpret_cast<const float4*>(sm_qk[3]);
            float4 k0 = k_v4[lane_c];
            float4 k1 = k_v4[lane_c + 16];
            float kv = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w
                     + s1.x * k1.x + s1.y * k1.y + s1.z * k1.z + s1.w * k1.w;
            kv += __shfl_xor_sync(0xffffffffu, kv, 8);
            kv += __shfl_xor_sync(0xffffffffu, kv, 4);
            kv += __shfl_xor_sync(0xffffffffu, kv, 2);
            kv += __shfl_xor_sync(0xffffffffu, kv, 1);

            float delta = (sm_v[2][col_local] - kv) * b2;
            s0.x = fmaf(k0.x, delta, s0.x);
            s0.y = fmaf(k0.y, delta, s0.y);
            s0.z = fmaf(k0.z, delta, s0.z);
            s0.w = fmaf(k0.w, delta, s0.w);
            s1.x = fmaf(k1.x, delta, s1.x);
            s1.y = fmaf(k1.y, delta, s1.y);
            s1.z = fmaf(k1.z, delta, s1.z);
            s1.w = fmaf(k1.w, delta, s1.w);

            const float4* q_v4 = reinterpret_cast<const float4*>(sm_qk[0]);
            float4 q0 = q_v4[lane_c];
            float4 q1 = q_v4[lane_c + 16];
            float attn = s0.x * q0.x + s0.y * q0.y + s0.z * q0.z + s0.w * q0.w
                       + s1.x * q1.x + s1.y * q1.y + s1.z * q1.z + s1.w * q1.w;
            attn += __shfl_xor_sync(0xffffffffu, attn, 8);
            attn += __shfl_xor_sync(0xffffffffu, attn, 4);
            attn += __shfl_xor_sync(0xffffffffu, attn, 2);
            attn += __shfl_xor_sync(0xffffffffu, attn, 1);

            if (lane_c == 0) {
                out_f32[(ts * 24 + h) * 64 + col] = attn * scale;
            }
        }

        if (t + 1 < T) {
            __syncthreads();
        }
    }

    // Store active cols 0..63 and zero cols 64..127
    float4* st_out_v4 = reinterpret_cast<float4*>(state_out + col_st_off);
    st_out_v4[lane_c] = s0;
    st_out_v4[lane_c + 16] = s1;

    float4* st_zero_v4 = reinterpret_cast<float4*>(state_out + col_st_off + (size_t)64 * 128);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    st_zero_v4[lane_c] = z4;
    st_zero_v4[lane_c + 16] = z4;
}

void launch_gdn_householder_xcore(
    const float* mixed,
    const float* g_in,
    const float* beta_in,
    const float* state_in,
    float* out_f32,
    float* state_out,
    void* workspace,
    size_t workspace_bytes,
    int T, int S, float eps,
    cudaStream_t stream
) {
    (void)workspace;
    (void)workspace_bytes;
    const float scale = 1.0f / sqrtf(128.0f);
    gdn_fused_rect_kernel<<<dim3(24, S, 4), 256, 0, stream>>>(
        mixed, g_in, beta_in, state_in, out_f32, state_out, T, S, eps, scale
    );
}
