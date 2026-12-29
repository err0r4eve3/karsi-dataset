#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// v9: Ping-pong SMEM double-buffered 128-thread (4 half-wave) 8-lane-per-column fused kernel.
// Improvements over v8 (s0011, 3.106x):
// 1. Ping-pong SMEM (sm_qk[2][4][32], sm_v[2][3][16], sm_sc[2][4] = 4.5 KiB total) eliminates
//    the end-of-iteration __syncthreads(), cutting barriers per token in half (2 -> 1)!
// 2. 4-way parallel FMA accumulator tree (kv0..kv3) cuts dot-product FMA latency depth 4x.
// 3. 128-bit float4 coalesced loads for sm_v[3][16] (tid < 12) instead of 48 scalar loads.

__launch_bounds__(128)
static __global__ void gdn_wave64_8lane_pingpong_kernel(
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
    const int tid = threadIdx.x;     // 0..127 (2 Wave64s = 4 half-waves)

    const int hw = tid >> 5;         // 0..3 (0=q, 1=k0, 2=k1, 3=k2)
    const int hlane = tid & 31;      // 0..31
    const int col_local = tid >> 3;  // 0..15
    const int col = col_blk * 16 + col_local;
    const int lane_c = tid & 7;      // 0..7 (8 lanes per col, 4 float4s = 16 floats/lane)

    const size_t head_st_base = ((size_t)seq * 24 + h) * (128 * 128);
    const size_t col_st_off = head_st_base + (size_t)col * 128;

    const float4* st_in = reinterpret_cast<const float4*>(state_in + col_st_off);
    float4 s0 = st_in[lane_c];
    float4 s1 = st_in[lane_c + 8];
    float4 s2 = st_in[lane_c + 16];
    float4 s3 = st_in[lane_c + 24];

    __shared__ float4 sm_qk[2][4][32];  // 4096 B (ping-pong)
    __shared__ float sm_v[2][3][16];    // 384 B (ping-pong)
    __shared__ float sm_sc[2][4];       // 32 B (ping-pong)

    if (T > 0) {
        const int vec_off = (hw == 0) ? (h * 128) : (3072 + ((hw - 1) * 24 + h) * 128);
        const float* base0 = mixed + ((size_t)seq * T) * 16896;
        float4 cur_v = reinterpret_cast<const float4*>(base0 + vec_off)[hlane];

        for (int t = 0; t < T; ++t) {
            const int buf = t & 1;
            const size_t ts = (size_t)seq * T + t;
            const float* mixed_base = mixed + ts * 16896;

            // 1. In-register 32-lane L2-norm for q, k0, k1, k2 in parallel
            float ss = cur_v.x * cur_v.x + cur_v.y * cur_v.y + cur_v.z * cur_v.z + cur_v.w * cur_v.w;
            ss += __shfl_xor_sync(0xffffffffu, ss, 16);
            ss += __shfl_xor_sync(0xffffffffu, ss, 8);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            float inv = rsqrtf(ss + eps);

            sm_qk[buf][hw][hlane] = make_float4(cur_v.x * inv, cur_v.y * inv, cur_v.z * inv, cur_v.w * inv);

            // Prefetch token (t + 1) q/k into 4 registers
            float4 next_v;
            if (t + 1 < T) {
                next_v = reinterpret_cast<const float4*>(mixed_base + 16896 + vec_off)[hlane];
            }

            // 128-bit float4 coalesced load of sm_v[buf][3][16] + scalars g0, b0, b1, b2
            if (tid < 12) {
                int r = tid >> 2;
                int c4 = tid & 3;
                reinterpret_cast<float4*>(sm_v[buf][r])[c4] =
                    reinterpret_cast<const float4*>(mixed_base + 12288 + (r * 24 + h) * 64 + col_blk * 16)[c4];
            } else if (tid == 64) {
                sm_sc[buf][0] = expf(g_in[ts * 24 + h]);
            } else if (tid >= 65 && tid <= 67) {
                sm_sc[buf][tid - 64] = beta_in[(ts * 3 + (tid - 65)) * 24 + h];
            }
            __syncthreads();

            const float g0 = sm_sc[buf][0];
            const float b0 = sm_sc[buf][1];
            const float b1 = sm_sc[buf][2];
            const float b2 = sm_sc[buf][3];

            // --- Step 0 (with decay g0) ---
            {
                float4 k0 = sm_qk[buf][1][lane_c];
                float4 k1 = sm_qk[buf][1][lane_c + 8];
                float4 k2 = sm_qk[buf][1][lane_c + 16];
                float4 k3 = sm_qk[buf][1][lane_c + 24];

                float kv0 = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
                float kv1 = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, s1.w * k1.w)));
                float kv2 = fmaf(s2.x, k2.x, fmaf(s2.y, k2.y, fmaf(s2.z, k2.z, s2.w * k2.w)));
                float kv3 = fmaf(s3.x, k3.x, fmaf(s3.y, k3.y, fmaf(s3.z, k3.z, s3.w * k3.w)));
                float kv = (kv0 + kv1) + (kv2 + kv3);
                kv += __shfl_xor_sync(0xffffffffu, kv, 4);
                kv += __shfl_xor_sync(0xffffffffu, kv, 2);
                kv += __shfl_xor_sync(0xffffffffu, kv, 1);

                float delta = (sm_v[buf][0][col_local] - g0 * kv) * b0;
                s0.x = fmaf(g0, s0.x, k0.x * delta);
                s0.y = fmaf(g0, s0.y, k0.y * delta);
                s0.z = fmaf(g0, s0.z, k0.z * delta);
                s0.w = fmaf(g0, s0.w, k0.w * delta);
                s1.x = fmaf(g0, s1.x, k1.x * delta);
                s1.y = fmaf(g0, s1.y, k1.y * delta);
                s1.z = fmaf(g0, s1.z, k1.z * delta);
                s1.w = fmaf(g0, s1.w, k1.w * delta);
                s2.x = fmaf(g0, s2.x, k2.x * delta);
                s2.y = fmaf(g0, s2.y, k2.y * delta);
                s2.z = fmaf(g0, s2.z, k2.z * delta);
                s2.w = fmaf(g0, s2.w, k2.w * delta);
                s3.x = fmaf(g0, s3.x, k3.x * delta);
                s3.y = fmaf(g0, s3.y, k3.y * delta);
                s3.z = fmaf(g0, s3.z, k3.z * delta);
                s3.w = fmaf(g0, s3.w, k3.w * delta);
            }

            // --- Step 1 (g = 1.0f) ---
            {
                float4 k0 = sm_qk[buf][2][lane_c];
                float4 k1 = sm_qk[buf][2][lane_c + 8];
                float4 k2 = sm_qk[buf][2][lane_c + 16];
                float4 k3 = sm_qk[buf][2][lane_c + 24];

                float kv0 = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
                float kv1 = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, s1.w * k1.w)));
                float kv2 = fmaf(s2.x, k2.x, fmaf(s2.y, k2.y, fmaf(s2.z, k2.z, s2.w * k2.w)));
                float kv3 = fmaf(s3.x, k3.x, fmaf(s3.y, k3.y, fmaf(s3.z, k3.z, s3.w * k3.w)));
                float kv = (kv0 + kv1) + (kv2 + kv3);
                kv += __shfl_xor_sync(0xffffffffu, kv, 4);
                kv += __shfl_xor_sync(0xffffffffu, kv, 2);
                kv += __shfl_xor_sync(0xffffffffu, kv, 1);

                float delta = (sm_v[buf][1][col_local] - kv) * b1;
                s0.x = fmaf(k0.x, delta, s0.x);
                s0.y = fmaf(k0.y, delta, s0.y);
                s0.z = fmaf(k0.z, delta, s0.z);
                s0.w = fmaf(k0.w, delta, s0.w);
                s1.x = fmaf(k1.x, delta, s1.x);
                s1.y = fmaf(k1.y, delta, s1.y);
                s1.z = fmaf(k1.z, delta, s1.z);
                s1.w = fmaf(k1.w, delta, s1.w);
                s2.x = fmaf(k2.x, delta, s2.x);
                s2.y = fmaf(k2.y, delta, s2.y);
                s2.z = fmaf(k2.z, delta, s2.z);
                s2.w = fmaf(k2.w, delta, s2.w);
                s3.x = fmaf(k3.x, delta, s3.x);
                s3.y = fmaf(k3.y, delta, s3.y);
                s3.z = fmaf(k3.z, delta, s3.z);
                s3.w = fmaf(k3.w, delta, s3.w);
            }

            // --- Step 2 (g = 1.0f) + output q dot-product ---
            {
                float4 k0 = sm_qk[buf][3][lane_c];
                float4 k1 = sm_qk[buf][3][lane_c + 8];
                float4 k2 = sm_qk[buf][3][lane_c + 16];
                float4 k3 = sm_qk[buf][3][lane_c + 24];

                float kv0 = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
                float kv1 = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, s1.w * k1.w)));
                float kv2 = fmaf(s2.x, k2.x, fmaf(s2.y, k2.y, fmaf(s2.z, k2.z, s2.w * k2.w)));
                float kv3 = fmaf(s3.x, k3.x, fmaf(s3.y, k3.y, fmaf(s3.z, k3.z, s3.w * k3.w)));
                float kv = (kv0 + kv1) + (kv2 + kv3);
                kv += __shfl_xor_sync(0xffffffffu, kv, 4);
                kv += __shfl_xor_sync(0xffffffffu, kv, 2);
                kv += __shfl_xor_sync(0xffffffffu, kv, 1);

                float delta = (sm_v[buf][2][col_local] - kv) * b2;
                s0.x = fmaf(k0.x, delta, s0.x);
                s0.y = fmaf(k0.y, delta, s0.y);
                s0.z = fmaf(k0.z, delta, s0.z);
                s0.w = fmaf(k0.w, delta, s0.w);
                s1.x = fmaf(k1.x, delta, s1.x);
                s1.y = fmaf(k1.y, delta, s1.y);
                s1.z = fmaf(k1.z, delta, s1.z);
                s1.w = fmaf(k1.w, delta, s1.w);
                s2.x = fmaf(k2.x, delta, s2.x);
                s2.y = fmaf(k2.y, delta, s2.y);
                s2.z = fmaf(k2.z, delta, s2.z);
                s2.w = fmaf(k2.w, delta, s2.w);
                s3.x = fmaf(k3.x, delta, s3.x);
                s3.y = fmaf(k3.y, delta, s3.y);
                s3.z = fmaf(k3.z, delta, s3.z);
                s3.w = fmaf(k3.w, delta, s3.w);

                float4 q0 = sm_qk[buf][0][lane_c];
                float4 q1 = sm_qk[buf][0][lane_c + 8];
                float4 q2 = sm_qk[buf][0][lane_c + 16];
                float4 q3 = sm_qk[buf][0][lane_c + 24];

                float a0 = fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, s0.w * q0.w)));
                float a1 = fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, s1.w * q1.w)));
                float a2 = fmaf(s2.x, q2.x, fmaf(s2.y, q2.y, fmaf(s2.z, q2.z, s2.w * q2.w)));
                float a3 = fmaf(s3.x, q3.x, fmaf(s3.y, q3.y, fmaf(s3.z, q3.z, s3.w * q3.w)));
                float attn = (a0 + a1) + (a2 + a3);
                attn += __shfl_xor_sync(0xffffffffu, attn, 4);
                attn += __shfl_xor_sync(0xffffffffu, attn, 2);
                attn += __shfl_xor_sync(0xffffffffu, attn, 1);

                if (lane_c == 0) {
                    out_f32[(ts * 24 + h) * 64 + col] = attn * scale;
                }
            }

            if (t + 1 < T) {
                cur_v = next_v;
                // NO __syncthreads() needed here because t+1 writes to buffer (1 - buf)!
                // The single __syncthreads() inside t+1 guarantees all waves finished reading
                // buffer buf before t+2 ever overwrites buffer buf!
            }
        }
    }

    float4* st_out = reinterpret_cast<float4*>(state_out + col_st_off);
    st_out[lane_c]      = s0;
    st_out[lane_c + 8]  = s1;
    st_out[lane_c + 16] = s2;
    st_out[lane_c + 24] = s3;

    if (state_out != state_in) {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4* st_z = reinterpret_cast<float4*>(state_out + col_st_off + (size_t)64 * 128);
        st_z[lane_c]      = z4;
        st_z[lane_c + 8]  = z4;
        st_z[lane_c + 16] = z4;
        st_z[lane_c + 24] = z4;
    }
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
    gdn_wave64_8lane_pingpong_kernel<<<dim3(24, S, 4), 128, 0, stream>>>(
        mixed, g_in, beta_in, state_in, out_f32, state_out, T, S, eps, scale
    );
}
