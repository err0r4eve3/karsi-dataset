#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// v6: Single-Wave64 (64-thread CTA), 2-column-per-subwarp, float4-vectorized,
// software-pipelined fused rectangular [64 cols x 128 rows] 3-Householder GDN kernel.
// - Zero cross-wave barriers (1 Wave64 per CTA, 32-lane half-wave register L2-norm).
// - 100% 128-bit float4 global loads for q, k0, k1, k2 and state_in/state_out.
// - 2x SMEM reuse of k/q across 2 columns per 16-lane sub-warp + 2x FMA ILP.
// - Software-pipelined prefetch of token (t+1) q/k into registers overlapped with token t compute.
// - 192 CTAs (3.4 waves/CU) for S=1, 768 CTAs for S=4; only 2 KiB SMEM.

__launch_bounds__(64)
static __global__ void gdn_wave64_multicol_kernel(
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
    const int col_blk = blockIdx.z;  // 0..7 (8 cols per CTA)
    const int tid = threadIdx.x;     // 0..63 (1 Wave64)

    const int half_id = tid >> 5;    // 0 or 1
    const int hlane = tid & 31;      // 0..31
    const int sub = tid >> 4;        // 0..3 (4 sub-warps of 16 lanes)
    const int lane_c = tid & 15;     // 0..15

    const int colA = col_blk * 8 + sub * 2;
    const int colB = colA + 1;

    const size_t head_st_base = ((size_t)seq * 24 + h) * (128 * 128);
    const size_t offA = head_st_base + (size_t)colA * 128;
    const size_t offB = head_st_base + (size_t)colB * 128;

    const float4* stA_in = reinterpret_cast<const float4*>(state_in + offA);
    const float4* stB_in = reinterpret_cast<const float4*>(state_in + offB);
    float4 sA0 = stA_in[lane_c];
    float4 sA1 = stA_in[lane_c + 16];
    float4 sB0 = stB_in[lane_c];
    float4 sB1 = stB_in[lane_c + 16];

    __shared__ float4 sm_qk[4][32]; // 2048 B: [0]=q, [1]=k0, [2]=k1, [3]=k2

    if (T > 0) {
        // Offsets for half_id=0 (q, k0) and half_id=1 (k1, k2)
        const int off_v0 = (half_id == 0) ? (h * 128) : (3072 + (24 + h) * 128);
        const int off_v1 = (half_id == 0) ? (3072 + h * 128) : (3072 + (48 + h) * 128);

        // Prefetch token 0's q, k0, k1, k2 (128-bit float4 coalesced)
        const float* base0 = mixed + ((size_t)seq * T) * 16896;
        float4 cur_v0 = reinterpret_cast<const float4*>(base0 + off_v0)[hlane];
        float4 cur_v1 = reinterpret_cast<const float4*>(base0 + off_v1)[hlane];

        for (int t = 0; t < T; ++t) {
            const size_t ts = (size_t)seq * T + t;
            const float* mixed_base = mixed + ts * 16896;

            // 1. In-register 32-lane half-wave L2-norm for v0 and v1 (zero SMEM reduction!)
            float ss0 = cur_v0.x * cur_v0.x + cur_v0.y * cur_v0.y + cur_v0.z * cur_v0.z + cur_v0.w * cur_v0.w;
            float ss1 = cur_v1.x * cur_v1.x + cur_v1.y * cur_v1.y + cur_v1.z * cur_v1.z + cur_v1.w * cur_v1.w;

            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16);
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);

            float inv0 = rsqrtf(ss0 + eps);
            float inv1 = rsqrtf(ss1 + eps);

            sm_qk[half_id * 2 + 0][hlane] = make_float4(
                cur_v0.x * inv0, cur_v0.y * inv0, cur_v0.z * inv0, cur_v0.w * inv0
            );
            sm_qk[half_id * 2 + 1][hlane] = make_float4(
                cur_v1.x * inv1, cur_v1.y * inv1, cur_v1.z * inv1, cur_v1.w * inv1
            );

            // Prefetch token (t + 1) q, k0, k1, k2 into registers while computing token t!
            float4 next_v0, next_v1;
            if (t + 1 < T) {
                const float* next_base = mixed_base + 16896;
                next_v0 = reinterpret_cast<const float4*>(next_base + off_v0)[hlane];
                next_v1 = reinterpret_cast<const float4*>(next_base + off_v1)[hlane];
            }

            // Broadcast g0 (computed once per 32-lane half-wave) and load uniform betas
            float g0 = 0.0f;
            if (hlane == 0) g0 = expf(g_in[ts * 24 + h]);
            g0 = __shfl_sync(0xffffffffu, g0, 0);

            const float b0 = beta_in[(ts * 3 + 0) * 24 + h];
            const float b1 = beta_in[(ts * 3 + 1) * 24 + h];
            const float b2 = beta_in[(ts * 3 + 2) * 24 + h];

            // Load v pairs for colA, colB (adjacent floats -> 64-bit float2 load)
            const float2 v0_ab = *reinterpret_cast<const float2*>(mixed_base + 12288 + (0 * 24 + h) * 64 + colA);
            const float2 v1_ab = *reinterpret_cast<const float2*>(mixed_base + 12288 + (1 * 24 + h) * 64 + colA);
            const float2 v2_ab = *reinterpret_cast<const float2*>(mixed_base + 12288 + (2 * 24 + h) * 64 + colA);

            __syncthreads();

            // --- Step 0 (with decay g0) ---
            {
                float4 k0 = sm_qk[1][lane_c];
                float4 k1 = sm_qk[1][lane_c + 16];

                float kvA = sA0.x * k0.x + sA0.y * k0.y + sA0.z * k0.z + sA0.w * k0.w
                          + sA1.x * k1.x + sA1.y * k1.y + sA1.z * k1.z + sA1.w * k1.w;
                float kvB = sB0.x * k0.x + sB0.y * k0.y + sB0.z * k0.z + sB0.w * k0.w
                          + sB1.x * k1.x + sB1.y * k1.y + sB1.z * k1.z + sB1.w * k1.w;

                kvA += __shfl_xor_sync(0xffffffffu, kvA, 8);
                kvB += __shfl_xor_sync(0xffffffffu, kvB, 8);
                kvA += __shfl_xor_sync(0xffffffffu, kvA, 4);
                kvB += __shfl_xor_sync(0xffffffffu, kvB, 4);
                kvA += __shfl_xor_sync(0xffffffffu, kvA, 2);
                kvB += __shfl_xor_sync(0xffffffffu, kvB, 2);
                kvA += __shfl_xor_sync(0xffffffffu, kvA, 1);
                kvB += __shfl_xor_sync(0xffffffffu, kvB, 1);

                float dA = (v0_ab.x - g0 * kvA) * b0;
                float dB = (v0_ab.y - g0 * kvB) * b0;

                sA0.x = fmaf(g0, sA0.x, k0.x * dA); sB0.x = fmaf(g0, sB0.x, k0.x * dB);
                sA0.y = fmaf(g0, sA0.y, k0.y * dA); sB0.y = fmaf(g0, sB0.y, k0.y * dB);
                sA0.z = fmaf(g0, sA0.z, k0.z * dA); sB0.z = fmaf(g0, sB0.z, k0.z * dB);
                sA0.w = fmaf(g0, sA0.w, k0.w * dA); sB0.w = fmaf(g0, sB0.w, k0.w * dB);
                sA1.x = fmaf(g0, sA1.x, k1.x * dA); sB1.x = fmaf(g0, sB1.x, k1.x * dB);
                sA1.y = fmaf(g0, sA1.y, k1.y * dA); sB1.y = fmaf(g0, sB1.y, k1.y * dB);
                sA1.z = fmaf(g0, sA1.z, k1.z * dA); sB1.z = fmaf(g0, sB1.z, k1.z * dB);
                sA1.w = fmaf(g0, sA1.w, k1.w * dA); sB1.w = fmaf(g0, sB1.w, k1.w * dB);
            }

            // --- Step 1 (g = 1.0f) ---
            {
                float4 k0 = sm_qk[2][lane_c];
                float4 k1 = sm_qk[2][lane_c + 16];

                float kvA = sA0.x * k0.x + sA0.y * k0.y + sA0.z * k0.z + sA0.w * k0.w
                          + sA1.x * k1.x + sA1.y * k1.y + sA1.z * k1.z + sA1.w * k1.w;
                float kvB = sB0.x * k0.x + sB0.y * k0.y + sB0.z * k0.z + sB0.w * k0.w
                          + sB1.x * k1.x + sB1.y * k1.y + sB1.z * k1.z + sB1.w * k1.w;

                kvA += __shfl_xor_sync(0xffffffffu, kvA, 8);
                kvB += __shfl_xor_sync(0xffffffffu, kvB, 8);
                kvA += __shfl_xor_sync(0xffffffffu, kvA, 4);
                kvB += __shfl_xor_sync(0xffffffffu, kvB, 4);
                kvA += __shfl_xor_sync(0xffffffffu, kvA, 2);
                kvB += __shfl_xor_sync(0xffffffffu, kvB, 2);
                kvA += __shfl_xor_sync(0xffffffffu, kvA, 1);
                kvB += __shfl_xor_sync(0xffffffffu, kvB, 1);

                float dA = (v1_ab.x - kvA) * b1;
                float dB = (v1_ab.y - kvB) * b1;

                sA0.x = fmaf(k0.x, dA, sA0.x); sB0.x = fmaf(k0.x, dB, sB0.x);
                sA0.y = fmaf(k0.y, dA, sA0.y); sB0.y = fmaf(k0.y, dB, sB0.y);
                sA0.z = fmaf(k0.z, dA, sA0.z); sB0.z = fmaf(k0.z, dB, sB0.z);
                sA0.w = fmaf(k0.w, dA, sA0.w); sB0.w = fmaf(k0.w, dB, sB0.w);
                sA1.x = fmaf(k1.x, dA, sA1.x); sB1.x = fmaf(k1.x, dB, sB1.x);
                sA1.y = fmaf(k1.y, dA, sA1.y); sB1.y = fmaf(k1.y, dB, sB1.y);
                sA1.z = fmaf(k1.z, dA, sA1.z); sB1.z = fmaf(k1.z, dB, sB1.z);
                sA1.w = fmaf(k1.w, dA, sA1.w); sB1.w = fmaf(k1.w, dB, sB1.w);
            }

            // --- Step 2 (g = 1.0f) + output q dot-product ---
            {
                float4 k0 = sm_qk[3][lane_c];
                float4 k1 = sm_qk[3][lane_c + 16];

                float kvA = sA0.x * k0.x + sA0.y * k0.y + sA0.z * k0.z + sA0.w * k0.w
                          + sA1.x * k1.x + sA1.y * k1.y + sA1.z * k1.z + sA1.w * k1.w;
                float kvB = sB0.x * k0.x + sB0.y * k0.y + sB0.z * k0.z + sB0.w * k0.w
                          + sB1.x * k1.x + sB1.y * k1.y + sB1.z * k1.z + sB1.w * k1.w;

                kvA += __shfl_xor_sync(0xffffffffu, kvA, 8);
                kvB += __shfl_xor_sync(0xffffffffu, kvB, 8);
                kvA += __shfl_xor_sync(0xffffffffu, kvA, 4);
                kvB += __shfl_xor_sync(0xffffffffu, kvB, 4);
                kvA += __shfl_xor_sync(0xffffffffu, kvA, 2);
                kvB += __shfl_xor_sync(0xffffffffu, kvB, 2);
                kvA += __shfl_xor_sync(0xffffffffu, kvA, 1);
                kvB += __shfl_xor_sync(0xffffffffu, kvB, 1);

                float dA = (v2_ab.x - kvA) * b2;
                float dB = (v2_ab.y - kvB) * b2;

                sA0.x = fmaf(k0.x, dA, sA0.x); sB0.x = fmaf(k0.x, dB, sB0.x);
                sA0.y = fmaf(k0.y, dA, sA0.y); sB0.y = fmaf(k0.y, dB, sB0.y);
                sA0.z = fmaf(k0.z, dA, sA0.z); sB0.z = fmaf(k0.z, dB, sB0.z);
                sA0.w = fmaf(k0.w, dA, sA0.w); sB0.w = fmaf(k0.w, dB, sB0.w);
                sA1.x = fmaf(k1.x, dA, sA1.x); sB1.x = fmaf(k1.x, dB, sB1.x);
                sA1.y = fmaf(k1.y, dA, sA1.y); sB1.y = fmaf(k1.y, dB, sB1.y);
                sA1.z = fmaf(k1.z, dA, sA1.z); sB1.z = fmaf(k1.z, dB, sB1.z);
                sA1.w = fmaf(k1.w, dA, sA1.w); sB1.w = fmaf(k1.w, dB, sB1.w);

                float4 q0 = sm_qk[0][lane_c];
                float4 q1 = sm_qk[0][lane_c + 16];

                float attnA = sA0.x * q0.x + sA0.y * q0.y + sA0.z * q0.z + sA0.w * q0.w
                            + sA1.x * q1.x + sA1.y * q1.y + sA1.z * q1.z + sA1.w * q1.w;
                float attnB = sB0.x * q0.x + sB0.y * q0.y + sB0.z * q0.z + sB0.w * q0.w
                            + sB1.x * q1.x + sB1.y * q1.y + sB1.z * q1.z + sB1.w * q1.w;

                attnA += __shfl_xor_sync(0xffffffffu, attnA, 8);
                attnB += __shfl_xor_sync(0xffffffffu, attnB, 8);
                attnA += __shfl_xor_sync(0xffffffffu, attnA, 4);
                attnB += __shfl_xor_sync(0xffffffffu, attnB, 4);
                attnA += __shfl_xor_sync(0xffffffffu, attnA, 2);
                attnB += __shfl_xor_sync(0xffffffffu, attnB, 2);
                attnA += __shfl_xor_sync(0xffffffffu, attnA, 1);
                attnB += __shfl_xor_sync(0xffffffffu, attnB, 1);

                if (lane_c == 0) {
                    *reinterpret_cast<float2*>(out_f32 + (ts * 24 + h) * 64 + colA) =
                        make_float2(attnA * scale, attnB * scale);
                }
            }

            if (t + 1 < T) {
                cur_v0 = next_v0;
                cur_v1 = next_v1;
                __syncthreads();
            }
        }
    }

    float4* stA_out = reinterpret_cast<float4*>(state_out + offA);
    float4* stB_out = reinterpret_cast<float4*>(state_out + offB);
    stA_out[lane_c] = sA0;
    stA_out[lane_c + 16] = sA1;
    stB_out[lane_c] = sB0;
    stB_out[lane_c + 16] = sB1;

    if (state_out != state_in) {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4* stA_z = reinterpret_cast<float4*>(state_out + offA + (size_t)64 * 128);
        float4* stB_z = reinterpret_cast<float4*>(state_out + offB + (size_t)64 * 128);
        stA_z[lane_c] = z4;
        stA_z[lane_c + 16] = z4;
        stB_z[lane_c] = z4;
        stB_z[lane_c + 16] = z4;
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
    gdn_wave64_multicol_kernel<<<dim3(24, S, 8), 64, 0, stream>>>(
        mixed, g_in, beta_in, state_in, out_f32, state_out, T, S, eps, scale
    );
}
