#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// Path A (T < 16): Single-Wave64 2-col-per-subwarp fused rectangular [64x128]
// 3-Householder GDN recurrence (proven champion on Cases 1, 2, 3).
// ============================================================================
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
    const int h = blockIdx.x;
    const int seq = blockIdx.y;
    const int col_blk = blockIdx.z;
    const int tid = threadIdx.x;

    const int half_id = tid >> 5;
    const int hlane = tid & 31;
    const int sub = tid >> 4;
    const int lane_c = tid & 15;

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

    __shared__ float4 sm_qk[4][32];

    if (T > 0) {
        const int off_v0 = (half_id == 0) ? (h * 128) : (3072 + (24 + h) * 128);
        const int off_v1 = (half_id == 0) ? (3072 + h * 128) : (3072 + (48 + h) * 128);

        const float* base0 = mixed + ((size_t)seq * T) * 16896;
        float4 cur_v0 = reinterpret_cast<const float4*>(base0 + off_v0)[hlane];
        float4 cur_v1 = reinterpret_cast<const float4*>(base0 + off_v1)[hlane];

        for (int t = 0; t < T; ++t) {
            const size_t ts = (size_t)seq * T + t;
            const float* mixed_base = mixed + ts * 16896;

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

            float4 next_v0, next_v1;
            if (t + 1 < T) {
                const float* next_base = mixed_base + 16896;
                next_v0 = reinterpret_cast<const float4*>(next_base + off_v0)[hlane];
                next_v1 = reinterpret_cast<const float4*>(next_base + off_v1)[hlane];
            }

            float g0 = 0.0f;
            if (hlane == 0) g0 = expf(g_in[ts * 24 + h]);
            g0 = __shfl_sync(0xffffffffu, g0, 0);

            const float b0 = beta_in[(ts * 3 + 0) * 24 + h];
            const float b1 = beta_in[(ts * 3 + 1) * 24 + h];
            const float b2 = beta_in[(ts * 3 + 2) * 24 + h];

            const float2 v0_ab = *reinterpret_cast<const float2*>(mixed_base + 12288 + (0 * 24 + h) * 64 + colA);
            const float2 v1_ab = *reinterpret_cast<const float2*>(mixed_base + 12288 + (1 * 24 + h) * 64 + colA);
            const float2 v2_ab = *reinterpret_cast<const float2*>(mixed_base + 12288 + (2 * 24 + h) * 64 + colA);

            __syncthreads();

            // Step 0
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

            // Step 1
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

            // Step 2 + output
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

// ============================================================================
// Path B (T >= 16): Zero-Shuffle Pure FP32 Chunked WY Representation (BT=8, M=24)
// - Kernel B1: Parallel WY prep over (h, chunk, seq) with 32-lane float4 L2-norm.
// - Kernel B2: Zero-shuffle 2D register-tiled FP32 GEMM chunk recurrence!
// ============================================================================
__launch_bounds__(256)
static __global__ void gdn_wy8_prep_kernel(
    const float* __restrict__ mixed,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    float* __restrict__ W_ws,
    float* __restrict__ K_tilde_ws,
    float* __restrict__ Q_tilde_ws,
    float* __restrict__ C_ws,
    float* __restrict__ U_ws,
    float* __restrict__ expG_ws,
    int T, int S, int num_chunks, float eps, float scale
) {
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    const int seq = blockIdx.z;
    const int tid = threadIdx.x;
    const int half_wave = tid >> 5; // 0..7 (8 half-waves of 32 lanes)
    const int hlane = tid & 31;     // 0..31
    const int wave_id = tid >> 6;   // 0..3
    const int lane = tid & 63;      // 0..63

    const int t0 = c * 8;
    const int len = (T - t0 < 8) ? (T - t0) : 8;
    const int M_valid = len * 3;
    const size_t chunk_flat = ((size_t)seq * num_chunks + c) * 24 + h;

    __shared__ float sm_k[24][128];   // 12288 B
    __shared__ float sm_q[8][128];    // 4096 B
    __shared__ float sm_L[24][24];    // 2304 B
    __shared__ float sm_G[8];         // 32 B
    __shared__ float sm_beta[24];     // 96 B
    // Total SMEM = 18,816 B

    if (tid < 8) {
        sm_G[tid] = (tid < len) ? g_in[((size_t)seq * T + t0 + tid) * 24 + h] : 0.0f;
    }
    if (tid < 24) {
        sm_beta[tid] = (tid < M_valid)
            ? beta_in[(((size_t)seq * T + t0) * 3 + tid) * 24 + h]
            : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc += sm_G[i];
            sm_G[i] = acc;
        }
        expG_ws[chunk_flat] = expf(sm_G[len - 1]);
    }

    // 1. L2-normalize 8 q + 24 k = 32 vectors using 8 half-waves of 32 lanes (4 iters, ZERO barriers!)
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int v = iter * 8 + half_wave; // 0..31
        float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool valid = false;
        if (v < 8) {
            if (v < len) {
                valid = true;
                const float* src = mixed + ((size_t)seq * T + t0 + v) * 16896 + h * 128;
                v4 = reinterpret_cast<const float4*>(src)[hlane];
            }
        } else {
            int m = v - 8;
            int t_loc = m / 3;
            int r = m - t_loc * 3;
            if (t_loc < len) {
                valid = true;
                const float* src = mixed + ((size_t)seq * T + t0 + t_loc) * 16896 + 3072 + (r * 24 + h) * 128;
                v4 = reinterpret_cast<const float4*>(src)[hlane];
            }
        }
        float ss = v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
        ss += __shfl_xor_sync(0xffffffffu, ss, 16);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        float inv = valid ? rsqrtf(ss + eps) : 0.0f;
        float4 n4 = make_float4(v4.x * inv, v4.y * inv, v4.z * inv, v4.w * inv);
        if (v < 8) {
            reinterpret_cast<float4*>(sm_q[v])[hlane] = n4;
        } else {
            reinterpret_cast<float4*>(sm_k[v - 8])[hlane] = n4;
        }
    }
    __syncthreads();

    // 2. Compute L[24][24], C_ws[8][24], and Q_tilde_ws[8][128]
    for (int idx = tid; idx < 24 * 24; idx += 256) {
        int m = idx / 24;
        int j = idx - m * 24;
        if (m == j) {
            sm_L[m][j] = 1.0f;
        } else if (m > j && m < M_valid) {
            const float4* km = reinterpret_cast<const float4*>(sm_k[m]);
            const float4* kj = reinterpret_cast<const float4*>(sm_k[j]);
            float dot = 0.0f;
            #pragma unroll 4
            for (int d = 0; d < 32; ++d) {
                float4 a4 = km[d];
                float4 b4 = kj[d];
                dot = fmaf(a4.x, b4.x, dot);
                dot = fmaf(a4.y, b4.y, dot);
                dot = fmaf(a4.z, b4.z, dot);
                dot = fmaf(a4.w, b4.w, dot);
            }
            sm_L[m][j] = dot * sm_beta[m] * expf(sm_G[m / 3] - sm_G[j / 3]);
        } else {
            sm_L[m][j] = 0.0f;
        }
    }

    float* C_dst = C_ws + chunk_flat * (8 * 24);
    if (tid < 8 * 24) {
        int t_loc = tid / 24;
        int j = tid - t_loc * 24;
        float val = 0.0f;
        if (t_loc < len && j <= t_loc * 3 + 2) {
            const float4* qt = reinterpret_cast<const float4*>(sm_q[t_loc]);
            const float4* kj = reinterpret_cast<const float4*>(sm_k[j]);
            float dot = 0.0f;
            #pragma unroll 4
            for (int d = 0; d < 32; ++d) {
                float4 a4 = qt[d];
                float4 b4 = kj[d];
                dot = fmaf(a4.x, b4.x, dot);
                dot = fmaf(a4.y, b4.y, dot);
                dot = fmaf(a4.z, b4.z, dot);
                dot = fmaf(a4.w, b4.w, dot);
            }
            val = dot * expf(sm_G[t_loc] - sm_G[j / 3]) * scale;
        }
        C_dst[tid] = val;
    }

    float4* Q_dst_v4 = reinterpret_cast<float4*>(Q_tilde_ws + chunk_flat * (8 * 128));
    {
        int t_loc = tid >> 5;
        int d4 = tid & 31;
        float sc = (t_loc < len) ? (expf(sm_G[t_loc]) * scale) : 0.0f;
        float4 qv = reinterpret_cast<const float4*>(sm_q[t_loc])[d4];
        Q_dst_v4[tid] = make_float4(qv.x * sc, qv.y * sc, qv.z * sc, qv.w * sc);
    }
    __syncthreads();

    // 3. Race-free in-place inversion of 24x24 unit lower-triangular L -> A = L^{-1}
    for (int m = 1; m < M_valid; ++m) {
        float acc = 0.0f;
        if (tid < m) {
            int j = tid;
            acc = -sm_L[m][j];
            for (int p = j + 1; p < m; ++p) {
                acc = fmaf(-sm_L[m][p], sm_L[p][j], acc);
            }
        }
        __syncthreads();
        if (tid < m) {
            sm_L[m][tid] = acc;
        }
        __syncthreads();
    }

    // 4. Write K_tilde_ws (float4) and transform sm_k -> W_rhs in-place (float4)
    const float G_last = sm_G[len - 1];
    float4* K_dst_v4 = reinterpret_cast<float4*>(K_tilde_ws + chunk_flat * (24 * 128));
    #pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        int idx4 = iter * 256 + tid; // 0..767
        int m = idx4 >> 5;           // 0..23
        int d4 = idx4 & 31;          // 0..31
        float4 kv = reinterpret_cast<const float4*>(sm_k[m])[d4];
        float g_m = sm_G[m / 3];
        float sc_k = (m < M_valid) ? expf(G_last - g_m) : 0.0f;
        float sc_w = (m < M_valid) ? (sm_beta[m] * expf(g_m)) : 0.0f;
        K_dst_v4[idx4] = make_float4(kv.x * sc_k, kv.y * sc_k, kv.z * sc_k, kv.w * sc_k);
        reinterpret_cast<float4*>(sm_k[m])[d4] = make_float4(kv.x * sc_w, kv.y * sc_w, kv.z * sc_w, kv.w * sc_w);
    }
    __syncthreads();

    // 5. Compute W_ws = A @ W_rhs ([24, 24] @ [24, 128] -> [24, 128], float4 vectorized!)
    float4* W_dst_v4 = reinterpret_cast<float4*>(W_ws + chunk_flat * (24 * 128));
    #pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        int idx4 = iter * 256 + tid;
        int m = idx4 >> 5;
        int d4 = idx4 & 31;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (m < M_valid) {
            for (int j = 0; j <= m; ++j) {
                float a_mj = sm_L[m][j];
                float4 wj = reinterpret_cast<const float4*>(sm_k[j])[d4];
                acc.x = fmaf(a_mj, wj.x, acc.x);
                acc.y = fmaf(a_mj, wj.y, acc.y);
                acc.z = fmaf(a_mj, wj.z, acc.z);
                acc.w = fmaf(a_mj, wj.w, acc.w);
            }
        }
        W_dst_v4[idx4] = acc;
    }

    // 6. Compute U_ws = A @ U_rhs ([24, 24] @ [24, 64] -> [24, 64])
    float* U_dst = U_ws + chunk_flat * (24 * 64);
    const int col = lane;
    for (int m = wave_id; m < 24; m += 4) {
        float acc = 0.0f;
        if (m < M_valid) {
            for (int j = 0; j <= m; ++j) {
                int t_j = j / 3;
                int r_j = j - t_j * 3;
                float v_j = mixed[((size_t)seq * T + t0 + t_j) * 16896 + 12288 + (r_j * 24 + h) * 64 + col];
                acc = fmaf(sm_L[m][j], sm_beta[j] * v_j, acc);
            }
        }
        U_dst[m * 64 + col] = acc;
    }
}

// Kernel B2: Zero-shuffle 2D register-tiled FP32 GEMM chunk recurrence!
__launch_bounds__(256)
static __global__ void gdn_wy8_gemm_recurrence_kernel(
    const float* __restrict__ W_ws,
    const float* __restrict__ K_tilde_ws,
    const float* __restrict__ Q_tilde_ws,
    const float* __restrict__ C_ws,
    const float* __restrict__ U_ws,
    const float* __restrict__ expG_ws,
    const float* __restrict__ state_in,
    float* __restrict__ out_f32,
    float* __restrict__ state_out,
    int T, int S, int num_chunks
) {
    const int h = blockIdx.x;
    const int seq = blockIdx.y;
    const int col_blk = blockIdx.z;
    const int col0 = col_blk * 16;
    const int tid = threadIdx.x;
    const int ty = tid >> 4; // 0..15
    const int tx = tid & 15; // 0..15 (column within 16-col slice)

    __shared__ float sm_S[128][16];    // 8192 B (zero bank conflicts for tx=0..15!)
    __shared__ float sm_mat[24][128];  // 12288 B
    __shared__ float sm_Delta[24][16]; // 1536 B
    __shared__ float sm_C[8][24];      // 768 B
    // Total SMEM = 22,784 B (<= 32 KiB)

    const size_t head_st_base = ((size_t)seq * 24 + h) * (128 * 128);

    // 1. Coalesced load of initial state_in into sm_S[d][cl]
    {
        const int cl = ty;
        const int lane_c = tx;
        const float4* st_v4 = reinterpret_cast<const float4*>(state_in + head_st_base + (size_t)(col0 + cl) * 128);
        float4 a0 = st_v4[lane_c];
        float4 a1 = st_v4[lane_c + 16];
        int d0 = lane_c * 4;
        sm_S[d0 + 0][cl] = a0.x;
        sm_S[d0 + 1][cl] = a0.y;
        sm_S[d0 + 2][cl] = a0.z;
        sm_S[d0 + 3][cl] = a0.w;
        int d1 = 64 + lane_c * 4;
        sm_S[d1 + 0][cl] = a1.x;
        sm_S[d1 + 1][cl] = a1.y;
        sm_S[d1 + 2][cl] = a1.z;
        sm_S[d1 + 3][cl] = a1.w;
    }
    __syncthreads();

    // Load thread's register slice of S: rows ty*4..+3 and 64+ty*4..+3 for column tx
    float4 s0 = make_float4(sm_S[ty * 4 + 0][tx], sm_S[ty * 4 + 1][tx], sm_S[ty * 4 + 2][tx], sm_S[ty * 4 + 3][tx]);
    float4 s1 = make_float4(sm_S[64 + ty * 4 + 0][tx], sm_S[64 + ty * 4 + 1][tx], sm_S[64 + ty * 4 + 2][tx], sm_S[64 + ty * 4 + 3][tx]);

    for (int c = 0; c < num_chunks; ++c) {
        const size_t chunk_flat = ((size_t)seq * num_chunks + c) * 24 + h;

        // --- Phase 1: Delta = U - W @ S ([24, 128] @ [128, 16]) — ZERO SHUFFLES! ---
        {
            const float4* w_src = reinterpret_cast<const float4*>(W_ws + chunk_flat * (24 * 128));
            float4* dst = reinterpret_cast<float4*>(&sm_mat[0][0]);
            dst[tid]       = w_src[tid];
            dst[tid + 256] = w_src[tid + 256];
            dst[tid + 512] = w_src[tid + 512];
        }
        __syncthreads();

        {
            const float4* w_row0 = reinterpret_cast<const float4*>(sm_mat[ty]);
            float acc0 = 0.0f;
            if (ty < 8) {
                const float4* w_row1 = reinterpret_cast<const float4*>(sm_mat[ty + 16]);
                float acc1 = 0.0f;
                #pragma unroll 4
                for (int d4 = 0; d4 < 32; ++d4) {
                    int d = d4 * 4;
                    float sv0 = sm_S[d + 0][tx];
                    float sv1 = sm_S[d + 1][tx];
                    float sv2 = sm_S[d + 2][tx];
                    float sv3 = sm_S[d + 3][tx];
                    float4 wa = w_row0[d4];
                    float4 wb = w_row1[d4];
                    acc0 = fmaf(wa.x, sv0, acc0); acc1 = fmaf(wb.x, sv0, acc1);
                    acc0 = fmaf(wa.y, sv1, acc0); acc1 = fmaf(wb.y, sv1, acc1);
                    acc0 = fmaf(wa.z, sv2, acc0); acc1 = fmaf(wb.z, sv2, acc1);
                    acc0 = fmaf(wa.w, sv3, acc0); acc1 = fmaf(wb.w, sv3, acc1);
                }
                const float* U_ptr = U_ws + chunk_flat * (24 * 64);
                sm_Delta[ty][tx]      = U_ptr[ty * 64 + col0 + tx] - acc0;
                sm_Delta[ty + 16][tx] = U_ptr[(ty + 16) * 64 + col0 + tx] - acc1;
            } else {
                #pragma unroll 4
                for (int d4 = 0; d4 < 32; ++d4) {
                    int d = d4 * 4;
                    float4 wa = w_row0[d4];
                    acc0 = fmaf(wa.x, sm_S[d + 0][tx], acc0);
                    acc0 = fmaf(wa.y, sm_S[d + 1][tx], acc0);
                    acc0 = fmaf(wa.z, sm_S[d + 2][tx], acc0);
                    acc0 = fmaf(wa.w, sm_S[d + 3][tx], acc0);
                }
                const float* U_ptr = U_ws + chunk_flat * (24 * 64);
                sm_Delta[ty][tx] = U_ptr[ty * 64 + col0 + tx] - acc0;
            }
        }
        __syncthreads();

        // --- Phase 2: O_chunk = Q_tilde @ S + C @ Delta ([8, 128]@[128, 16] + [8, 24]@[24, 16]) — ZERO SHUFFLES! ---
        {
            const float4* q_src = reinterpret_cast<const float4*>(Q_tilde_ws + chunk_flat * (8 * 128));
            float4* dst = reinterpret_cast<float4*>(&sm_mat[0][0]);
            dst[tid] = q_src[tid];
            if (tid < 8 * 24) {
                sm_C[tid / 24][tid % 24] = C_ws[chunk_flat * (8 * 24) + tid];
            }
        }
        __syncthreads();

        if (ty < 8) {
            int t_glob = c * 8 + ty;
            if (t_glob < T) {
                const float4* q_row = reinterpret_cast<const float4*>(sm_mat[ty]);
                float acc = 0.0f;
                #pragma unroll 4
                for (int d4 = 0; d4 < 32; ++d4) {
                    int d = d4 * 4;
                    float4 qv = q_row[d4];
                    acc = fmaf(qv.x, sm_S[d + 0][tx], acc);
                    acc = fmaf(qv.y, sm_S[d + 1][tx], acc);
                    acc = fmaf(qv.z, sm_S[d + 2][tx], acc);
                    acc = fmaf(qv.w, sm_S[d + 3][tx], acc);
                }
                int j_end = ty * 3 + 3;
                for (int j = 0; j < j_end; ++j) {
                    acc = fmaf(sm_C[ty][j], sm_Delta[j][tx], acc);
                }
                out_f32[(((size_t)seq * T + t_glob) * 24 + h) * 64 + col0 + tx] = acc;
            }
        }
        __syncthreads();

        // --- Phase 3: S = expG * S + K_tilde^T @ Delta ([128, 24] @ [24, 16]) — ZERO SHUFFLES! ---
        {
            const float4* k_src = reinterpret_cast<const float4*>(K_tilde_ws + chunk_flat * (24 * 128));
            float4* dst = reinterpret_cast<float4*>(&sm_mat[0][0]);
            dst[tid]       = k_src[tid];
            dst[tid + 256] = k_src[tid + 256];
            dst[tid + 512] = k_src[tid + 512];
        }
        __syncthreads();

        const float expG = expG_ws[chunk_flat];
        s0.x *= expG; s0.y *= expG; s0.z *= expG; s0.w *= expG;
        s1.x *= expG; s1.y *= expG; s1.z *= expG; s1.w *= expG;

        #pragma unroll 4
        for (int m = 0; m < 24; ++m) {
            float d_val = sm_Delta[m][tx];
            const float4* k_v4 = reinterpret_cast<const float4*>(sm_mat[m]);
            float4 k0 = k_v4[ty];
            float4 k1 = k_v4[ty + 16];
            s0.x = fmaf(k0.x, d_val, s0.x);
            s0.y = fmaf(k0.y, d_val, s0.y);
            s0.z = fmaf(k0.z, d_val, s0.z);
            s0.w = fmaf(k0.w, d_val, s0.w);
            s1.x = fmaf(k1.x, d_val, s1.x);
            s1.y = fmaf(k1.y, d_val, s1.y);
            s1.z = fmaf(k1.z, d_val, s1.z);
            s1.w = fmaf(k1.w, d_val, s1.w);
        }

        // Write updated S back to sm_S for next chunk (or final store)
        sm_S[ty * 4 + 0][tx] = s0.x;
        sm_S[ty * 4 + 1][tx] = s0.y;
        sm_S[ty * 4 + 2][tx] = s0.z;
        sm_S[ty * 4 + 3][tx] = s0.w;
        sm_S[64 + ty * 4 + 0][tx] = s1.x;
        sm_S[64 + ty * 4 + 1][tx] = s1.y;
        sm_S[64 + ty * 4 + 2][tx] = s1.z;
        sm_S[64 + ty * 4 + 3][tx] = s1.w;
        __syncthreads();
    }

    // 3. Coalesced store of final state_out (active cols 0..63 and zero cols 64..127)
    {
        const int cl = ty;
        const int lane_c = tx;
        const size_t col_st_off = head_st_base + (size_t)(col0 + cl) * 128;
        float4* st_out_v4 = reinterpret_cast<float4*>(state_out + col_st_off);
        int d0 = lane_c * 4;
        st_out_v4[lane_c] = make_float4(
            sm_S[d0 + 0][cl], sm_S[d0 + 1][cl],
            sm_S[d0 + 2][cl], sm_S[d0 + 3][cl]
        );
        int d1 = 64 + lane_c * 4;
        st_out_v4[lane_c + 16] = make_float4(
            sm_S[d1 + 0][cl], sm_S[d1 + 1][cl],
            sm_S[d1 + 2][cl], sm_S[d1 + 3][cl]
        );

        if (state_out != state_in) {
            float4* st_zero_v4 = reinterpret_cast<float4*>(state_out + col_st_off + (size_t)64 * 128);
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            st_zero_v4[lane_c] = z4;
            st_zero_v4[lane_c + 16] = z4;
        }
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
    const float scale = 1.0f / sqrtf(128.0f);

    if (T >= 16) {
        const int num_chunks = (T + 7) / 8;
        const size_t total_chunks = (size_t)S * num_chunks * 24;
        const size_t sz_W = total_chunks * (24 * 128) * sizeof(float);
        const size_t sz_K = total_chunks * (24 * 128) * sizeof(float);
        const size_t sz_Q = total_chunks * (8 * 128) * sizeof(float);
        const size_t sz_C = total_chunks * (8 * 24) * sizeof(float);
        const size_t sz_U = total_chunks * (24 * 64) * sizeof(float);
        const size_t sz_G = total_chunks * sizeof(float);
        const size_t needed = sz_W + sz_K + sz_Q + sz_C + sz_U + sz_G;

        if (needed <= workspace_bytes) {
            char* base = reinterpret_cast<char*>(workspace);
            float* W_ws       = reinterpret_cast<float*>(base); base += sz_W;
            float* K_tilde_ws = reinterpret_cast<float*>(base); base += sz_K;
            float* Q_tilde_ws = reinterpret_cast<float*>(base); base += sz_Q;
            float* C_ws       = reinterpret_cast<float*>(base); base += sz_C;
            float* U_ws       = reinterpret_cast<float*>(base); base += sz_U;
            float* expG_ws    = reinterpret_cast<float*>(base);

            gdn_wy8_prep_kernel<<<dim3(24, num_chunks, S), 256, 0, stream>>>(
                mixed, g_in, beta_in,
                W_ws, K_tilde_ws, Q_tilde_ws, C_ws, U_ws, expG_ws,
                T, S, num_chunks, eps, scale
            );
            gdn_wy8_gemm_recurrence_kernel<<<dim3(24, S, 4), 256, 0, stream>>>(
                W_ws, K_tilde_ws, Q_tilde_ws, C_ws, U_ws, expG_ws,
                state_in, out_f32, state_out,
                T, S, num_chunks
            );
            return;
        }
    }

    gdn_wave64_multicol_kernel<<<dim3(24, S, 8), 64, 0, stream>>>(
        mixed, g_in, beta_in, state_in, out_f32, state_out, T, S, eps, scale
    );
}
