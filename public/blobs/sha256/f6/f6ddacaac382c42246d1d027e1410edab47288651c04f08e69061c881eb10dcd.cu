#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// Path A (T < 16): Single-kernel fused rectangular [64 cols x 128 rows]
// 3-Householder GDN recurrence (zero workspace traffic).
// ============================================================================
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
    const int h = blockIdx.x;
    const int seq = blockIdx.y;
    const int col_blk = blockIdx.z;
    const int tid = threadIdx.x;

    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int col_local = tid >> 4;
    const int col = col_blk * 16 + col_local;
    const int lane_c = tid & 15;

    const size_t head_st_base = ((size_t)seq * 24 + h) * (128 * 128);
    const size_t col_st_off = head_st_base + (size_t)col * 128;

    const float4* st_in_v4 = reinterpret_cast<const float4*>(state_in + col_st_off);
    float4 s0 = st_in_v4[lane_c];
    float4 s1 = st_in_v4[lane_c + 16];

    __shared__ float sm_qk[4][128];
    __shared__ float sm_red[8];
    __shared__ float sm_v[3][16];
    __shared__ float sm_sc[4];

    for (int t = 0; t < T; ++t) {
        const size_t ts = (size_t)seq * T + t;
        const float* mixed_base = mixed + ts * 16896;

        const float* vec_src = (wave_id == 0)
            ? (mixed_base + h * 128)
            : (mixed_base + 3072 + ((wave_id - 1) * 24 + h) * 128);

        float a = vec_src[lane];
        float b = vec_src[lane + 64];
        float ss = a * a + b * b;

        ss += __shfl_xor_sync(0xffffffffu, ss, 16);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);

        if ((lane & 31) == 0) {
            sm_red[wave_id * 2 + (lane >> 5)] = ss;
        }

        if (tid < 48) {
            int r = tid >> 4;
            int c = tid & 15;
            sm_v[r][c] = mixed_base[12288 + (r * 24 + h) * 64 + col_blk * 16 + c];
        }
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

        // Step 0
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

        // Step 1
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

        // Step 2 + output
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

    float4* st_out_v4 = reinterpret_cast<float4*>(state_out + col_st_off);
    st_out_v4[lane_c] = s0;
    st_out_v4[lane_c + 16] = s1;

    float4* st_zero_v4 = reinterpret_cast<float4*>(state_out + col_st_off + (size_t)64 * 128);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    st_zero_v4[lane_c] = z4;
    st_zero_v4[lane_c + 16] = z4;
}

// ============================================================================
// Path B (T >= 16): Pure FP32 Chunked WY Representation (BT = 8, M = 24).
// Exact IEEE FP32 precision, zero FP16 quantization error, register-resident S.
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
    const int h = blockIdx.x;       // 0..23
    const int c = blockIdx.y;       // 0..num_chunks-1
    const int seq = blockIdx.z;     // 0..S-1
    const int tid = threadIdx.x;    // 0..255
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
    __shared__ float sm_red[8];       // 32 B
    // Total SMEM = 18,848 B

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

    // 1. L2-normalize 8 q vectors + 24 k vectors = 32 vectors (8 iters x 4 waves)
    for (int iter = 0; iter < 8; ++iter) {
        int v = iter * 4 + wave_id;
        float a = 0.0f, b = 0.0f;
        bool valid = false;
        if (v < 8) {
            if (v < len) {
                valid = true;
                const float* src = mixed + ((size_t)seq * T + t0 + v) * 16896 + h * 128;
                a = src[lane];
                b = src[lane + 64];
            }
        } else {
            int m = v - 8;
            int t_loc = m / 3;
            int r = m - t_loc * 3;
            if (t_loc < len) {
                valid = true;
                const float* src = mixed + ((size_t)seq * T + t0 + t_loc) * 16896 + 3072 + (r * 24 + h) * 128;
                a = src[lane];
                b = src[lane + 64];
            }
        }

        float ss = a * a + b * b;
        ss += __shfl_xor_sync(0xffffffffu, ss, 16);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        if ((lane & 31) == 0) {
            sm_red[wave_id * 2 + (lane >> 5)] = ss;
        }
        __syncthreads();

        float inv = valid ? rsqrtf(sm_red[wave_id * 2] + sm_red[wave_id * 2 + 1] + eps) : 0.0f;
        if (v < 8) {
            sm_q[v][lane] = a * inv;
            sm_q[v][lane + 64] = b * inv;
        } else {
            int m = v - 8;
            sm_k[m][lane] = a * inv;
            sm_k[m][lane + 64] = b * inv;
        }
        __syncthreads();
    }

    // 2. Compute L[24][24] (strictly lower-tri K @ K^T) and C_ws[8][24] (causal Q @ K^T)
    for (int idx = tid; idx < 24 * 24; idx += 256) {
        int m = idx / 24;
        int j = idx - m * 24;
        if (m == j) {
            sm_L[m][j] = 1.0f;
        } else if (m > j && m < M_valid) {
            const float4* km = reinterpret_cast<const float4*>(sm_k[m]);
            const float4* kj = reinterpret_cast<const float4*>(sm_k[j]);
            float dot = 0.0f;
            #pragma unroll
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
            #pragma unroll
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

    // Write Q_tilde_ws
    float* Q_dst = Q_tilde_ws + chunk_flat * (8 * 128);
    for (int idx = tid; idx < 8 * 128; idx += 256) {
        int t_loc = idx >> 7;
        int d = idx & 127;
        Q_dst[idx] = (t_loc < len) ? (sm_q[t_loc][d] * expf(sm_G[t_loc]) * scale) : 0.0f;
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

    // 4. Write K_tilde_ws and transform sm_k -> W_rhs in-place
    const float G_last = sm_G[len - 1];
    float* K_dst = K_tilde_ws + chunk_flat * (24 * 128);
    for (int idx = tid; idx < 24 * 128; idx += 256) {
        int m = idx >> 7;
        int d = idx & 127;
        float k_val = sm_k[m][d];
        float g_m = sm_G[m / 3];
        K_dst[idx] = (m < M_valid) ? (k_val * expf(G_last - g_m)) : 0.0f;
        sm_k[m][d] = (m < M_valid) ? (k_val * sm_beta[m] * expf(g_m)) : 0.0f;
    }
    __syncthreads();

    // 5. Compute W_ws = A @ W_rhs ([24, 24] @ [24, 128] -> [24, 128])
    float* W_dst = W_ws + chunk_flat * (24 * 128);
    for (int idx = tid; idx < 24 * 128; idx += 256) {
        int m = idx >> 7;
        int d = idx & 127;
        float acc = 0.0f;
        if (m < M_valid) {
            for (int j = 0; j <= m; ++j) {
                acc = fmaf(sm_L[m][j], sm_k[j][d], acc);
            }
        }
        W_dst[idx] = acc;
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

__launch_bounds__(256)
static __global__ void gdn_wy8_recurrence_kernel(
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
    const int col_local = tid >> 4; // 0..15
    const int lane_c = tid & 15;    // 0..15

    const size_t head_st_base = ((size_t)seq * 24 + h) * (128 * 128);
    const size_t col_st_off = head_st_base + (size_t)(col0 + col_local) * 128;

    const float4* st_in_v4 = reinterpret_cast<const float4*>(state_in + col_st_off);
    float4 s0 = st_in_v4[lane_c];
    float4 s1 = st_in_v4[lane_c + 16];

    __shared__ float sm_mat[24][128];   // 12288 B
    __shared__ float sm_Delta[24][16];  // 1536 B
    __shared__ float sm_C[8][24];       // 768 B
    // Total SMEM = 14,592 B

    for (int c = 0; c < num_chunks; ++c) {
        const size_t chunk_flat = ((size_t)seq * num_chunks + c) * 24 + h;

        // --- Phase 1: Delta = U - W @ S ---
        {
            const float4* w_src = reinterpret_cast<const float4*>(W_ws + chunk_flat * (24 * 128));
            float4* dst = reinterpret_cast<float4*>(&sm_mat[0][0]);
            dst[tid]       = w_src[tid];
            dst[tid + 256] = w_src[tid + 256];
            dst[tid + 512] = w_src[tid + 512];
        }
        __syncthreads();

        const float* U_ptr = U_ws + chunk_flat * (24 * 64);
        #pragma unroll 4
        for (int m = 0; m < 24; ++m) {
            const float4* w_v4 = reinterpret_cast<const float4*>(sm_mat[m]);
            float4 w0 = w_v4[lane_c];
            float4 w1 = w_v4[lane_c + 16];
            float dot = s0.x * w0.x + s0.y * w0.y + s0.z * w0.z + s0.w * w0.w
                      + s1.x * w1.x + s1.y * w1.y + s1.z * w1.z + s1.w * w1.w;
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            if (lane_c == 0) {
                sm_Delta[m][col_local] = U_ptr[m * 64 + col0 + col_local] - dot;
            }
        }
        __syncthreads();

        // --- Phase 2: O_chunk = Q_tilde @ S + C @ Delta ---
        {
            const float4* q_src = reinterpret_cast<const float4*>(Q_tilde_ws + chunk_flat * (8 * 128));
            float4* dst = reinterpret_cast<float4*>(&sm_mat[0][0]);
            dst[tid] = q_src[tid]; // 256 float4 = 1024 floats = 8*128
            if (tid < 8 * 24) {
                sm_C[tid / 24][tid % 24] = C_ws[chunk_flat * (8 * 24) + tid];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int t_loc = 0; t_loc < 8; ++t_loc) {
            int t_glob = c * 8 + t_loc;
            if (t_glob < T) {
                const float4* q_v4 = reinterpret_cast<const float4*>(sm_mat[t_loc]);
                float4 q0 = q_v4[lane_c];
                float4 q1 = q_v4[lane_c + 16];
                float qs = s0.x * q0.x + s0.y * q0.y + s0.z * q0.z + s0.w * q0.w
                         + s1.x * q1.x + s1.y * q1.y + s1.z * q1.z + s1.w * q1.w;
                qs += __shfl_xor_sync(0xffffffffu, qs, 8);
                qs += __shfl_xor_sync(0xffffffffu, qs, 4);
                qs += __shfl_xor_sync(0xffffffffu, qs, 2);
                qs += __shfl_xor_sync(0xffffffffu, qs, 1);
                if (lane_c == 0) {
                    float acc = qs;
                    int j_end = t_loc * 3 + 3;
                    for (int j = 0; j < j_end; ++j) {
                        acc = fmaf(sm_C[t_loc][j], sm_Delta[j][col_local], acc);
                    }
                    out_f32[(((size_t)seq * T + t_glob) * 24 + h) * 64 + col0 + col_local] = acc;
                }
            }
        }
        __syncthreads();

        // --- Phase 3: S = expG * S + K_tilde^T @ Delta ---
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
            float d_val = sm_Delta[m][col_local];
            const float4* k_v4 = reinterpret_cast<const float4*>(sm_mat[m]);
            float4 k0 = k_v4[lane_c];
            float4 k1 = k_v4[lane_c + 16];
            s0.x = fmaf(k0.x, d_val, s0.x);
            s0.y = fmaf(k0.y, d_val, s0.y);
            s0.z = fmaf(k0.z, d_val, s0.z);
            s0.w = fmaf(k0.w, d_val, s0.w);
            s1.x = fmaf(k1.x, d_val, s1.x);
            s1.y = fmaf(k1.y, d_val, s1.y);
            s1.z = fmaf(k1.z, d_val, s1.z);
            s1.w = fmaf(k1.w, d_val, s1.w);
        }

        if (c + 1 < num_chunks) {
            __syncthreads();
        }
    }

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
            gdn_wy8_recurrence_kernel<<<dim3(24, S, 4), 256, 0, stream>>>(
                W_ws, K_tilde_ws, Q_tilde_ws, C_ws, U_ws, expG_ws,
                state_in, out_f32, state_out,
                T, S, num_chunks
            );
            return;
        }
    }

    gdn_fused_rect_kernel<<<dim3(24, S, 4), 256, 0, stream>>>(
        mixed, g_in, beta_in, state_in, out_f32, state_out, T, S, eps, scale
    );
}
