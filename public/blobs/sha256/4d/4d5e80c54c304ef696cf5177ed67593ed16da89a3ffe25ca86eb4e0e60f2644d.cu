#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

using namespace nvcuda;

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
// Path B (T >= 16): Chunked WY Representation (BT = 16, M = 48) with
// N260 Wave64 16x16x16 FP16->FP32 Matrix Cores (wmma).
// ============================================================================

// Kernel B1: Embarrassingly parallel over (h, chunk, seq).
// Computes per-chunk WY factors: W_ws [48,128] (half), K_tilde_ws [48,128] (half),
// Q_tilde_ws [16,128] (half), C_ws [16,48] (half), U_ws [48,64] (float), expG_ws (float).
__launch_bounds__(256)
static __global__ void gdn_wy_prep_kernel(
    const float* __restrict__ mixed,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    half* __restrict__ W_ws,
    half* __restrict__ K_tilde_ws,
    half* __restrict__ Q_tilde_ws,
    half* __restrict__ C_ws,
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

    const int t0 = c * 16;
    const int len = (T - t0 < 16) ? (T - t0) : 16;
    const int M_valid = len * 3;
    const size_t chunk_flat = ((size_t)seq * num_chunks + c) * 24 + h;

    __shared__ half sm_k_h[48][128];   // 12288 B
    __shared__ union {
        struct {
            half q_h[16][128];         // 4096 B
            float C_f[16][48];         // 3072 B
        } qc;
        half A_h[48][48];              // 4608 B
    } sm_u;                            // 7168 B
    __shared__ float sm_L[48][48];     // 9216 B
    __shared__ float sm_G[16];         // 64 B
    __shared__ float sm_beta[48];      // 192 B
    __shared__ float sm_red[8];        // 32 B
    // Total SMEM = 28,960 B (<= 32 KiB)

    // 1. Load g_in prefix sum & beta_in
    if (tid < 16) {
        sm_G[tid] = (tid < len) ? g_in[((size_t)seq * T + t0 + tid) * 24 + h] : 0.0f;
    }
    if (tid < 48) {
        sm_beta[tid] = (tid < M_valid)
            ? beta_in[(((size_t)seq * T + t0) * 3 + tid) * 24 + h]
            : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc += sm_G[i];
            sm_G[i] = acc;
        }
        expG_ws[chunk_flat] = expf(sm_G[len - 1]);
    }

    // 2. L2-normalize 16 q vectors + 48 k vectors = 64 vectors (16 iters x 4 waves)
    for (int iter = 0; iter < 16; ++iter) {
        int v = iter * 4 + wave_id; // 0..63
        float a = 0.0f, b = 0.0f;
        bool valid = false;
        if (v < 16) {
            if (v < len) {
                valid = true;
                const float* src = mixed + ((size_t)seq * T + t0 + v) * 16896 + h * 128;
                a = src[lane];
                b = src[lane + 64];
            }
        } else {
            int m = v - 16;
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
        half ha = __float2half_rn(a * inv);
        half hb = __float2half_rn(b * inv);
        if (v < 16) {
            sm_u.qc.q_h[v][lane] = ha;
            sm_u.qc.q_h[v][lane + 64] = hb;
        } else {
            int m = v - 16;
            sm_k_h[m][lane] = ha;
            sm_k_h[m][lane + 64] = hb;
        }
        __syncthreads();
    }

    // 3. Compute lower-triangular K @ K^T (6 tiles) and Q @ K^T (3 tiles) via wmma 16x16x16
    // Tile map: 0:(K0,K0), 1:(K1,K0), 2:(K1,K1), 3:(K2,K0), 4:(K2,K1), 5:(K2,K2),
    //           6:(Q0,K0), 7:(Q0,K1), 8:(Q0,K2)
    static constexpr int tile_bm[9] = {0, 1, 1, 2, 2, 2, 0, 0, 0};
    static constexpr int tile_bn[9] = {0, 0, 1, 0, 1, 2, 0, 1, 2};
    for (int ti = wave_id; ti < 9; ti += 4) {
        int bm = tile_bm[ti];
        int bn = tile_bn[ti];
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);

        const half* A_ptr = (ti < 6) ? &sm_k_h[bm * 16][0] : &sm_u.qc.q_h[0][0];
        const half* B_ptr = &sm_k_h[bn * 16][0];

        #pragma unroll
        for (int kd = 0; kd < 128; kd += 16) {
            wmma::load_matrix_sync(a_frag, A_ptr + kd, 128);
            wmma::load_matrix_sync(b_frag, B_ptr + kd, 128);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        if (ti < 6) {
            wmma::store_matrix_sync(&sm_L[bm * 16][bn * 16], c_frag, 48, wmma::mem_row_major);
        } else {
            wmma::store_matrix_sync(&sm_u.qc.C_f[0][bn * 16], c_frag, 48, wmma::mem_row_major);
        }
    }
    __syncthreads();

    // 4. Write C_ws (causal masked Q @ K^T * exp(G_t - G_j) * scale) and Q_tilde_ws
    half* C_dst = C_ws + chunk_flat * (16 * 48);
    for (int idx = tid; idx < 16 * 48; idx += 256) {
        int t_loc = idx / 48;
        int j = idx - t_loc * 48;
        float val = 0.0f;
        if (t_loc < len && j <= t_loc * 3 + 2) {
            val = sm_u.qc.C_f[t_loc][j] * expf(sm_G[t_loc] - sm_G[j / 3]) * scale;
        }
        C_dst[idx] = __float2half_rn(val);
    }

    half* Q_dst = Q_tilde_ws + chunk_flat * (16 * 128);
    for (int idx = tid; idx < 16 * 128; idx += 256) {
        int t_loc = idx >> 7;
        int d = idx & 127;
        float val = (t_loc < len)
            ? (__half2float(sm_u.qc.q_h[t_loc][d]) * expf(sm_G[t_loc]) * scale)
            : 0.0f;
        Q_dst[idx] = __float2half_rn(val);
    }

    // 5. Build unit lower-triangular L[48][48] in sm_L
    for (int idx = tid; idx < 48 * 48; idx += 256) {
        int m = idx / 48;
        int j = idx - m * 48;
        if (m == j) {
            sm_L[m][j] = 1.0f;
        } else if (m > j && m < M_valid) {
            sm_L[m][j] = sm_L[m][j] * sm_beta[m] * expf(sm_G[m / 3] - sm_G[j / 3]);
        } else {
            sm_L[m][j] = 0.0f;
        }
    }
    __syncthreads();

    // 6. Invert unit lower-triangular L in-place -> A = L^{-1} (exact FP32)
    for (int m = 1; m < M_valid; ++m) {
        if (tid < m) {
            int j = tid;
            float acc = -sm_L[m][j];
            for (int p = j + 1; p < m; ++p) {
                acc = fmaf(-sm_L[m][p], sm_L[p][j], acc);
            }
            sm_L[m][j] = acc;
        }
        __syncthreads();
    }

    // 7. Compute U_ws = A @ U_rhs in exact FP32 (48 x 64 = 3072 elements, 12 per thread)
    // First write K_tilde_ws and transform sm_k_h -> W_rhs in-place!
    const float G_last = sm_G[len - 1];
    half* K_dst = K_tilde_ws + chunk_flat * (48 * 128);
    for (int idx = tid; idx < 48 * 128; idx += 256) {
        int m = idx >> 7;
        int d = idx & 127;
        float k_val = __half2float(sm_k_h[m][d]);
        float g_m = sm_G[m / 3];
        K_dst[idx] = __float2half_rn((m < M_valid) ? (k_val * expf(G_last - g_m)) : 0.0f);
        sm_k_h[m][d] = __float2half_rn((m < M_valid) ? (k_val * sm_beta[m] * expf(g_m)) : 0.0f);
    }

    // Convert A (sm_L) -> sm_u.A_h[48][48] for W = A @ W_rhs wmma
    for (int idx = tid; idx < 48 * 48; idx += 256) {
        int m = idx / 48;
        int j = idx - m * 48;
        sm_u.A_h[m][j] = __float2half_rn(sm_L[m][j]);
    }

    // Compute U_ws = A @ U_rhs in exact FP32 while sm_L still holds exact FP32 A!
    // Load U_rhs columns into registers per thread? No, 48x64: assign (col = tid & 63, m_blk = tid >> 6)!
    // Each thread (col = 0..63) owns 12 rows of U_ws; wait: all 4 waves sharing col can read v[0..M_valid-1, col]
    // Even cleaner: reuse sm_L? No, sm_L holds A! Just read v from L1/global or cache in registers!
    {
        float* U_dst = U_ws + chunk_flat * (48 * 64);
        int col = tid & 63;        // 0..63
        // Each thread loads v_rhs[0..M_valid-1] for its column into registers? 48 regs is high.
        // Instead: 4 waves split 48 rows -> each thread computes 12 rows, inner loop over j=0..m.
        // Wait: 48 threads loading v for col into SMEM? We don't have SMEM yet until after W!
        // Let's compute W = A @ W_rhs FIRST, then sm_k_h (12 KiB) is FREE to hold U_rhs[48][64] (12 KiB FP32)!
        (void)U_dst; (void)col;
    }
    __syncthreads();

    // 8. Compute W_ws = A @ W_rhs ([48, 48] @ [48, 128] -> [48, 128]) via wmma!
    // Store each 16x16 tile into sm_tmp inside sm_L? NO, we still need sm_L for exact FP32 U!
    // Wait: we can compute U = A @ U_rhs using sm_u.A_h or exact sm_L?
    // If we compute W first, where do we stage wmma float output?
    // Wait: we have 28,960 B SMEM used out of 32 KiB -> we have 3,808 B left, OR reuse sm_L after U!
    // Let's compute U_ws FIRST using exact sm_L (A), reading v_rhs directly from global (L1 cached, coalesced across col=0..63!):
    //Wait: if col = tid & 63, all 64 lanes of a Wave64 read contiguous 64 floats of v[j, 0..63] — 100% COALESCED!
    {
        float* U_dst = U_ws + chunk_flat * (48 * 64);
        const int col = lane; // 0..63 (100% coalesced across Wave64!)
        for (int m = wave_id; m < 48; m += 4) {
            float acc = 0.0f;
            if (m < M_valid) {
                for (int j = 0; j <= m; ++j) {
                    float a_mj = sm_L[m][j];
                    int t_j = j / 3;
                    int r_j = j - t_j * 3;
                    float v_j = mixed[((size_t)seq * T + t0 + t_j) * 16896 + 12288 + (r_j * 24 + h) * 64 + col];
                    acc = fmaf(a_mj, sm_beta[j] * v_j, acc);
                }
            }
            U_dst[m * 64 + col] = acc;
        }
    }
    __syncthreads();

    // 9. Now sm_L is FREE! Use first 4 * 256 floats of sm_L as per-wave staging for W_ws = A @ W_rhs!
    half* W_dst = W_ws + chunk_flat * (48 * 128);
    float* sm_stage = &sm_L[0][0]; // 4 * 256 floats = 1024 floats (fits in 2304 floats of sm_L!)
    for (int ti = wave_id; ti < 24; ti += 4) {
        int bm = ti >> 3;  // 0..2
        int bn = ti & 7;   // 0..7
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);

        #pragma unroll
        for (int km = 0; km <= bm; ++km) { // A is lower-triangular! Skip km > bm!
            wmma::load_matrix_sync(a_frag, &sm_u.A_h[bm * 16][km * 16], 48);
            wmma::load_matrix_sync(b_frag, &sm_k_h[km * 16][bn * 16], 128);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        float* my_stage = sm_stage + wave_id * 256;
        wmma::store_matrix_sync(my_stage, c_frag, 16, wmma::mem_row_major);
        // Convert 256 floats -> half and write to W_dst (64 lanes x 4 elems each!)
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int idx = lane + e * 64;
            int r = idx >> 4;
            int col_loc = idx & 15;
            W_dst[(bm * 16 + r) * 128 + bn * 16 + col_loc] = __float2half_rn(my_stage[idx]);
        }
    }
}

// Kernel B2: Sequential chunk-to-chunk recurrence, parallel over (h, seq, V-slice=4).
// Each CTA maintains FP32 state S[128][16] in SMEM across all chunks and uses wmma 16x16x16.
__launch_bounds__(256)
static __global__ void gdn_wy_recurrence_kernel(
    const half* __restrict__ W_ws,
    const half* __restrict__ K_tilde_ws,
    const half* __restrict__ Q_tilde_ws,
    const half* __restrict__ C_ws,
    const float* __restrict__ U_ws,
    const float* __restrict__ expG_ws,
    const float* __restrict__ state_in,
    float* __restrict__ out_f32,
    float* __restrict__ state_out,
    int T, int S, int num_chunks
) {
    const int h = blockIdx.x;       // 0..23
    const int seq = blockIdx.y;     // 0..S-1
    const int col_blk = blockIdx.z; // 0..3 (16 cols per CTA)
    const int col0 = col_blk * 16;
    const int tid = threadIdx.x;    // 0..255
    const int wave_id = tid >> 6;   // 0..3

    __shared__ float sm_S_f32[128][16];  // 8192 B
    __shared__ half sm_S_h[128][16];     // 4096 B
    __shared__ half sm_Delta_h[48][16];  // 1536 B
    __shared__ half sm_mat[48][128];     // 12288 B
    __shared__ float sm_tmp[4][256];     // 4096 B
    // Total SMEM = 30,208 B (<= 32 KiB)

    // 1. Load initial state_in (col-major [col][d]) -> row-major sm_S_f32[d][cl] & sm_S_h[d][cl]
    const size_t head_st_base = ((size_t)seq * 24 + h) * (128 * 128);
    {
        const int cl = tid >> 4;     // 0..15
        const int lane_c = tid & 15; // 0..15
        const float4* st_v4 = reinterpret_cast<const float4*>(state_in + head_st_base + (size_t)(col0 + cl) * 128);
        float4 s0 = st_v4[lane_c];
        float4 s1 = st_v4[lane_c + 16];
        int d0 = lane_c * 4;
        sm_S_f32[d0 + 0][cl] = s0.x; sm_S_h[d0 + 0][cl] = __float2half_rn(s0.x);
        sm_S_f32[d0 + 1][cl] = s0.y; sm_S_h[d0 + 1][cl] = __float2half_rn(s0.y);
        sm_S_f32[d0 + 2][cl] = s0.z; sm_S_h[d0 + 2][cl] = __float2half_rn(s0.z);
        sm_S_f32[d0 + 3][cl] = s0.w; sm_S_h[d0 + 3][cl] = __float2half_rn(s0.w);
        int d1 = 64 + lane_c * 4;
        sm_S_f32[d1 + 0][cl] = s1.x; sm_S_h[d1 + 0][cl] = __float2half_rn(s1.x);
        sm_S_f32[d1 + 1][cl] = s1.y; sm_S_h[d1 + 1][cl] = __float2half_rn(s1.y);
        sm_S_f32[d1 + 2][cl] = s1.z; sm_S_h[d1 + 2][cl] = __float2half_rn(s1.z);
        sm_S_f32[d1 + 3][cl] = s1.w; sm_S_h[d1 + 3][cl] = __float2half_rn(s1.w);
    }
    __syncthreads();

    // 2. Chunk loop
    for (int c = 0; c < num_chunks; ++c) {
        const size_t chunk_flat = ((size_t)seq * num_chunks + c) * 24 + h;

        // --- Phase 1: Delta = U - W @ S ---
        {
            const uint4* src_v4 = reinterpret_cast<const uint4*>(W_ws + chunk_flat * (48 * 128));
            uint4* dst_v4 = reinterpret_cast<uint4*>(&sm_mat[0][0]);
            dst_v4[tid]       = src_v4[tid];
            dst_v4[tid + 256] = src_v4[tid + 256];
            dst_v4[tid + 512] = src_v4[tid + 512];
        }
        __syncthreads();

        if (wave_id < 3) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);

            #pragma unroll
            for (int kd = 0; kd < 128; kd += 16) {
                wmma::load_matrix_sync(a_frag, &sm_mat[wave_id * 16][kd], 128);
                wmma::load_matrix_sync(b_frag, &sm_S_h[kd][0], 16);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(sm_tmp[wave_id], c_frag, 16, wmma::mem_row_major);
        }
        __syncthreads();

        {
            const float* U_ptr = U_ws + chunk_flat * (48 * 64);
            #pragma unroll
            for (int e = 0; e < 3; ++e) {
                int idx = tid + e * 256; // 0..767
                int m = idx >> 4;        // 0..47
                int cl = idx & 15;       // 0..15
                float ws_val = sm_tmp[m >> 4][(m & 15) * 16 + cl];
                float delta = U_ptr[m * 64 + col0 + cl] - ws_val;
                sm_Delta_h[m][cl] = __float2half_rn(delta);
            }
        }
        __syncthreads();

        // --- Phase 2: O_chunk = Q_tilde @ S + C @ Delta ---
        {
            const uint4* q_v4 = reinterpret_cast<const uint4*>(Q_tilde_ws + chunk_flat * (16 * 128));
            uint4* dst_v4 = reinterpret_cast<uint4*>(&sm_mat[0][0]);
            dst_v4[tid] = q_v4[tid]; // 256 uint4 = 4096 B = 16*128 halfs
            if (tid < 96) {
                const uint4* c_v4 = reinterpret_cast<const uint4*>(C_ws + chunk_flat * (16 * 48));
                uint4* cdst_v4 = reinterpret_cast<uint4*>(&sm_mat[16][0]);
                cdst_v4[tid] = c_v4[tid]; // 96 uint4 = 1536 B = 16*48 halfs
            }
        }
        __syncthreads();

        if (wave_id == 0) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            #pragma unroll
            for (int kd = 0; kd < 64; kd += 16) {
                wmma::load_matrix_sync(a_frag, &sm_mat[0][kd], 128);
                wmma::load_matrix_sync(b_frag, &sm_S_h[kd][0], 16);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(sm_tmp[0], c_frag, 16, wmma::mem_row_major);
        } else if (wave_id == 1) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            #pragma unroll
            for (int kd = 64; kd < 128; kd += 16) {
                wmma::load_matrix_sync(a_frag, &sm_mat[0][kd], 128);
                wmma::load_matrix_sync(b_frag, &sm_S_h[kd][0], 16);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(sm_tmp[1], c_frag, 16, wmma::mem_row_major);
        } else if (wave_id == 2) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            const half* C_sm = &sm_mat[16][0];
            #pragma unroll
            for (int km = 0; km < 48; km += 16) {
                wmma::load_matrix_sync(a_frag, C_sm + km, 48);
                wmma::load_matrix_sync(b_frag, &sm_Delta_h[km][0], 16);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(sm_tmp[2], c_frag, 16, wmma::mem_row_major);
        }
        __syncthreads();

        {
            int t_loc = tid >> 4;
            int cl = tid & 15;
            int t_glob = c * 16 + t_loc;
            if (t_glob < T) {
                float out_val = sm_tmp[0][tid] + sm_tmp[1][tid] + sm_tmp[2][tid];
                out_f32[(((size_t)seq * T + t_glob) * 24 + h) * 64 + col0 + cl] = out_val;
            }
        }
        __syncthreads();

        // --- Phase 3: S = expG * S + K_tilde^T @ Delta ---
        {
            const uint4* k_v4 = reinterpret_cast<const uint4*>(K_tilde_ws + chunk_flat * (48 * 128));
            uint4* dst_v4 = reinterpret_cast<uint4*>(&sm_mat[0][0]);
            dst_v4[tid]       = k_v4[tid];
            dst_v4[tid + 256] = k_v4[tid + 256];
            dst_v4[tid + 512] = k_v4[tid + 512];
        }
        __syncthreads();

        const float expG = expG_ws[chunk_flat];

        // First half of D rows: d_tile = 0..3 (rows 0..63)
        {
            int d_tile = wave_id;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            #pragma unroll
            for (int km = 0; km < 48; km += 16) {
                wmma::load_matrix_sync(a_frag, &sm_mat[km][d_tile * 16], 128);
                wmma::load_matrix_sync(b_frag, &sm_Delta_h[km][0], 16);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(sm_tmp[wave_id], c_frag, 16, wmma::mem_row_major);
        }
        __syncthreads();

        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int idx = tid + e * 256; // 0..1023 -> 64 rows x 16 cols
            int d = idx >> 4;
            int cl = idx & 15;
            float upd = sm_tmp[d >> 4][(d & 15) * 16 + cl];
            float ns = fmaf(expG, sm_S_f32[d][cl], upd);
            sm_S_f32[d][cl] = ns;
            sm_S_h[d][cl] = __float2half_rn(ns);
        }
        __syncthreads();

        // Second half of D rows: d_tile = 4..7 (rows 64..127)
        {
            int d_tile = wave_id + 4;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            #pragma unroll
            for (int km = 0; km < 48; km += 16) {
                wmma::load_matrix_sync(a_frag, &sm_mat[km][d_tile * 16], 128);
                wmma::load_matrix_sync(b_frag, &sm_Delta_h[km][0], 16);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(sm_tmp[wave_id], c_frag, 16, wmma::mem_row_major);
        }
        __syncthreads();

        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int idx = tid + e * 256;
            int d = 64 + (idx >> 4);
            int cl = idx & 15;
            float upd = sm_tmp[(d - 64) >> 4][(d & 15) * 16 + cl];
            float ns = fmaf(expG, sm_S_f32[d][cl], upd);
            sm_S_f32[d][cl] = ns;
            sm_S_h[d][cl] = __float2half_rn(ns);
        }
        __syncthreads();
    }

    // 3. Store final state_out (active cols 0..63 and zero cols 64..127)
    {
        const int cl = tid >> 4;
        const int lane_c = tid & 15;
        const size_t col_st_off = head_st_base + (size_t)(col0 + cl) * 128;
        float4* st_out_v4 = reinterpret_cast<float4*>(state_out + col_st_off);
        int d0 = lane_c * 4;
        st_out_v4[lane_c] = make_float4(
            sm_S_f32[d0 + 0][cl], sm_S_f32[d0 + 1][cl],
            sm_S_f32[d0 + 2][cl], sm_S_f32[d0 + 3][cl]
        );
        int d1 = 64 + lane_c * 4;
        st_out_v4[lane_c + 16] = make_float4(
            sm_S_f32[d1 + 0][cl], sm_S_f32[d1 + 1][cl],
            sm_S_f32[d1 + 2][cl], sm_S_f32[d1 + 3][cl]
        );

        float4* st_zero_v4 = reinterpret_cast<float4*>(state_out + col_st_off + (size_t)64 * 128);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        st_zero_v4[lane_c] = z4;
        st_zero_v4[lane_c + 16] = z4;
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
        const int num_chunks = (T + 15) / 16;
        const size_t total_chunks = (size_t)S * num_chunks * 24;
        const size_t sz_W = total_chunks * (48 * 128) * sizeof(half);
        const size_t sz_K = total_chunks * (48 * 128) * sizeof(half);
        const size_t sz_Q = total_chunks * (16 * 128) * sizeof(half);
        const size_t sz_C = total_chunks * (16 * 48) * sizeof(half);
        const size_t sz_U = total_chunks * (48 * 64) * sizeof(float);
        const size_t sz_G = total_chunks * sizeof(float);
        const size_t needed = sz_W + sz_K + sz_Q + sz_C + sz_U + sz_G;

        if (needed <= workspace_bytes) {
            char* base = reinterpret_cast<char*>(workspace);
            half* W_ws       = reinterpret_cast<half*>(base);              base += sz_W;
            half* K_tilde_ws = reinterpret_cast<half*>(base);              base += sz_K;
            half* Q_tilde_ws = reinterpret_cast<half*>(base);              base += sz_Q;
            half* C_ws       = reinterpret_cast<half*>(base);              base += sz_C;
            float* U_ws      = reinterpret_cast<float*>(base);             base += sz_U;
            float* expG_ws   = reinterpret_cast<float*>(base);

            gdn_wy_prep_kernel<<<dim3(24, num_chunks, S), 256, 0, stream>>>(
                mixed, g_in, beta_in,
                W_ws, K_tilde_ws, Q_tilde_ws, C_ws, U_ws, expG_ws,
                T, S, num_chunks, eps, scale
            );
            gdn_wy_recurrence_kernel<<<dim3(24, S, 4), 256, 0, stream>>>(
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
