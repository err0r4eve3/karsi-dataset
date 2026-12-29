#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

using v2u = __NATIVE_VECTOR__(2, uint32_t);
using v4f = __NATIVE_VECTOR__(4, float);

static __device__ __forceinline__ v2u pack_h4_aligned(const __half* ptr) {
    const uint2 u = *reinterpret_cast<const uint2*>(ptr);
    v2u res;
    res[0] = u.x;
    res[1] = u.y;
    return res;
}

static __device__ __forceinline__ v2u pack_4_halves(__half h0, __half h1, __half h2, __half h3) {
    __half2 p0 = __halves2half2(h0, h1);
    __half2 p1 = __halves2half2(h2, h3);
    v2u res;
    res[0] = *reinterpret_cast<const uint32_t*>(&p0);
    res[1] = *reinterpret_cast<const uint32_t*>(&p1);
    return res;
}

// ============================================================================
// Direct SIMT path for small T (T < 16) — zero workspace overhead
// ============================================================================
__launch_bounds__(128)
static __global__ void gdn_wave64_8lane_direct_kernel(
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

    const int hw = tid >> 5;
    const int hlane = tid & 31;
    const int col_local = tid >> 3;
    const int col = col_blk * 16 + col_local;
    const int lane_c = tid & 7;

    const size_t head_st_base = ((size_t)seq * 24 + h) * (128 * 128);
    const size_t col_st_off = head_st_base + (size_t)col * 128;

    const float4* st_in = reinterpret_cast<const float4*>(state_in + col_st_off);
    float4 s0 = st_in[lane_c];
    float4 s1 = st_in[lane_c + 8];
    float4 s2 = st_in[lane_c + 16];
    float4 s3 = st_in[lane_c + 24];

    __shared__ float4 sm_qk[4][32];
    __shared__ float sm_v[3][16];
    __shared__ float sm_sc[4];

    if (T > 0) {
        const int vec_off = (hw == 0) ? (h * 128) : (3072 + ((hw - 1) * 24 + h) * 128);
        const float* base0 = mixed + ((size_t)seq * T) * 16896;
        float4 cur_v = reinterpret_cast<const float4*>(base0 + vec_off)[hlane];

        for (int t = 0; t < T; ++t) {
            const size_t ts = (size_t)seq * T + t;
            const float* mixed_base = mixed + ts * 16896;

            float ss = cur_v.x * cur_v.x + cur_v.y * cur_v.y + cur_v.z * cur_v.z + cur_v.w * cur_v.w;
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 16);
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 8);
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 4);
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 2);
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 1);
            float inv = rsqrtf(ss + eps);

            sm_qk[hw][hlane] = make_float4(cur_v.x * inv, cur_v.y * inv, cur_v.z * inv, cur_v.w * inv);

            float4 next_v;
            if (t + 1 < T) {
                next_v = reinterpret_cast<const float4*>(mixed_base + 16896 + vec_off)[hlane];
            }

            if (tid < 48) {
                int r = tid >> 4;
                int c = tid & 15;
                sm_v[r][c] = mixed_base[12288 + (r * 24 + h) * 64 + col_blk * 16 + c];
            } else if (tid == 64) {
                sm_sc[0] = expf(g_in[ts * 24 + h]);
            } else if (tid >= 65 && tid <= 67) {
                sm_sc[tid - 64] = beta_in[(ts * 3 + (tid - 65)) * 24 + h];
            }
            __syncthreads();

            const float g0 = sm_sc[0];
            const float b0 = sm_sc[1];
            const float b1 = sm_sc[2];
            const float b2 = sm_sc[3];

            // Step 0
            {
                float4 k0 = sm_qk[1][lane_c];
                float4 k1 = sm_qk[1][lane_c + 8];
                float4 k2 = sm_qk[1][lane_c + 16];
                float4 k3 = sm_qk[1][lane_c + 24];

                float kv = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w
                         + s1.x * k1.x + s1.y * k1.y + s1.z * k1.z + s1.w * k1.w
                         + s2.x * k2.x + s2.y * k2.y + s2.z * k2.z + s2.w * k2.w
                         + s3.x * k3.x + s3.y * k3.y + s3.z * k3.z + s3.w * k3.w;
                kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 4);
                kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 2);
                kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 1);

                float delta = (sm_v[0][col_local] - g0 * kv) * b0;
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

            // Step 1
            {
                float4 k0 = sm_qk[2][lane_c];
                float4 k1 = sm_qk[2][lane_c + 8];
                float4 k2 = sm_qk[2][lane_c + 16];
                float4 k3 = sm_qk[2][lane_c + 24];

                float kv = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w
                         + s1.x * k1.x + s1.y * k1.y + s1.z * k1.z + s1.w * k1.w
                         + s2.x * k2.x + s2.y * k2.y + s2.z * k2.z + s2.w * k2.w
                         + s3.x * k3.x + s3.y * k3.y + s3.z * k3.z + s3.w * k3.w;
                kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 4);
                kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 2);
                kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 1);

                float delta = (sm_v[1][col_local] - kv) * b1;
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

            // Step 2 + output
            {
                float4 k0 = sm_qk[3][lane_c];
                float4 k1 = sm_qk[3][lane_c + 8];
                float4 k2 = sm_qk[3][lane_c + 16];
                float4 k3 = sm_qk[3][lane_c + 24];

                float kv = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w
                         + s1.x * k1.x + s1.y * k1.y + s1.z * k1.z + s1.w * k1.w
                         + s2.x * k2.x + s2.y * k2.y + s2.z * k2.z + s2.w * k2.w
                         + s3.x * k3.x + s3.y * k3.y + s3.z * k3.z + s3.w * k3.w;
                kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 4);
                kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 2);
                kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 1);

                float delta = (sm_v[2][col_local] - kv) * b2;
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

                float4 q0 = sm_qk[0][lane_c];
                float4 q1 = sm_qk[0][lane_c + 8];
                float4 q2 = sm_qk[0][lane_c + 16];
                float4 q3 = sm_qk[0][lane_c + 24];

                float attn = s0.x * q0.x + s0.y * q0.y + s0.z * q0.z + s0.w * q0.w
                           + s1.x * q1.x + s1.y * q1.y + s1.z * q1.z + s1.w * q1.w
                           + s2.x * q2.x + s2.y * q2.y + s2.z * q2.z + s2.w * q2.w
                           + s3.x * q3.x + s3.y * q3.y + s3.z * q3.z + s3.w * q3.w;
                attn += __shfl_xor_sync(0xffffffffffffffffULL, attn, 4);
                attn += __shfl_xor_sync(0xffffffffffffffffULL, attn, 2);
                attn += __shfl_xor_sync(0xffffffffffffffffULL, attn, 1);

                if (lane_c == 0) {
                    out_f32[(ts * 24 + h) * 64 + col] = attn * scale;
                }
            }

            if (t + 1 < T) {
                cur_v = next_v;
                __syncthreads();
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

// ============================================================================
// Chunked WY Representation (B = 16 tokens -> M = 48 rank-1 steps)
// Per-(seq, h, chunk) workspace struct (aligned to 128B):
//   W         : [48][128] __half  (12288 B)
//   K_scaled_T: [128][48] __half  (12288 B)
//   Q_norm    : [16][128] __half  ( 4096 B)
//   A_qk      : [16][48]  __half  ( 1536 B)
//   U_0       : [48][64]  float   (12288 B)
//   exp_G_q   : [16]      float   (   64 B)
//   exp_G_end : [16]      float   (   64 B, [0] used)
// Total per chunk = 42624 B
// ============================================================================
struct alignas(128) WyChunkBuf {
    __half W[48 * 128];
    __half K_scaled_T[128 * 48];
    __half Q_norm[16 * 128];
    __half A_qk[16 * 48];
    float  U_0[48 * 64];
    float  exp_G_q[16];
    float  exp_G_end;
    float  _pad[15];
};

// Stage 1: Parallel across all (h, seq, chunk) -> prepares W, K_scaled_T, Q_norm, A_qk, U_0, exp_G
__launch_bounds__(256)
static __global__ void gdn_wy_stage1_prep_kernel(
    const float* __restrict__ mixed,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    WyChunkBuf* __restrict__ ws_bufs,
    int T, int S, int num_chunks, float eps
) {
    const int h = blockIdx.x;          // 0..23
    const int seq = blockIdx.y;        // 0..S-1
    const int cidx = blockIdx.z;       // 0..num_chunks-1
    const int tid = threadIdx.x;       // 0..255 (4 Wave64s)
    const int wave = tid >> 6;         // 0..3
    const int lane = tid & 63;         // 0..63
    const int idx16 = lane & 15;       // 0..15
    const int grp = lane >> 4;         // 0..3

    const int t_base = cidx * 16;
    const int B_cur = (t_base + 16 <= T) ? 16 : (T - t_base);

    WyChunkBuf* buf = ws_bufs + (((size_t)seq * 24 + h) * num_chunks + cidx);

    // Shared memory (~36 KiB total)
    __shared__ __half sm_k[48][128];     // 12288 B
    __shared__ __half sm_q[16][128];     // 4096 B
    __shared__ float  sm_L[48][48];      // 9216 B
    __shared__ float  sm_T[48][48];      // 9216 B
    __shared__ float  sm_M[16][16];      // 1024 B
    __shared__ float  sm_beta[48];       // 192 B
    __shared__ float  sm_G[48];          // 192 B

    // 1. Load & L2-normalize Q (16 vecs) and K (48 vecs) = 64 vecs using 8 half-waves of 32 lanes
    const int hw = tid >> 5;             // 0..7
    const int hlane = tid & 31;          // 0..31
    for (int it = 0; it < 8; ++it) {
        const int vec_id = hw * 8 + it;  // 0..63: 0..47 = K, 48..63 = Q
        const bool is_q = (vec_id >= 48);
        const int lt = is_q ? (vec_id - 48) : (vec_id / 3);
        const int r  = is_q ? 0 : (vec_id - lt * 3);

        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lt < B_cur) {
            const size_t ts = (size_t)seq * T + (t_base + lt);
            const float* mbase = mixed + ts * 16896;
            const int voff = is_q ? (h * 128) : (3072 + (r * 24 + h) * 128);
            v = reinterpret_cast<const float4*>(mbase + voff)[hlane];

            float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 16);
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 8);
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 4);
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 2);
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 1);
            float inv = rsqrtf(ss + eps);
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
        }

        __half2 h01 = __floats2half2_rn(v.x, v.y);
        __half2 h23 = __floats2half2_rn(v.z, v.w);
        uint2 packed = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h01),
            *reinterpret_cast<const uint32_t*>(&h23)
        );
        if (is_q) {
            reinterpret_cast<uint2*>(sm_q[lt])[hlane] = packed;
            reinterpret_cast<uint2*>(buf->Q_norm + lt * 128)[hlane] = packed;
        } else {
            reinterpret_cast<uint2*>(sm_k[vec_id])[hlane] = packed;
        }
    }

    // Load beta (48) and compute prefix sum G (48)
    if (tid < 48) {
        const int lt = tid / 3;
        const int r  = tid - lt * 3;
        if (lt < B_cur) {
            const size_t ts = (size_t)seq * T + (t_base + lt);
            sm_beta[tid] = beta_in[(ts * 3 + r) * 24 + h];
        } else {
            sm_beta[tid] = 0.0f;
        }
    }
    if (tid == 64) {
        float acc_g = 0.0f;
        for (int lt = 0; lt < 16; ++lt) {
            if (lt < B_cur) {
                const size_t ts = (size_t)seq * T + (t_base + lt);
                acc_g += g_in[ts * 24 + h];
            }
            sm_G[lt * 3 + 0] = acc_g;
            sm_G[lt * 3 + 1] = acc_g;
            sm_G[lt * 3 + 2] = acc_g;
            buf->exp_G_q[lt] = expf(acc_g);
        }
        buf->exp_G_end = expf(acc_g);
    }
    __syncthreads();

    const float G_end = sm_G[47];

    // 2. Write K_scaled_T[128][48] to workspace BEFORE modifying sm_k
    // 128 * 48 / 4 = 1536 uint2 writes (6 per thread)
    for (int it = 0; it < 6; ++it) {
        const int idx = tid + it * 256;
        const int i = idx / 12;
        const int m4 = (idx - i * 12) * 4;
        float k0 = __half2float(sm_k[m4 + 0][i]) * expf(G_end - sm_G[m4 + 0]);
        float k1 = __half2float(sm_k[m4 + 1][i]) * expf(G_end - sm_G[m4 + 1]);
        float k2 = __half2float(sm_k[m4 + 2][i]) * expf(G_end - sm_G[m4 + 2]);
        float k3 = __half2float(sm_k[m4 + 3][i]) * expf(G_end - sm_G[m4 + 3]);
        __half2 p0 = __floats2half2_rn(k0, k1);
        __half2 p1 = __floats2half2_rn(k2, k3);
        uint2 packed = make_uint2(
            *reinterpret_cast<const uint32_t*>(&p0),
            *reinterpret_cast<const uint32_t*>(&p1)
        );
        reinterpret_cast<uint2*>(buf->K_scaled_T + i * 48 + m4)[0] = packed;
    }

    // 3. Compute lower-triangular K @ K^T (6 tiles) and Q @ K^T (3 tiles) via Wave64 FP16 MMA
    // Assign 9 tiles across 4 waves:
    //   wave 0: (bi=0,bj=0), (bi=1,bj=0), Q_bj=0
    //   wave 1: (bi=1,bj=1), (bi=2,bj=0), Q_bj=1
    //   wave 2: (bi=2,bj=1), (bi=2,bj=2), Q_bj=2
    //   wave 3: zero upper-triangular tiles of sm_L? Not needed if we only read lower-tri!
    // Actually let's map 6 K@K^T tiles across waves 0..2 (2 each) and 3 Q@K^T tiles across waves 0..2 (1 each),
    // or waves 0..3: 0:(0,0),(2,0); 1:(1,0),(2,1); 2:(1,1),(2,2); 3:Q0,Q1,Q2
    if (wave < 3) {
        const int bi_list[3][2] = {{0, 2}, {1, 2}, {1, 2}};
        const int bj_list[3][2] = {{0, 0}, {0, 1}, {1, 2}};
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int bi = bi_list[wave][t];
            const int bj = bj_list[wave][t];
            v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int bk = 0; bk < 8; ++bk) {
                v2u a_frag = pack_h4_aligned(&sm_k[bi * 16 + idx16][bk * 16 + grp * 4]);
                v2u b_frag = pack_h4_aligned(&sm_k[bj * 16 + idx16][bk * 16 + grp * 4]);
                acc = __builtin_mxc_mma_16x16x16f16(b_frag, a_frag, acc);
            }
            const int col_j = bj * 16 + idx16;
            const float Gj = sm_G[col_j];
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int row_m = bi * 16 + grp * 4 + v;
                float val = 0.0f;
                if (row_m > col_j) {
                    val = sm_beta[row_m] * expf(sm_G[row_m] - Gj) * acc[v];
                } else if (row_m == col_j) {
                    val = 1.0f;
                }
                sm_L[row_m][col_j] = val;
            }
        }
    } else {
        // wave 3: compute Q @ K^T for bj = 0, 1, 2 -> write A_qk[16][48] to workspace
        #pragma unroll
        for (int bj = 0; bj < 3; ++bj) {
            v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int bk = 0; bk < 8; ++bk) {
                v2u a_frag = pack_h4_aligned(&sm_q[idx16][bk * 16 + grp * 4]);
                v2u b_frag = pack_h4_aligned(&sm_k[bj * 16 + idx16][bk * 16 + grp * 4]);
                acc = __builtin_mxc_mma_16x16x16f16(b_frag, a_frag, acc);
            }
            const int col_j = bj * 16 + idx16;
            const float Gj = sm_G[col_j];
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int lt = grp * 4 + v;
                const int max_j = lt * 3 + 2;
                float val = 0.0f;
                if (lt < B_cur && col_j <= max_j) {
                    val = expf(sm_G[max_j] - Gj) * acc[v];
                }
                buf->A_qk[lt * 48 + col_j] = __float2half(val);
            }
        }
    }
    __syncthreads();

    // 4. Invert 48x48 unit lower-triangular L in exact FP32 -> sm_T[48][48]
    // 4a. Invert three 16x16 diagonal blocks in parallel (48 threads)
    if (tid < 48) {
        const int blk = tid >> 4;
        const int j = tid & 15;
        const int base = blk * 16;
        for (int m = 0; m < 16; ++m) {
            if (m < j) {
                sm_T[base + m][base + j] = 0.0f;
            } else if (m == j) {
                sm_T[base + m][base + j] = 1.0f;
            } else {
                float s = 0.0f;
                for (int p = j; p < m; ++p) {
                    s = fmaf(sm_L[base + m][base + p], sm_T[base + p][base + j], s);
                }
                sm_T[base + m][base + j] = -s;
            }
        }
    }
    __syncthreads();

    // 4b. Compute off-diagonal blocks T10, T21, T20 using all 256 threads (1 elem/thread)
    const int r16 = tid >> 4;
    const int c16 = tid & 15;

    // Zero strictly upper blocks of sm_T
    sm_T[r16][16 + c16] = 0.0f;
    sm_T[r16][32 + c16] = 0.0f;
    sm_T[16 + r16][32 + c16] = 0.0f;

    // M10 = L10 @ T00
    {
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) s = fmaf(sm_L[16 + r16][p], sm_T[p][c16], s);
        sm_M[r16][c16] = s;
    }
    __syncthreads();
    // T10 = -T11 @ M10
    {
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) s = fmaf(sm_T[16 + r16][16 + p], sm_M[p][c16], s);
        sm_T[16 + r16][c16] = -s;
    }
    __syncthreads();

    // M21 = L21 @ T11
    {
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) s = fmaf(sm_L[32 + r16][16 + p], sm_T[16 + p][16 + c16], s);
        sm_M[r16][c16] = s;
    }
    __syncthreads();
    // T21 = -T22 @ M21
    {
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) s = fmaf(sm_T[32 + r16][32 + p], sm_M[p][c16], s);
        sm_T[32 + r16][16 + c16] = -s;
    }
    __syncthreads();

    // M20 = L20 @ T00 + L21 @ T10
    {
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            s = fmaf(sm_L[32 + r16][p], sm_T[p][c16], s);
            s = fmaf(sm_L[32 + r16][16 + p], sm_T[16 + p][c16], s);
        }
        sm_M[r16][c16] = s;
    }
    __syncthreads();
    // T20 = -T22 @ M20
    {
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) s = fmaf(sm_T[32 + r16][32 + p], sm_M[p][c16], s);
        sm_T[32 + r16][c16] = -s;
    }
    __syncthreads();

    // 5. Convert sm_T (FP32) -> sm_T_f16 (alias sm_L[0..47][0..23] as __half[48][48])
    __half (*sm_T_f16)[48] = reinterpret_cast<__half (*)[48]>(sm_L);
    for (int idx = tid; idx < 48 * 24; idx += 256) {
        const int m = idx / 24;
        const int p2 = (idx - m * 24) * 2;
        __half2 h2 = __floats2half2_rn(sm_T[m][p2], sm_T[m][p2 + 1]);
        *reinterpret_cast<uint32_t*>(&sm_T_f16[m][p2]) = *reinterpret_cast<const uint32_t*>(&h2);
    }

    // Scale sm_k in-place by beta[m] * exp(G[m]) -> K_bg
    for (int idx = tid; idx < 48 * 64; idx += 256) {
        const int m = idx >> 6;
        const int i2 = (idx & 63) * 2;
        const float sc = sm_beta[m] * expf(sm_G[m]);
        __half2 hk = *reinterpret_cast<const __half2*>(&sm_k[m][i2]);
        float2 fk = __half22float2(hk);
        __half2 ho = __floats2half2_rn(fk.x * sc, fk.y * sc);
        *reinterpret_cast<uint32_t*>(&sm_k[m][i2]) = *reinterpret_cast<const uint32_t*>(&ho);
    }
    __syncthreads();

    // 6. Compute W = T @ K_bg ([48,48] x [48,128] -> [48,128] FP16 in workspace)
    // 4 waves: wave w handles bi = w*2 and w*2+1 across bm = 0..2
    #pragma unroll
    for (int bi_off = 0; bi_off < 2; ++bi_off) {
        const int bi = wave * 2 + bi_off;
        #pragma unroll
        for (int bm = 0; bm < 3; ++bm) {
            v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int bp = 0; bp <= bm; ++bp) {
                v2u a_frag = pack_h4_aligned(&sm_T_f16[bm * 16 + idx16][bp * 16 + grp * 4]);
                v2u b_frag = pack_4_halves(
                    sm_k[bp * 16 + grp * 4 + 0][bi * 16 + idx16],
                    sm_k[bp * 16 + grp * 4 + 1][bi * 16 + idx16],
                    sm_k[bp * 16 + grp * 4 + 2][bi * 16 + idx16],
                    sm_k[bp * 16 + grp * 4 + 3][bi * 16 + idx16]
                );
                acc = __builtin_mxc_mma_16x16x16f16(b_frag, a_frag, acc);
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                buf->W[(bm * 16 + grp * 4 + v) * 128 + bi * 16 + idx16] = __float2half(acc[v]);
            }
        }
    }
    __syncthreads();

    // 7. Load V_b = diag(beta) * V ([48, 64] FP16) into sm_k (aliased as __half[48][64])
    __half (*sm_V_f16)[64] = reinterpret_cast<__half (*)[64]>(sm_k);
    for (int idx = tid; idx < 48 * 64; idx += 256) {
        const int m = idx >> 6;
        const int c = idx & 63;
        const int lt = m / 3;
        const int r  = m - lt * 3;
        float val = 0.0f;
        if (lt < B_cur) {
            const size_t ts = (size_t)seq * T + (t_base + lt);
            val = mixed[ts * 16896 + 12288 + (r * 24 + h) * 64 + c] * sm_beta[m];
        }
        sm_V_f16[m][c] = __float2half(val);
    }
    __syncthreads();

    // 8. Compute U_0 = T @ V_b ([48,48] x [48,64] -> [48,64] FP32 in workspace)
    // 4 waves: wave w handles bc = w across bm = 0..2
    {
        const int bc = wave;
        #pragma unroll
        for (int bm = 0; bm < 3; ++bm) {
            v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int bp = 0; bp <= bm; ++bp) {
                v2u a_frag = pack_h4_aligned(&sm_T_f16[bm * 16 + idx16][bp * 16 + grp * 4]);
                v2u b_frag = pack_4_halves(
                    sm_V_f16[bp * 16 + grp * 4 + 0][bc * 16 + idx16],
                    sm_V_f16[bp * 16 + grp * 4 + 1][bc * 16 + idx16],
                    sm_V_f16[bp * 16 + grp * 4 + 2][bc * 16 + idx16],
                    sm_V_f16[bp * 16 + grp * 4 + 3][bc * 16 + idx16]
                );
                acc = __builtin_mxc_mma_16x16x16f16(b_frag, a_frag, acc);
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                buf->U_0[(bm * 16 + grp * 4 + v) * 64 + bc * 16 + idx16] = acc[v];
            }
        }
    }
}

// ============================================================================
// Stage 2: Chunked State Recurrence + Output via Wave64 FP16 Matrix Core
// Grid: dim3(24, S, 4), Block: 128 threads (2 Wave64s)
// Each CTA owns 16 cols of S [16, 128] kept 100% resident in FP32 registers!
//   Wave 0 owns i = 0..63  (4 tiles of 16x16 = 4 v4f = 16 floats/lane)
//   Wave 1 owns i = 64..127 (4 tiles of 16x16 = 4 v4f = 16 floats/lane)
// ============================================================================
__launch_bounds__(128)
static __global__ void gdn_wy_stage2_recurrence_kernel(
    const WyChunkBuf* __restrict__ ws_bufs,
    const float* __restrict__ state_in,
    float* __restrict__ out_f32,
    float* __restrict__ state_out,
    int T, int S, int num_chunks, float scale
) {
    const int h = blockIdx.x;          // 0..23
    const int seq = blockIdx.y;        // 0..S-1
    const int col_blk = blockIdx.z;    // 0..3
    const int tid = threadIdx.x;       // 0..127
    const int wave = tid >> 6;         // 0..1
    const int lane = tid & 63;         // 0..63
    const int idx16 = lane & 15;       // 0..15
    const int grp = lane >> 4;         // 0..3

    const int col_base = col_blk * 16;
    const int i_base = wave * 64;
    const size_t head_st_base = ((size_t)seq * 24 + h) * (128 * 128);

    // Load S_blk[16][64] into 4 v4f registers per wave (compile-time scalarized to avoid KP29!)
    v4f s0, s1, s2, s3;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const size_t row_off = head_st_base + (size_t)(col_base + grp * 4 + v) * 128 + i_base;
        s0[v] = state_in[row_off + 0  + idx16];
        s1[v] = state_in[row_off + 16 + idx16];
        s2[v] = state_in[row_off + 32 + idx16];
        s3[v] = state_in[row_off + 48 + idx16];
    }

    __shared__ __half sm_S[2][16][68];   // 4352 B (padded stride 68 for bank-conflict-free access)
    __shared__ float  sm_red[64][16];    // 4096 B (48 rows for WS + 16 rows for QS)
    __shared__ __half sm_U_T[16][52];    // 1664 B (U^T [16, 48] padded stride 52)

    const WyChunkBuf* seq_head_bufs = ws_bufs + ((size_t)seq * 24 + h) * num_chunks;

    for (int cidx = 0; cidx < num_chunks; ++cidx) {
        const WyChunkBuf* buf = seq_head_bufs + cidx;

        // 1. Convert S (FP32 regs) -> sm_S[wave][col_local][i_local] (FP16)
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int r = grp * 4 + v;
            sm_S[wave][r][0  + idx16] = __float2half(s0[v]);
            sm_S[wave][r][16 + idx16] = __float2half(s1[v]);
            sm_S[wave][r][32 + idx16] = __float2half(s2[v]);
            sm_S[wave][r][48 + idx16] = __float2half(s3[v]);
        }
        __syncthreads();

        // 2. Compute WS_part = W[:, i_base..+63] @ S_blk^T ([48, 16]) and QS_part ([16, 16])
        v4f ws0 = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f ws1 = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f ws2 = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f qs  = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int k_off = it * 16 + grp * 4;
            v2u b_s = pack_h4_aligned(&sm_S[wave][idx16][k_off]);

            v2u a_w0 = pack_h4_aligned(&buf->W[(0  + idx16) * 128 + i_base + k_off]);
            ws0 = __builtin_mxc_mma_16x16x16f16(b_s, a_w0, ws0);

            v2u a_w1 = pack_h4_aligned(&buf->W[(16 + idx16) * 128 + i_base + k_off]);
            ws1 = __builtin_mxc_mma_16x16x16f16(b_s, a_w1, ws1);

            v2u a_w2 = pack_h4_aligned(&buf->W[(32 + idx16) * 128 + i_base + k_off]);
            ws2 = __builtin_mxc_mma_16x16x16f16(b_s, a_w2, ws2);

            v2u a_q  = pack_h4_aligned(&buf->Q_norm[idx16 * 128 + i_base + k_off]);
            qs = __builtin_mxc_mma_16x16x16f16(b_s, a_q, qs);
        }

        // Reduce Wave 1 -> Wave 0 via sm_red
        if (wave == 1) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int r = grp * 4 + v;
                sm_red[0  + r][idx16] = ws0[v];
                sm_red[16 + r][idx16] = ws1[v];
                sm_red[32 + r][idx16] = ws2[v];
                sm_red[48 + r][idx16] = qs[v];
            }
        }
        __syncthreads();

        v4f out_acc;
        if (wave == 0) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int r = grp * 4 + v;
                float u0 = buf->U_0[(0  + r) * 64 + col_base + idx16] - (ws0[v] + sm_red[0  + r][idx16]);
                float u1 = buf->U_0[(16 + r) * 64 + col_base + idx16] - (ws1[v] + sm_red[16 + r][idx16]);
                float u2 = buf->U_0[(32 + r) * 64 + col_base + idx16] - (ws2[v] + sm_red[32 + r][idx16]);
                sm_U_T[idx16][0  + r] = __float2half(u0);
                sm_U_T[idx16][16 + r] = __float2half(u1);
                sm_U_T[idx16][32 + r] = __float2half(u2);
                out_acc[v] = (qs[v] + sm_red[48 + r][idx16]) * buf->exp_G_q[r];
            }
        }
        __syncthreads();

        // 3. Update S = exp_G_end * S + U^T @ K_scaled
        const float g_end = buf->exp_G_end;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            s0[v] *= g_end;
            s1[v] *= g_end;
            s2[v] *= g_end;
            s3[v] *= g_end;
        }

        #pragma unroll
        for (int bm = 0; bm < 3; ++bm) {
            const int m_off = bm * 16 + grp * 4;
            v2u a_u = pack_h4_aligned(&sm_U_T[idx16][m_off]);

            v2u bk0 = pack_h4_aligned(&buf->K_scaled_T[(i_base + 0  + idx16) * 48 + m_off]);
            s0 = __builtin_mxc_mma_16x16x16f16(bk0, a_u, s0);

            v2u bk1 = pack_h4_aligned(&buf->K_scaled_T[(i_base + 16 + idx16) * 48 + m_off]);
            s1 = __builtin_mxc_mma_16x16x16f16(bk1, a_u, s1);

            v2u bk2 = pack_h4_aligned(&buf->K_scaled_T[(i_base + 32 + idx16) * 48 + m_off]);
            s2 = __builtin_mxc_mma_16x16x16f16(bk2, a_u, s2);

            v2u bk3 = pack_h4_aligned(&buf->K_scaled_T[(i_base + 48 + idx16) * 48 + m_off]);
            s3 = __builtin_mxc_mma_16x16x16f16(bk3, a_u, s3);
        }

        // 4. Wave 0 finishes out = scale * (exp_G_q * Q_S + A_qk @ U) and writes out_f32
        if (wave == 0) {
            #pragma unroll
            for (int bm = 0; bm < 3; ++bm) {
                const int m_off = bm * 16 + grp * 4;
                v2u a_aqk = pack_h4_aligned(&buf->A_qk[idx16 * 48 + m_off]);
                v2u b_u   = pack_h4_aligned(&sm_U_T[idx16][m_off]);
                out_acc = __builtin_mxc_mma_16x16x16f16(b_u, a_aqk, out_acc);
            }
            const int t_base = cidx * 16;
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int t = t_base + grp * 4 + v;
                if (t < T) {
                    const size_t ts = (size_t)seq * T + t;
                    out_f32[(ts * 24 + h) * 64 + col_base + idx16] = out_acc[v] * scale;
                }
            }
        }
    }

    // Write final state_out [col=0..63]
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const size_t row_off = head_st_base + (size_t)(col_base + grp * 4 + v) * 128 + i_base;
        state_out[row_off + 0  + idx16] = s0[v];
        state_out[row_off + 16 + idx16] = s1[v];
        state_out[row_off + 32 + idx16] = s2[v];
        state_out[row_off + 48 + idx16] = s3[v];
    }

    // Zero cols 64..127 if state_out != state_in
    if (state_out != state_in) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const size_t row_off = head_st_base + (size_t)(64 + col_base + grp * 4 + v) * 128 + i_base;
            state_out[row_off + 0  + idx16] = 0.0f;
            state_out[row_off + 16 + idx16] = 0.0f;
            state_out[row_off + 32 + idx16] = 0.0f;
            state_out[row_off + 48 + idx16] = 0.0f;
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
    const int num_chunks = (T + 15) / 16;
    const size_t needed_ws = (size_t)S * 24 * (size_t)num_chunks * sizeof(WyChunkBuf);

    if (T >= 16 && workspace != nullptr && workspace_bytes >= needed_ws) {
        WyChunkBuf* ws_bufs = reinterpret_cast<WyChunkBuf*>(workspace);
        gdn_wy_stage1_prep_kernel<<<dim3(24, S, num_chunks), 256, 0, stream>>>(
            mixed, g_in, beta_in, ws_bufs, T, S, num_chunks, eps
        );
        gdn_wy_stage2_recurrence_kernel<<<dim3(24, S, 4), 128, 0, stream>>>(
            ws_bufs, state_in, out_f32, state_out, T, S, num_chunks, scale
        );
    } else {
        gdn_wave64_8lane_direct_kernel<<<dim3(24, S, 4), 128, 0, stream>>>(
            mixed, g_in, beta_in, state_in, out_f32, state_out, T, S, eps, scale
        );
    }
}
