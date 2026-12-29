#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

using v2u = __NATIVE_VECTOR__(2, uint32_t);
using v4f = __NATIVE_VECTOR__(4, float);

static __device__ __forceinline__ v2u u2_to_v2u(uint2 u) {
    v2u res;
    res[0] = u.x;
    res[1] = u.y;
    return res;
}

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
// Direct SIMT path for small T (T < 16), optimized for T=1..2 decode/small-S
// Overlaps mixed load with state_in load and trims register pressure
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

    __shared__ float4 sm_qk[4][32];
    __shared__ float sm_v[3][16];
    __shared__ float sm_sc[4];

    // Issue mixed load & state_in loads together to overlap global memory latency
    const int vec_off = (hw == 0) ? (h * 128) : (3072 + ((hw - 1) * 24 + h) * 128);
    const float* base0 = mixed + ((size_t)seq * T) * 16896;
    float4 cur_v = (T > 0) ? reinterpret_cast<const float4*>(base0 + vec_off)[hlane] : make_float4(0.f, 0.f, 0.f, 0.f);

    const float4* st_in = reinterpret_cast<const float4*>(state_in + col_st_off);
    float4 s0 = st_in[lane_c];
    float4 s1 = st_in[lane_c + 8];
    float4 s2 = st_in[lane_c + 16];
    float4 s3 = st_in[lane_c + 24];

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
            s0.x = fmaf(g0, s0.x, k0.x * delta); s0.y = fmaf(g0, s0.y, k0.y * delta);
            s0.z = fmaf(g0, s0.z, k0.z * delta); s0.w = fmaf(g0, s0.w, k0.w * delta);
            s1.x = fmaf(g0, s1.x, k1.x * delta); s1.y = fmaf(g0, s1.y, k1.y * delta);
            s1.z = fmaf(g0, s1.z, k1.z * delta); s1.w = fmaf(g0, s1.w, k1.w * delta);
            s2.x = fmaf(g0, s2.x, k2.x * delta); s2.y = fmaf(g0, s2.y, k2.y * delta);
            s2.z = fmaf(g0, s2.z, k2.z * delta); s2.w = fmaf(g0, s2.w, k2.w * delta);
            s3.x = fmaf(g0, s3.x, k3.x * delta); s3.y = fmaf(g0, s3.y, k3.y * delta);
            s3.z = fmaf(g0, s3.z, k3.z * delta); s3.w = fmaf(g0, s3.w, k3.w * delta);
        }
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
            s0.x = fmaf(k0.x, delta, s0.x); s0.y = fmaf(k0.y, delta, s0.y);
            s0.z = fmaf(k0.z, delta, s0.z); s0.w = fmaf(k0.w, delta, s0.w);
            s1.x = fmaf(k1.x, delta, s1.x); s1.y = fmaf(k1.y, delta, s1.y);
            s1.z = fmaf(k1.z, delta, s1.z); s1.w = fmaf(k1.w, delta, s1.w);
            s2.x = fmaf(k2.x, delta, s2.x); s2.y = fmaf(k2.y, delta, s2.y);
            s2.z = fmaf(k2.z, delta, s2.z); s2.w = fmaf(k2.w, delta, s2.w);
            s3.x = fmaf(k3.x, delta, s3.x); s3.y = fmaf(k3.y, delta, s3.y);
            s3.z = fmaf(k3.z, delta, s3.z); s3.w = fmaf(k3.w, delta, s3.w);
        }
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
            s0.x = fmaf(k0.x, delta, s0.x); s0.y = fmaf(k0.y, delta, s0.y);
            s0.z = fmaf(k0.z, delta, s0.z); s0.w = fmaf(k0.w, delta, s0.w);
            s1.x = fmaf(k1.x, delta, s1.x); s1.y = fmaf(k1.y, delta, s1.y);
            s1.z = fmaf(k1.z, delta, s1.z); s1.w = fmaf(k1.w, delta, s1.w);
            s2.x = fmaf(k2.x, delta, s2.x); s2.y = fmaf(k2.y, delta, s2.y);
            s2.z = fmaf(k2.z, delta, s2.z); s2.w = fmaf(k2.w, delta, s2.w);
            s3.x = fmaf(k3.x, delta, s3.x); s3.y = fmaf(k3.y, delta, s3.y);
            s3.z = fmaf(k3.z, delta, s3.z); s3.w = fmaf(k3.w, delta, s3.w);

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
// Wave64 MMA-Lane-Coalesced Chunked WY Workspace (42,624 B per chunk)
// ============================================================================
struct alignas(128) WyChunkBuf {
    uint2  W_frags[3][8][64];     // [bm][bi][lane] -> 12288 B
    uint2  K_frags[3][8][64];     // [bm][bi][lane] -> 12288 B
    uint2  Q_frags[8][64];        // [bi][lane]     ->  4096 B
    uint2  A_qk_frags[3][64];     // [bm][lane]     ->  1536 B
    float4 U_0_tiles[4][3][64];   // [bc][bm][lane] -> 12288 B
    float  exp_G_q[16];           // 64 B
    float  exp_G_end;
    float  _pad[15];
};

// Stage 1: Bank-conflict-free padded LDS (<32 KiB -> 2x occupancy), zero barriers in Step 6
__launch_bounds__(256)
static __global__ void gdn_wy_stage1_prep_kernel(
    const float* __restrict__ mixed,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    WyChunkBuf* __restrict__ ws_bufs,
    int T, int S, int num_chunks, float eps
) {
    const int h = blockIdx.x;
    const int seq = blockIdx.y;
    const int cidx = blockIdx.z;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int idx16 = lane & 15;
    const int grp = lane >> 4;

    const int t_base = cidx * 16;
    const int B_cur = (t_base + 16 <= T) ? 16 : (T - t_base);

    WyChunkBuf* buf = ws_bufs + (((size_t)seq * 24 + h) * num_chunks + cidx);

    // Total shared memory: 12672 + 9216 + 9216 + 1024 + 384 = 32,512 B (< 32 KiB!)
    __shared__ __half sm_k[48][132];     // 12672 B (padded stride 132 -> 0 bank conflicts!)
    __shared__ float  sm_L[48][48];      // 9216 B
    __shared__ float  sm_T[48][48];      // 9216 B (steps 1-3: sm_q[16][132]; step 6: sm_tile[4][16][20])
    __shared__ float  sm_M[16][16];      // 1024 B (step 3: sm_aqk_tile[16][20])
    __shared__ float  sm_beta[48];       // 192 B
    __shared__ float  sm_G[48];          // 192 B

    __half (*sm_q)[132] = reinterpret_cast<__half (*)[132]>(sm_T);

    // 1. Load & L2-normalize Q (16) and K (48)
    const int hw = tid >> 5;
    const int hlane = tid & 31;
    for (int it = 0; it < 8; ++it) {
        const int vec_id = hw * 8 + it;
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
        } else {
            reinterpret_cast<uint2*>(sm_k[vec_id])[hlane] = packed;
        }
    }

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

    // 2. Write coalesced Q_frags[8][64] and K_frags[3][8][64]
    for (int bi_off = 0; bi_off < 2; ++bi_off) {
        const int bi = wave * 2 + bi_off;
        buf->Q_frags[bi][lane] = *reinterpret_cast<const uint2*>(&sm_q[idx16][bi * 16 + grp * 4]);

        const int i_col = bi * 16 + idx16;
        for (int bm = 0; bm < 3; ++bm) {
            const int m0 = bm * 16 + grp * 4;
            float k0 = __half2float(sm_k[m0 + 0][i_col]) * expf(G_end - sm_G[m0 + 0]);
            float k1 = __half2float(sm_k[m0 + 1][i_col]) * expf(G_end - sm_G[m0 + 1]);
            float k2 = __half2float(sm_k[m0 + 2][i_col]) * expf(G_end - sm_G[m0 + 2]);
            float k3 = __half2float(sm_k[m0 + 3][i_col]) * expf(G_end - sm_G[m0 + 3]);
            __half2 p0 = __floats2half2_rn(k0, k1);
            __half2 p1 = __floats2half2_rn(k2, k3);
            buf->K_frags[bm][bi][lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&p0),
                *reinterpret_cast<const uint32_t*>(&p1)
            );
        }
    }

    // 3. K @ K^T (6 lower-tri tiles) and Q @ K^T (3 tiles -> A_qk_frags)
    if (wave < 3) {
        const int bi_list[3][2] = {{0, 2}, {1, 2}, {1, 2}};
        const int bj_list[3][2] = {{0, 0}, {0, 1}, {1, 2}};
        for (int t = 0; t < 2; ++t) {
            const int bi = bi_list[wave][t];
            const int bj = bj_list[wave][t];
            v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int bk = 0; bk < 8; ++bk) {
                v2u a_frag = pack_h4_aligned(&sm_k[bi * 16 + idx16][bk * 16 + grp * 4]);
                v2u b_frag = pack_h4_aligned(&sm_k[bj * 16 + idx16][bk * 16 + grp * 4]);
                acc = __builtin_mxc_mma_16x16x16f16(a_frag, b_frag, acc);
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
        __half (*sm_aqk_tile)[20] = reinterpret_cast<__half (*)[20]>(sm_M);
        for (int bj = 0; bj < 3; ++bj) {
            v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int bk = 0; bk < 8; ++bk) {
                v2u a_frag = pack_h4_aligned(&sm_q[idx16][bk * 16 + grp * 4]);
                v2u b_frag = pack_h4_aligned(&sm_k[bj * 16 + idx16][bk * 16 + grp * 4]);
                acc = __builtin_mxc_mma_16x16x16f16(a_frag, b_frag, acc);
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
                sm_aqk_tile[lt][idx16] = __float2half(val);
            }
            __threadfence_block();
            buf->A_qk_frags[bj][lane] = *reinterpret_cast<const uint2*>(&sm_aqk_tile[idx16][grp * 4]);
        }
    }
    __syncthreads();

    // 4. Invert 48x48 unit lower-triangular L in exact FP32 -> sm_T[48][48]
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

    const int r16 = tid >> 4;
    const int c16 = tid & 15;
    sm_T[r16][16 + c16] = 0.0f;
    sm_T[r16][32 + c16] = 0.0f;
    sm_T[16 + r16][32 + c16] = 0.0f;

    {
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) s = fmaf(sm_L[16 + r16][p], sm_T[p][c16], s);
        sm_M[r16][c16] = s;
    }
    __syncthreads();
    {
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) s = fmaf(sm_T[16 + r16][16 + p], sm_M[p][c16], s);
        sm_T[16 + r16][c16] = -s;
    }
    __syncthreads();

    {
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) s = fmaf(sm_L[32 + r16][16 + p], sm_T[16 + p][16 + c16], s);
        sm_M[r16][c16] = s;
    }
    __syncthreads();
    {
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) s = fmaf(sm_T[32 + r16][32 + p], sm_M[p][c16], s);
        sm_T[32 + r16][16 + c16] = -s;
    }
    __syncthreads();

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
    {
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) s = fmaf(sm_T[32 + r16][32 + p], sm_M[p][c16], s);
        sm_T[32 + r16][c16] = -s;
    }
    __syncthreads();

    // 5. Convert sm_T -> sm_T_f16 (aliased over sm_L) and scale sm_k -> K_bg
    __half (*sm_T_f16)[48] = reinterpret_cast<__half (*)[48]>(sm_L);
    for (int idx = tid; idx < 48 * 24; idx += 256) {
        const int m = idx / 24;
        const int p2 = (idx - m * 24) * 2;
        __half2 h2 = __floats2half2_rn(sm_T[m][p2], sm_T[m][p2 + 1]);
        *reinterpret_cast<uint32_t*>(&sm_T_f16[m][p2]) = *reinterpret_cast<const uint32_t*>(&h2);
    }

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

    // 6. W = T @ K_bg via MMA -> wave-local sm_tile transpose (ZERO __syncthreads()!) -> W_frags
    __half (*sm_tile)[16][20] = reinterpret_cast<__half (*)[16][20]>(sm_T);
    for (int bi_off = 0; bi_off < 2; ++bi_off) {
        const int bi = wave * 2 + bi_off;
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
                acc = __builtin_mxc_mma_16x16x16f16(a_frag, b_frag, acc);
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                sm_tile[wave][grp * 4 + v][idx16] = __float2half(acc[v]);
            }
            __threadfence_block();
            buf->W_frags[bm][bi][lane] = *reinterpret_cast<const uint2*>(&sm_tile[wave][idx16][grp * 4]);
        }
    }
    __syncthreads();

    // 7. Load V_b = diag(beta) * V ([48, 68] padded FP16 -> 0 bank conflicts!) into sm_k
    __half (*sm_V_f16)[68] = reinterpret_cast<__half (*)[68]>(sm_k);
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

    // 8. Compute U_0 = T @ V_b via Wave64 FP16 MMA -> coalesced float4 U_0_tiles[bc][bm][lane]
    {
        const int bc = wave;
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
                acc = __builtin_mxc_mma_16x16x16f16(a_frag, b_frag, acc);
            }
            buf->U_0_tiles[bc][bm][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        }
    }
}

// ============================================================================
// Stage 2: Single-Wave64-per-CTA (64 threads, ZERO __syncthreads(), ZERO sm_red!)
// Grid: dim3(24, S, 4) = 96 CTAs; each Wave64 owns full S_blk[16][128] (8 v4f = 32 regs)
// ============================================================================
__launch_bounds__(64)
static __global__ void gdn_wy_stage2_1wave_kernel(
    const WyChunkBuf* __restrict__ ws_bufs,
    const float* __restrict__ state_in,
    float* __restrict__ out_f32,
    float* __restrict__ state_out,
    int T, int S, int num_chunks, float scale
) {
    const int h = blockIdx.x;
    const int seq = blockIdx.y;
    const int col_blk = blockIdx.z;
    const int lane = threadIdx.x;      // 0..63 (single Wave64!)
    const int idx16 = lane & 15;
    const int grp = lane >> 4;

    const int col_base = col_blk * 16;
    const size_t head_st_base = ((size_t)seq * 24 + h) * (128 * 128);

    // 8 v4f accumulators = 32 FP32 registers holding full S_blk[16][128]
    v4f s0, s1, s2, s3, s4, s5, s6, s7;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const size_t row_off = head_st_base + (size_t)(col_base + grp * 4 + v) * 128;
        s0[v] = state_in[row_off + 0   + idx16];
        s1[v] = state_in[row_off + 16  + idx16];
        s2[v] = state_in[row_off + 32  + idx16];
        s3[v] = state_in[row_off + 48  + idx16];
        s4[v] = state_in[row_off + 64  + idx16];
        s5[v] = state_in[row_off + 80  + idx16];
        s6[v] = state_in[row_off + 96  + idx16];
        s7[v] = state_in[row_off + 112 + idx16];
    }

    __shared__ __half sm_S[16][132];   // 4224 B (bank-conflict-free!)
    __shared__ __half sm_U_T[16][52];  // 1664 B

    const WyChunkBuf* seq_head_bufs = ws_bufs + ((size_t)seq * 24 + h) * num_chunks;

    for (int cidx = 0; cidx < num_chunks; ++cidx) {
        const WyChunkBuf* buf = seq_head_bufs + cidx;

        // 1. Convert S -> sm_S[16][128] (wave-local, ZERO __syncthreads()!)
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int r = grp * 4 + v;
            sm_S[r][0   + idx16] = __float2half(s0[v]);
            sm_S[r][16  + idx16] = __float2half(s1[v]);
            sm_S[r][32  + idx16] = __float2half(s2[v]);
            sm_S[r][48  + idx16] = __float2half(s3[v]);
            sm_S[r][64  + idx16] = __float2half(s4[v]);
            sm_S[r][80  + idx16] = __float2half(s5[v]);
            sm_S[r][96  + idx16] = __float2half(s6[v]);
            sm_S[r][112 + idx16] = __float2half(s7[v]);
        }
        __threadfence_block();

        // 2. Full WS = W @ S^T ([48, 16]) and QS = Q @ S^T ([16, 16]) in a single wave!
        v4f ws0 = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f ws1 = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f ws2 = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f qs  = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (int bi = 0; bi < 8; ++bi) {
            v2u b_s = pack_h4_aligned(&sm_S[idx16][bi * 16 + grp * 4]);

            v2u a_w0 = u2_to_v2u(buf->W_frags[0][bi][lane]);
            ws0 = __builtin_mxc_mma_16x16x16f16(a_w0, b_s, ws0);

            v2u a_w1 = u2_to_v2u(buf->W_frags[1][bi][lane]);
            ws1 = __builtin_mxc_mma_16x16x16f16(a_w1, b_s, ws1);

            v2u a_w2 = u2_to_v2u(buf->W_frags[2][bi][lane]);
            ws2 = __builtin_mxc_mma_16x16x16f16(a_w2, b_s, ws2);

            v2u a_q  = u2_to_v2u(buf->Q_frags[bi][lane]);
            qs = __builtin_mxc_mma_16x16x16f16(a_q, b_s, qs);
        }

        // 3. U = U_0 - WS -> sm_U_T[16][48] and init out_acc = exp_G_q * QS (ZERO sm_red!)
        const float4 u0_tile = buf->U_0_tiles[col_blk][0][lane];
        const float4 u1_tile = buf->U_0_tiles[col_blk][1][lane];
        const float4 u2_tile = buf->U_0_tiles[col_blk][2][lane];
        const float u0_arr[4] = {u0_tile.x, u0_tile.y, u0_tile.z, u0_tile.w};
        const float u1_arr[4] = {u1_tile.x, u1_tile.y, u1_tile.z, u1_tile.w};
        const float u2_arr[4] = {u2_tile.x, u2_tile.y, u2_tile.z, u2_tile.w};
        v4f out_acc;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int r = grp * 4 + v;
            sm_U_T[idx16][0  + r] = __float2half(u0_arr[v] - ws0[v]);
            sm_U_T[idx16][16 + r] = __float2half(u1_arr[v] - ws1[v]);
            sm_U_T[idx16][32 + r] = __float2half(u2_arr[v] - ws2[v]);
            out_acc[v] = qs[v] * buf->exp_G_q[r];
        }
        __threadfence_block();

        // 4. Update S = exp_G_end * S + U^T @ K_scaled + finish out_acc = out_acc + A_qk @ U
        const float g_end = buf->exp_G_end;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            s0[v] *= g_end; s1[v] *= g_end; s2[v] *= g_end; s3[v] *= g_end;
            s4[v] *= g_end; s5[v] *= g_end; s6[v] *= g_end; s7[v] *= g_end;
        }

        #pragma unroll 1
        for (int bm = 0; bm < 3; ++bm) {
            v2u a_u = pack_h4_aligned(&sm_U_T[idx16][bm * 16 + grp * 4]);

            v2u bk0 = u2_to_v2u(buf->K_frags[bm][0][lane]);
            s0 = __builtin_mxc_mma_16x16x16f16(a_u, bk0, s0);
            v2u bk1 = u2_to_v2u(buf->K_frags[bm][1][lane]);
            s1 = __builtin_mxc_mma_16x16x16f16(a_u, bk1, s1);
            v2u bk2 = u2_to_v2u(buf->K_frags[bm][2][lane]);
            s2 = __builtin_mxc_mma_16x16x16f16(a_u, bk2, s2);
            v2u bk3 = u2_to_v2u(buf->K_frags[bm][3][lane]);
            s3 = __builtin_mxc_mma_16x16x16f16(a_u, bk3, s3);
            v2u bk4 = u2_to_v2u(buf->K_frags[bm][4][lane]);
            s4 = __builtin_mxc_mma_16x16x16f16(a_u, bk4, s4);
            v2u bk5 = u2_to_v2u(buf->K_frags[bm][5][lane]);
            s5 = __builtin_mxc_mma_16x16x16f16(a_u, bk5, s5);
            v2u bk6 = u2_to_v2u(buf->K_frags[bm][6][lane]);
            s6 = __builtin_mxc_mma_16x16x16f16(a_u, bk6, s6);
            v2u bk7 = u2_to_v2u(buf->K_frags[bm][7][lane]);
            s7 = __builtin_mxc_mma_16x16x16f16(a_u, bk7, s7);

            v2u a_aqk = u2_to_v2u(buf->A_qk_frags[bm][lane]);
            out_acc = __builtin_mxc_mma_16x16x16f16(a_aqk, a_u, out_acc);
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

    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const size_t row_off = head_st_base + (size_t)(col_base + grp * 4 + v) * 128;
        state_out[row_off + 0   + idx16] = s0[v];
        state_out[row_off + 16  + idx16] = s1[v];
        state_out[row_off + 32  + idx16] = s2[v];
        state_out[row_off + 48  + idx16] = s3[v];
        state_out[row_off + 64  + idx16] = s4[v];
        state_out[row_off + 80  + idx16] = s5[v];
        state_out[row_off + 96  + idx16] = s6[v];
        state_out[row_off + 112 + idx16] = s7[v];
    }

    if (state_out != state_in) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const size_t row_off = head_st_base + (size_t)(64 + col_base + grp * 4 + v) * 128;
            state_out[row_off + 0   + idx16] = 0.0f;
            state_out[row_off + 16  + idx16] = 0.0f;
            state_out[row_off + 32  + idx16] = 0.0f;
            state_out[row_off + 48  + idx16] = 0.0f;
            state_out[row_off + 64  + idx16] = 0.0f;
            state_out[row_off + 80  + idx16] = 0.0f;
            state_out[row_off + 96  + idx16] = 0.0f;
            state_out[row_off + 112 + idx16] = 0.0f;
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
        gdn_wy_stage2_1wave_kernel<<<dim3(24, S, 4), 64, 0, stream>>>(
            ws_bufs, state_in, out_f32, state_out, T, S, num_chunks, scale
        );
    } else {
        gdn_wave64_8lane_direct_kernel<<<dim3(24, S, 4), 128, 0, stream>>>(
            mixed, g_in, beta_in, state_in, out_f32, state_out, T, S, eps, scale
        );
    }
}
