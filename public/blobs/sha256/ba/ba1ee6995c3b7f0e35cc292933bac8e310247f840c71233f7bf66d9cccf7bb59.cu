#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

using v2u = __NATIVE_VECTOR__(2, uint32_t);
using v4f = __NATIVE_VECTOR__(4, float);

static constexpr float LO_SCALE = 2048.0f;
static constexpr float LO_INV_SCALE = 1.0f / 2048.0f;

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

static __device__ __forceinline__ void split_f32_to_h_scaled(float x, __half& hi, __half& lo_s) {
    hi = __float2half_rn(x);
    lo_s = __float2half_rn((x - __half2float(hi)) * LO_SCALE);
}

static __device__ __forceinline__ void split_f2_to_u32_scaled(float x, float y, uint32_t& hi_u, uint32_t& lo_u) {
    __half2 hi = __floats2half2_rn(x, y);
    float2 hf = __half22float2(hi);
    __half2 lo_s = __floats2half2_rn((x - hf.x) * LO_SCALE, (y - hf.y) * LO_SCALE);
    hi_u = *reinterpret_cast<const uint32_t*>(&hi);
    lo_u = *reinterpret_cast<const uint32_t*>(&lo_s);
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
// Chunked WY Representation with FTZ-Safe 21-bit Scaled-Lo FP16 MMA
// lo_s = (x - half(x)) * 2048.0f -> ALWAYS normal FP16 (never FTZ'd by MMA!)
// ============================================================================
struct alignas(128) WyChunkBuf {
    __half W_hi[48 * 128];
    __half W_lo[48 * 128];
    __half K_scaled_T_hi[128 * 48];
    __half K_scaled_T_lo[128 * 48];
    __half Q_norm_hi[16 * 128];
    __half Q_norm_lo[16 * 128];
    __half A_qk_hi[16 * 48];
    __half A_qk_lo[16 * 48];
    float  U_0[48 * 64];
    float  exp_G_q[16];
    float  exp_G_end;
    float  _pad[15];
};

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

    __shared__ __half sm_k_hi[48][128];
    __shared__ __half sm_k_lo[48][128];
    __shared__ __half sm_q_hi[16][128];
    __shared__ __half sm_q_lo[16][128];
    __shared__ float  sm_L[48][48];
    __shared__ float  sm_T[48][48];
    __shared__ float  sm_M[16][16];
    __shared__ float  sm_beta[48];
    __shared__ float  sm_G[48];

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

        uint32_t hi01, lo01, hi23, lo23;
        split_f2_to_u32_scaled(v.x, v.y, hi01, lo01);
        split_f2_to_u32_scaled(v.z, v.w, hi23, lo23);
        uint2 p_hi = make_uint2(hi01, hi23);
        uint2 p_lo = make_uint2(lo01, lo23);
        if (is_q) {
            reinterpret_cast<uint2*>(sm_q_hi[lt])[hlane] = p_hi;
            reinterpret_cast<uint2*>(sm_q_lo[lt])[hlane] = p_lo;
            reinterpret_cast<uint2*>(buf->Q_norm_hi + lt * 128)[hlane] = p_hi;
            reinterpret_cast<uint2*>(buf->Q_norm_lo + lt * 128)[hlane] = p_lo;
        } else {
            reinterpret_cast<uint2*>(sm_k_hi[vec_id])[hlane] = p_hi;
            reinterpret_cast<uint2*>(sm_k_lo[vec_id])[hlane] = p_lo;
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

    // Write K_scaled_T_hi/lo[128][48] BEFORE scaling sm_k
    for (int it = 0; it < 6; ++it) {
        const int idx = tid + it * 256;
        const int i = idx / 12;
        const int m4 = (idx - i * 12) * 4;
        float k0 = fmaf(__half2float(sm_k_lo[m4 + 0][i]), LO_INV_SCALE, __half2float(sm_k_hi[m4 + 0][i])) * expf(G_end - sm_G[m4 + 0]);
        float k1 = fmaf(__half2float(sm_k_lo[m4 + 1][i]), LO_INV_SCALE, __half2float(sm_k_hi[m4 + 1][i])) * expf(G_end - sm_G[m4 + 1]);
        float k2 = fmaf(__half2float(sm_k_lo[m4 + 2][i]), LO_INV_SCALE, __half2float(sm_k_hi[m4 + 2][i])) * expf(G_end - sm_G[m4 + 2]);
        float k3 = fmaf(__half2float(sm_k_lo[m4 + 3][i]), LO_INV_SCALE, __half2float(sm_k_hi[m4 + 3][i])) * expf(G_end - sm_G[m4 + 3]);
        uint32_t hi01, lo01, hi23, lo23;
        split_f2_to_u32_scaled(k0, k1, hi01, lo01);
        split_f2_to_u32_scaled(k2, k3, hi23, lo23);
        reinterpret_cast<uint2*>(buf->K_scaled_T_hi + i * 48 + m4)[0] = make_uint2(hi01, hi23);
        reinterpret_cast<uint2*>(buf->K_scaled_T_lo + i * 48 + m4)[0] = make_uint2(lo01, lo23);
    }

    // K @ K^T and Q @ K^T via FTZ-safe 21-bit scaled-lo FP16 MMA
    if (wave < 3) {
        const int bi_list[3][2] = {{0, 2}, {1, 2}, {1, 2}};
        const int bj_list[3][2] = {{0, 0}, {0, 1}, {1, 2}};
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int bi = bi_list[wave][t];
            const int bj = bj_list[wave][t];
            v4f acc_hi = {0.0f, 0.0f, 0.0f, 0.0f};
            v4f acc_lo = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int bk = 0; bk < 8; ++bk) {
                const int k_off = bk * 16 + grp * 4;
                v2u a_hi = pack_h4_aligned(&sm_k_hi[bi * 16 + idx16][k_off]);
                v2u a_lo = pack_h4_aligned(&sm_k_lo[bi * 16 + idx16][k_off]);
                v2u b_hi = pack_h4_aligned(&sm_k_hi[bj * 16 + idx16][k_off]);
                v2u b_lo = pack_h4_aligned(&sm_k_lo[bj * 16 + idx16][k_off]);
                acc_hi = __builtin_mxc_mma_16x16x16f16(b_hi, a_hi, acc_hi);
                acc_lo = __builtin_mxc_mma_16x16x16f16(b_lo, a_hi, acc_lo);
                acc_lo = __builtin_mxc_mma_16x16x16f16(b_hi, a_lo, acc_lo);
            }
            const int col_j = bj * 16 + idx16;
            const float Gj = sm_G[col_j];
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int row_m = bi * 16 + grp * 4 + v;
                float val = 0.0f;
                if (row_m > col_j) {
                    float dot = fmaf(acc_lo[v], LO_INV_SCALE, acc_hi[v]);
                    val = sm_beta[row_m] * expf(sm_G[row_m] - Gj) * dot;
                } else if (row_m == col_j) {
                    val = 1.0f;
                }
                sm_L[row_m][col_j] = val;
            }
        }
    } else {
        #pragma unroll
        for (int bj = 0; bj < 3; ++bj) {
            v4f acc_hi = {0.0f, 0.0f, 0.0f, 0.0f};
            v4f acc_lo = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int bk = 0; bk < 8; ++bk) {
                const int k_off = bk * 16 + grp * 4;
                v2u a_hi = pack_h4_aligned(&sm_q_hi[idx16][k_off]);
                v2u a_lo = pack_h4_aligned(&sm_q_lo[idx16][k_off]);
                v2u b_hi = pack_h4_aligned(&sm_k_hi[bj * 16 + idx16][k_off]);
                v2u b_lo = pack_h4_aligned(&sm_k_lo[bj * 16 + idx16][k_off]);
                acc_hi = __builtin_mxc_mma_16x16x16f16(b_hi, a_hi, acc_hi);
                acc_lo = __builtin_mxc_mma_16x16x16f16(b_lo, a_hi, acc_lo);
                acc_lo = __builtin_mxc_mma_16x16x16f16(b_hi, a_lo, acc_lo);
            }
            const int col_j = bj * 16 + idx16;
            const float Gj = sm_G[col_j];
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int lt = grp * 4 + v;
                const int max_j = lt * 3 + 2;
                float val = 0.0f;
                if (lt < B_cur && col_j <= max_j) {
                    float dot = fmaf(acc_lo[v], LO_INV_SCALE, acc_hi[v]);
                    val = expf(sm_G[max_j] - Gj) * dot;
                }
                __half hi, lo_s;
                split_f32_to_h_scaled(val, hi, lo_s);
                buf->A_qk_hi[lt * 48 + col_j] = hi;
                buf->A_qk_lo[lt * 48 + col_j] = lo_s;
            }
        }
    }
    __syncthreads();

    // Invert 48x48 unit lower-triangular L in exact FP32 -> sm_T[48][48]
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

    // Split sm_T (FP32) -> sm_T_hi + sm_T_lo_s
    __half (*sm_T_hi)[48] = reinterpret_cast<__half (*)[48]>(sm_L);
    __half (*sm_T_lo)[48] = reinterpret_cast<__half (*)[48]>(reinterpret_cast<char*>(sm_L) + 4608);
    for (int idx = tid; idx < 48 * 24; idx += 256) {
        const int m = idx / 24;
        const int p2 = (idx - m * 24) * 2;
        uint32_t hi_u, lo_u;
        split_f2_to_u32_scaled(sm_T[m][p2], sm_T[m][p2 + 1], hi_u, lo_u);
        *reinterpret_cast<uint32_t*>(&sm_T_hi[m][p2]) = hi_u;
        *reinterpret_cast<uint32_t*>(&sm_T_lo[m][p2]) = lo_u;
    }

    // Scale sm_k by beta[m] * exp(G[m]) -> K_bg_hi/lo_s
    for (int idx = tid; idx < 48 * 64; idx += 256) {
        const int m = idx >> 6;
        const int i2 = (idx & 63) * 2;
        const float sc = sm_beta[m] * expf(sm_G[m]);
        float2 fhi = __half22float2(*reinterpret_cast<const __half2*>(&sm_k_hi[m][i2]));
        float2 flo = __half22float2(*reinterpret_cast<const __half2*>(&sm_k_lo[m][i2]));
        float x = fmaf(flo.x, LO_INV_SCALE, fhi.x) * sc;
        float y = fmaf(flo.y, LO_INV_SCALE, fhi.y) * sc;
        uint32_t hi_u, lo_u;
        split_f2_to_u32_scaled(x, y, hi_u, lo_u);
        *reinterpret_cast<uint32_t*>(&sm_k_hi[m][i2]) = hi_u;
        *reinterpret_cast<uint32_t*>(&sm_k_lo[m][i2]) = lo_u;
    }
    __syncthreads();

    // W = T @ K_bg via FTZ-safe 21-bit scaled-lo FP16 MMA
    #pragma unroll
    for (int bi_off = 0; bi_off < 2; ++bi_off) {
        const int bi = wave * 2 + bi_off;
        #pragma unroll
        for (int bm = 0; bm < 3; ++bm) {
            v4f acc_hi = {0.0f, 0.0f, 0.0f, 0.0f};
            v4f acc_lo = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int bp = 0; bp <= bm; ++bp) {
                const int p_off = bp * 16 + grp * 4;
                v2u a_hi = pack_h4_aligned(&sm_T_hi[bm * 16 + idx16][p_off]);
                v2u a_lo = pack_h4_aligned(&sm_T_lo[bm * 16 + idx16][p_off]);
                v2u b_hi = pack_4_halves(
                    sm_k_hi[p_off + 0][bi * 16 + idx16],
                    sm_k_hi[p_off + 1][bi * 16 + idx16],
                    sm_k_hi[p_off + 2][bi * 16 + idx16],
                    sm_k_hi[p_off + 3][bi * 16 + idx16]
                );
                v2u b_lo = pack_4_halves(
                    sm_k_lo[p_off + 0][bi * 16 + idx16],
                    sm_k_lo[p_off + 1][bi * 16 + idx16],
                    sm_k_lo[p_off + 2][bi * 16 + idx16],
                    sm_k_lo[p_off + 3][bi * 16 + idx16]
                );
                acc_hi = __builtin_mxc_mma_16x16x16f16(b_hi, a_hi, acc_hi);
                acc_lo = __builtin_mxc_mma_16x16x16f16(b_lo, a_hi, acc_lo);
                acc_lo = __builtin_mxc_mma_16x16x16f16(b_hi, a_lo, acc_lo);
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                float wv = fmaf(acc_lo[v], LO_INV_SCALE, acc_hi[v]);
                __half hi, lo_s;
                split_f32_to_h_scaled(wv, hi, lo_s);
                const int off = (bm * 16 + grp * 4 + v) * 128 + bi * 16 + idx16;
                buf->W_hi[off] = hi;
                buf->W_lo[off] = lo_s;
            }
        }
    }
    __syncthreads();

    // Exact FP32 U_0 = T @ V_b
    float (*sm_V_f32)[64] = reinterpret_cast<float (*)[64]>(sm_k_hi);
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
        sm_V_f32[m][c] = val;
    }
    __syncthreads();

    for (int idx = tid; idx < 48 * 64; idx += 256) {
        const int m = idx >> 6;
        const int c = idx & 63;
        float s = 0.0f;
        for (int p = 0; p <= m; ++p) {
            s = fmaf(sm_T[m][p], sm_V_f32[p][c], s);
        }
        buf->U_0[m * 64 + c] = s;
    }
}

// ============================================================================
// Stage 2: Chunked State Recurrence + Output via FTZ-Safe 21-bit FP16 MMA
// ============================================================================
__launch_bounds__(128)
static __global__ void gdn_wy_stage2_recurrence_kernel(
    const WyChunkBuf* __restrict__ ws_bufs,
    const float* __restrict__ state_in,
    float* __restrict__ out_f32,
    float* __restrict__ state_out,
    int T, int S, int num_chunks, float scale
) {
    const int h = blockIdx.x;
    const int seq = blockIdx.y;
    const int col_blk = blockIdx.z;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int idx16 = lane & 15;
    const int grp = lane >> 4;

    const int col_base = col_blk * 16;
    const int i_base = wave * 64;
    const size_t head_st_base = ((size_t)seq * 24 + h) * (128 * 128);

    v4f s0, s1, s2, s3;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const size_t row_off = head_st_base + (size_t)(col_base + grp * 4 + v) * 128 + i_base;
        s0[v] = state_in[row_off + 0  + idx16];
        s1[v] = state_in[row_off + 16 + idx16];
        s2[v] = state_in[row_off + 32 + idx16];
        s3[v] = state_in[row_off + 48 + idx16];
    }

    __shared__ __half sm_S_hi[2][16][68];
    __shared__ __half sm_S_lo[2][16][68];
    __shared__ float  sm_red[64][16];
    __shared__ __half sm_U_T_hi[16][52];
    __shared__ __half sm_U_T_lo[16][52];

    const WyChunkBuf* seq_head_bufs = ws_bufs + ((size_t)seq * 24 + h) * num_chunks;

    for (int cidx = 0; cidx < num_chunks; ++cidx) {
        const WyChunkBuf* buf = seq_head_bufs + cidx;

        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int r = grp * 4 + v;
            __half h0, l0, h1, l1, h2, l2, h3, l3;
            split_f32_to_h_scaled(s0[v], h0, l0);
            split_f32_to_h_scaled(s1[v], h1, l1);
            split_f32_to_h_scaled(s2[v], h2, l2);
            split_f32_to_h_scaled(s3[v], h3, l3);
            sm_S_hi[wave][r][0  + idx16] = h0; sm_S_lo[wave][r][0  + idx16] = l0;
            sm_S_hi[wave][r][16 + idx16] = h1; sm_S_lo[wave][r][16 + idx16] = l1;
            sm_S_hi[wave][r][32 + idx16] = h2; sm_S_lo[wave][r][32 + idx16] = l2;
            sm_S_hi[wave][r][48 + idx16] = h3; sm_S_lo[wave][r][48 + idx16] = l3;
        }
        __syncthreads();

        v4f ws0 = {0.0f, 0.0f, 0.0f, 0.0f}, ws0_lo = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f ws1 = {0.0f, 0.0f, 0.0f, 0.0f}, ws1_lo = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f ws2 = {0.0f, 0.0f, 0.0f, 0.0f}, ws2_lo = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f qs  = {0.0f, 0.0f, 0.0f, 0.0f}, qs_lo  = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int k_off = it * 16 + grp * 4;
            v2u bs_hi = pack_h4_aligned(&sm_S_hi[wave][idx16][k_off]);
            v2u bs_lo = pack_h4_aligned(&sm_S_lo[wave][idx16][k_off]);

            {
                const int off0 = (0 + idx16) * 128 + i_base + k_off;
                v2u aw_hi = pack_h4_aligned(&buf->W_hi[off0]);
                v2u aw_lo = pack_h4_aligned(&buf->W_lo[off0]);
                ws0    = __builtin_mxc_mma_16x16x16f16(bs_hi, aw_hi, ws0);
                ws0_lo = __builtin_mxc_mma_16x16x16f16(bs_lo, aw_hi, ws0_lo);
                ws0_lo = __builtin_mxc_mma_16x16x16f16(bs_hi, aw_lo, ws0_lo);
            }
            {
                const int off1 = (16 + idx16) * 128 + i_base + k_off;
                v2u aw_hi = pack_h4_aligned(&buf->W_hi[off1]);
                v2u aw_lo = pack_h4_aligned(&buf->W_lo[off1]);
                ws1    = __builtin_mxc_mma_16x16x16f16(bs_hi, aw_hi, ws1);
                ws1_lo = __builtin_mxc_mma_16x16x16f16(bs_lo, aw_hi, ws1_lo);
                ws1_lo = __builtin_mxc_mma_16x16x16f16(bs_hi, aw_lo, ws1_lo);
            }
            {
                const int off2 = (32 + idx16) * 128 + i_base + k_off;
                v2u aw_hi = pack_h4_aligned(&buf->W_hi[off2]);
                v2u aw_lo = pack_h4_aligned(&buf->W_lo[off2]);
                ws2    = __builtin_mxc_mma_16x16x16f16(bs_hi, aw_hi, ws2);
                ws2_lo = __builtin_mxc_mma_16x16x16f16(bs_lo, aw_hi, ws2_lo);
                ws2_lo = __builtin_mxc_mma_16x16x16f16(bs_hi, aw_lo, ws2_lo);
            }
            {
                const int offq = idx16 * 128 + i_base + k_off;
                v2u aq_hi = pack_h4_aligned(&buf->Q_norm_hi[offq]);
                v2u aq_lo = pack_h4_aligned(&buf->Q_norm_lo[offq]);
                qs    = __builtin_mxc_mma_16x16x16f16(bs_hi, aq_hi, qs);
                qs_lo = __builtin_mxc_mma_16x16x16f16(bs_lo, aq_hi, qs_lo);
                qs_lo = __builtin_mxc_mma_16x16x16f16(bs_hi, aq_lo, qs_lo);
            }
        }

        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            ws0[v] = fmaf(ws0_lo[v], LO_INV_SCALE, ws0[v]);
            ws1[v] = fmaf(ws1_lo[v], LO_INV_SCALE, ws1[v]);
            ws2[v] = fmaf(ws2_lo[v], LO_INV_SCALE, ws2[v]);
            qs[v]  = fmaf(qs_lo[v],  LO_INV_SCALE, qs[v]);
        }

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
                __half h0, l0, h1, l1, h2, l2;
                split_f32_to_h_scaled(u0, h0, l0);
                split_f32_to_h_scaled(u1, h1, l1);
                split_f32_to_h_scaled(u2, h2, l2);
                sm_U_T_hi[idx16][0  + r] = h0; sm_U_T_lo[idx16][0  + r] = l0;
                sm_U_T_hi[idx16][16 + r] = h1; sm_U_T_lo[idx16][16 + r] = l1;
                sm_U_T_hi[idx16][32 + r] = h2; sm_U_T_lo[idx16][32 + r] = l2;
                out_acc[v] = (qs[v] + sm_red[48 + r][idx16]) * buf->exp_G_q[r];
            }
        }
        __syncthreads();

        const float g_end = buf->exp_G_end;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            s0[v] *= g_end; s1[v] *= g_end; s2[v] *= g_end; s3[v] *= g_end;
        }

        v4f s0_lo = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f s1_lo = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f s2_lo = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f s3_lo = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int bm = 0; bm < 3; ++bm) {
            const int m_off = bm * 16 + grp * 4;
            v2u au_hi = pack_h4_aligned(&sm_U_T_hi[idx16][m_off]);
            v2u au_lo = pack_h4_aligned(&sm_U_T_lo[idx16][m_off]);

            {
                const int off0 = (i_base + 0 + idx16) * 48 + m_off;
                v2u bk_hi = pack_h4_aligned(&buf->K_scaled_T_hi[off0]);
                v2u bk_lo = pack_h4_aligned(&buf->K_scaled_T_lo[off0]);
                s0    = __builtin_mxc_mma_16x16x16f16(bk_hi, au_hi, s0);
                s0_lo = __builtin_mxc_mma_16x16x16f16(bk_lo, au_hi, s0_lo);
                s0_lo = __builtin_mxc_mma_16x16x16f16(bk_hi, au_lo, s0_lo);
            }
            {
                const int off1 = (i_base + 16 + idx16) * 48 + m_off;
                v2u bk_hi = pack_h4_aligned(&buf->K_scaled_T_hi[off1]);
                v2u bk_lo = pack_h4_aligned(&buf->K_scaled_T_lo[off1]);
                s1    = __builtin_mxc_mma_16x16x16f16(bk_hi, au_hi, s1);
                s1_lo = __builtin_mxc_mma_16x16x16f16(bk_lo, au_hi, s1_lo);
                s1_lo = __builtin_mxc_mma_16x16x16f16(bk_hi, au_lo, s1_lo);
            }
            {
                const int off2 = (i_base + 32 + idx16) * 48 + m_off;
                v2u bk_hi = pack_h4_aligned(&buf->K_scaled_T_hi[off2]);
                v2u bk_lo = pack_h4_aligned(&buf->K_scaled_T_lo[off2]);
                s2    = __builtin_mxc_mma_16x16x16f16(bk_hi, au_hi, s2);
                s2_lo = __builtin_mxc_mma_16x16x16f16(bk_lo, au_hi, s2_lo);
                s2_lo = __builtin_mxc_mma_16x16x16f16(bk_hi, au_lo, s2_lo);
            }
            {
                const int off3 = (i_base + 48 + idx16) * 48 + m_off;
                v2u bk_hi = pack_h4_aligned(&buf->K_scaled_T_hi[off3]);
                v2u bk_lo = pack_h4_aligned(&buf->K_scaled_T_lo[off3]);
                s3    = __builtin_mxc_mma_16x16x16f16(bk_hi, au_hi, s3);
                s3_lo = __builtin_mxc_mma_16x16x16f16(bk_lo, au_hi, s3_lo);
                s3_lo = __builtin_mxc_mma_16x16x16f16(bk_hi, au_lo, s3_lo);
            }
        }

        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            s0[v] = fmaf(s0_lo[v], LO_INV_SCALE, s0[v]);
            s1[v] = fmaf(s1_lo[v], LO_INV_SCALE, s1[v]);
            s2[v] = fmaf(s2_lo[v], LO_INV_SCALE, s2[v]);
            s3[v] = fmaf(s3_lo[v], LO_INV_SCALE, s3[v]);
        }

        if (wave == 0) {
            v4f out_lo = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int bm = 0; bm < 3; ++bm) {
                const int m_off = bm * 16 + grp * 4;
                v2u a_hi = pack_h4_aligned(&buf->A_qk_hi[idx16 * 48 + m_off]);
                v2u a_lo = pack_h4_aligned(&buf->A_qk_lo[idx16 * 48 + m_off]);
                v2u b_hi = pack_h4_aligned(&sm_U_T_hi[idx16][m_off]);
                v2u b_lo = pack_h4_aligned(&sm_U_T_lo[idx16][m_off]);
                out_acc = __builtin_mxc_mma_16x16x16f16(b_hi, a_hi, out_acc);
                out_lo  = __builtin_mxc_mma_16x16x16f16(b_lo, a_hi, out_lo);
                out_lo  = __builtin_mxc_mma_16x16x16f16(b_hi, a_lo, out_lo);
            }
            const int t_base = cidx * 16;
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int t = t_base + grp * 4 + v;
                if (t < T) {
                    const size_t ts = (size_t)seq * T + t;
                    out_f32[(ts * 24 + h) * 64 + col_base + idx16] = fmaf(out_lo[v], LO_INV_SCALE, out_acc[v]) * scale;
                }
            }
        }
    }

    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const size_t row_off = head_st_base + (size_t)(col_base + grp * 4 + v) * 128 + i_base;
        state_out[row_off + 0  + idx16] = s0[v];
        state_out[row_off + 16 + idx16] = s1[v];
        state_out[row_off + 32 + idx16] = s2[v];
        state_out[row_off + 48 + idx16] = s3[v];
    }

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
