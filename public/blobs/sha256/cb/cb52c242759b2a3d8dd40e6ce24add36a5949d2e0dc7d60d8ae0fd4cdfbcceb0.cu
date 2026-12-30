#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

namespace xcore_mqa256 {
static constexpr int D_HEAD    = 256;
static constexpr int N_HEADS   = 16;
static constexpr int KV_STRIDE = 264;
static constexpr float LOG2E   = 1.44269504088896340736f;

static __device__ __forceinline__ float reduce_sum_16(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float reduce_sum_32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ bool mask_half_is_valid(const half h) {
    const uint16_t bits = __half_as_ushort(h);
    return (bits & 0x7c00u) != 0x7c00u;
}

static __device__ __forceinline__ uint32_t sanitize_half2_bits(uint32_t w) {
    const uint32_t lo_bad = ((w & 0x7c00u) == 0x7c00u) ? 0x0000ffffu : 0u;
    const uint32_t hi_bad = ((w & 0x7c000000u) == 0x7c000000u) ? 0xffff0000u : 0u;
    return w & ~(lo_bad | hi_bad);
}

static __device__ __forceinline__ uint4 sanitize_u4_f16(uint4 u) {
    u.x = sanitize_half2_bits(u.x);
    u.y = sanitize_half2_bits(u.y);
    u.z = sanitize_half2_bits(u.z);
    u.w = sanitize_half2_bits(u.w);
    return u;
}

static __device__ __forceinline__ void store_vt_pair_18(
        half (&sm_VT)[256][18], int d0, int c_even, const uint4 & vu0, const uint4 & vu1) {
    *reinterpret_cast<uint32_t *>(&sm_VT[d0 + 0][c_even]) = (vu0.x & 0xffffu) | (vu1.x << 16);
    *reinterpret_cast<uint32_t *>(&sm_VT[d0 + 1][c_even]) = (vu0.x >> 16)     | (vu1.x & 0xffff0000u);
    *reinterpret_cast<uint32_t *>(&sm_VT[d0 + 2][c_even]) = (vu0.y & 0xffffu) | (vu1.y << 16);
    *reinterpret_cast<uint32_t *>(&sm_VT[d0 + 3][c_even]) = (vu0.y >> 16)     | (vu1.y & 0xffff0000u);
    *reinterpret_cast<uint32_t *>(&sm_VT[d0 + 4][c_even]) = (vu0.z & 0xffffu) | (vu1.z << 16);
    *reinterpret_cast<uint32_t *>(&sm_VT[d0 + 5][c_even]) = (vu0.z >> 16)     | (vu1.z & 0xffff0000u);
    *reinterpret_cast<uint32_t *>(&sm_VT[d0 + 6][c_even]) = (vu0.w & 0xffffu) | (vu1.w << 16);
    *reinterpret_cast<uint32_t *>(&sm_VT[d0 + 7][c_even]) = (vu0.w >> 16)     | (vu1.w & 0xffff0000u);
}

static __device__ __forceinline__ void store_vt_pair_swiz(
        uint32_t (&sm_VT)[2048], int col, int c_even, const uint4 & vu0, const uint4 & vu1) {
    const int vd     = col >> 1;
    const int h3     = col & 1;
    const int c_pair = c_even >> 1;
    const int g      = c_pair >> 1;
    const int p      = c_pair & 1;
    const int base   = (vd << 7) | (g << 5) | (p ^ h3 ^ (g & 1));
    const int h_hi   = h3 << 3;
    sm_VT[base | (((h_hi | 0) ^ vd) << 1)] = (vu0.x & 0xffffu) | (vu1.x << 16);
    sm_VT[base | (((h_hi | 1) ^ vd) << 1)] = (vu0.x >> 16)     | (vu1.x & 0xffff0000u);
    sm_VT[base | (((h_hi | 2) ^ vd) << 1)] = (vu0.y & 0xffffu) | (vu1.y << 16);
    sm_VT[base | (((h_hi | 3) ^ vd) << 1)] = (vu0.y >> 16)     | (vu1.y & 0xffff0000u);
    sm_VT[base | (((h_hi | 4) ^ vd) << 1)] = (vu0.z & 0xffffu) | (vu1.z << 16);
    sm_VT[base | (((h_hi | 5) ^ vd) << 1)] = (vu0.z >> 16)     | (vu1.z & 0xffff0000u);
    sm_VT[base | (((h_hi | 6) ^ vd) << 1)] = (vu0.w & 0xffffu) | (vu1.w << 16);
    sm_VT[base | (((h_hi | 7) ^ vd) << 1)] = (vu0.w >> 16)     | (vu1.w & 0xffff0000u);
}

// 2-Wave D-Split (128t/CTA: Wave 0 d=0..127, Wave 1 d=128..255) Split-KV FP16 Matrix Core Kernel
static __global__ __launch_bounds__(128) void splitkv_dsplit_mma_128t_kernel(
        const float * __restrict__ q_f32,
        const half * __restrict__ k_f16,
        const half * __restrict__ v_f16,
        const half * __restrict__ mask_f16,
        const int32_t * __restrict__ sparse_idx,
        const int32_t * __restrict__ sparse_cnt,
        const int32_t * __restrict__ kv_max_ptr,
        float * __restrict__ dst_f32,
        float * __restrict__ part_o,
        float * __restrict__ part_m,
        float * __restrict__ part_l,
        int n_q, int n_kv, int n_kv_max, int is_sparse, float scale, int num_splits,
        int64_t q_s1, int64_t q_s2, int64_t q_s3,
        int64_t k_s1, int64_t k_s3, int k_ne3,
        int64_t v_s1, int64_t v_s3, int v_ne3,
        int64_t m_s1, int64_t m_s3, int m_ne3) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);

    const int split_id = blockIdx.x;
    const int qi       = blockIdx.y;
    const int seq      = blockIdx.z;
    if (qi >= n_q) return;

    const int tid    = threadIdx.x;
    const int d_half = tid >> 6; // 0 -> d=0..127, 1 -> d=128..255
    const int lane   = tid & 63;
    const int h      = lane & 15;
    const int g      = lane >> 4;
    const int d_off  = d_half * 128;

    v2u q_frag[8];
    const float * q_ptr = q_f32 + (int64_t) seq * q_s3 + (int64_t) qi * q_s1 + (int64_t) h * q_s2 + d_off;
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        const float4 qf = *reinterpret_cast<const float4 *>(q_ptr + kd * 16 + g * 4);
        half2 h0 = __floats2half2_rn(qf.x * scale, qf.y * scale);
        half2 h1 = __floats2half2_rn(qf.z * scale, qf.w * scale);
        q_frag[kd] = {
            sanitize_half2_bits(*reinterpret_cast<uint32_t *>(&h0)),
            sanitize_half2_bits(*reinterpret_cast<uint32_t *>(&h1))
        };
    }

    v4f o_frag[8];
    #pragma unroll
    for (int vd = 0; vd < 8; ++vd) o_frag[vd] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -1e30f;
    float l_val = 0.0f;

    union SmKV {
        uint4    k[16][32];
        uint32_t vt[2048];
    };
    __shared__ SmKV     sm_kv;
    __shared__ float4   sm_S[2][64];
    __shared__ int32_t  sm_sp_idx[64];
    __shared__ float    sm_mbias[64];

    const half * k_seq = k_f16 + (int64_t) (seq % k_ne3) * k_s3;
    const half * v_seq = v_f16 + (int64_t) (seq % v_ne3) * v_s3;
    const half * m_row = mask_f16 ? (mask_f16 + (int64_t) (seq % m_ne3) * m_s3 + (int64_t) qi * m_s1) : nullptr;

    const int64_t list_id = (int64_t) (mask_f16 ? (seq % m_ne3) : 0) * n_q + qi;
    const int total_steps = is_sparse
        ? sparse_cnt[list_id]
        : (kv_max_ptr ? min(n_kv, kv_max_ptr[seq * n_q + qi]) : n_kv);

    const int steps_per_split = (total_steps + num_splits - 1) / num_splits;
    const int s_start = split_id * steps_per_split;
    const int s_end   = (s_start + steps_per_split < total_steps) ? (s_start + steps_per_split) : total_steps;

    const int32_t * my_sparse = is_sparse ? (sparse_idx + list_id * n_kv_max) : nullptr;
    const int col  = tid & 31;
    const int grp4 = tid >> 5;
    const int c0_even = grp4 * 2;
    const int c1_even = (4 + grp4) * 2;
    const int u4_d_off = d_off >> 3;
    const int u4_g_hi  = g >> 1;
    const int u2_g_lo  = (g & 1) << 1;
    const int vt_b0    = (h >> 3) ^ (g & 1);
    const int vd_off   = d_half << 3;

    for (int s_chunk = s_start; s_chunk < s_end; s_chunk += 64) {
        if (tid < 64) {
            const int s = s_chunk + tid;
            int   kv_i  = -1;
            float mb    = 0.0f;
            if (s < s_end) {
                kv_i = is_sparse ? my_sparse[s] : s;
                if (kv_i >= 0 && kv_i < n_kv) {
                    if (m_row) {
                        const half mh = m_row[kv_i];
                        if (mask_half_is_valid(mh)) mb = __half2float(mh);
                        else kv_i = -1;
                    }
                } else {
                    kv_i = -1;
                }
            }
            sm_sp_idx[tid] = kv_i;
            sm_mbias[tid]  = mb;
        }
        __syncthreads();

        const int rem = s_end - s_chunk;
        const int n_tiles = (rem >= 64) ? 4 : ((rem + 15) >> 4);

        #pragma unroll 1
        for (int t = 0; t < n_tiles; ++t) {
            const int t_off = t << 4;
            const int kv0_0 = sm_sp_idx[t_off + c0_even + 0];
            const int kv1_0 = sm_sp_idx[t_off + c0_even + 1];
            const int kv0_1 = sm_sp_idx[t_off + c1_even + 0];
            const int kv1_1 = sm_sp_idx[t_off + c1_even + 1];

            uint4 ku0_0 = make_uint4(0, 0, 0, 0), ku1_0 = make_uint4(0, 0, 0, 0);
            uint4 vu0_0 = make_uint4(0, 0, 0, 0), vu1_0 = make_uint4(0, 0, 0, 0);
            uint4 ku0_1 = make_uint4(0, 0, 0, 0), ku1_1 = make_uint4(0, 0, 0, 0);
            uint4 vu0_1 = make_uint4(0, 0, 0, 0), vu1_1 = make_uint4(0, 0, 0, 0);

            if (kv0_0 >= 0) {
                ku0_0 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(k_seq + (int64_t) kv0_0 * k_s1)[col]);
                vu0_0 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(v_seq + (int64_t) kv0_0 * v_s1)[col]);
            }
            if (kv1_0 >= 0) {
                ku1_0 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(k_seq + (int64_t) kv1_0 * k_s1)[col]);
                vu1_0 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(v_seq + (int64_t) kv1_0 * v_s1)[col]);
            }
            if (kv0_1 >= 0) {
                ku0_1 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(k_seq + (int64_t) kv0_1 * k_s1)[col]);
                vu0_1 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(v_seq + (int64_t) kv0_1 * v_s1)[col]);
            }
            if (kv1_1 >= 0) {
                ku1_1 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(k_seq + (int64_t) kv1_1 * k_s1)[col]);
                vu1_1 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(v_seq + (int64_t) kv1_1 * v_s1)[col]);
            }

            if (t > 0) __syncthreads();

            sm_kv.k[c0_even + 0][col ^ ((c0_even + 0) & 7)] = ku0_0;
            sm_kv.k[c0_even + 1][col ^ ((c0_even + 1) & 7)] = ku1_0;
            sm_kv.k[c1_even + 0][col ^ ((c1_even + 0) & 7)] = ku0_1;
            sm_kv.k[c1_even + 1][col ^ ((c1_even + 1) & 7)] = ku1_1;
            __syncthreads();

            v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                const int u4_idx = (u4_d_off + (kd << 1) + u4_g_hi) ^ (h & 7);
                const uint32_t * kp = reinterpret_cast<const uint32_t *>(&sm_kv.k[h][u4_idx]) + u2_g_lo;
                v2u k_frag = {kp[0], kp[1]};
                s_acc = __builtin_mxc_mma_16x16x16f16(k_frag, q_frag[kd], s_acc);
            }
            sm_S[d_half][lane] = make_float4(s_acc[0], s_acc[1], s_acc[2], s_acc[3]);
            __syncthreads();

            store_vt_pair_swiz(sm_kv.vt, col, c0_even, vu0_0, vu1_0);
            store_vt_pair_swiz(sm_kv.vt, col, c1_even, vu0_1, vu1_1);

            const float4 s_other = sm_S[1 - d_half][lane];
            const int c0 = t_off + g * 4;
            const bool v0 = (sm_sp_idx[c0 + 0] >= 0);
            const bool v1 = (sm_sp_idx[c0 + 1] >= 0);
            const bool v2 = (sm_sp_idx[c0 + 2] >= 0);
            const bool v3 = (sm_sp_idx[c0 + 3] >= 0);
            const float s0 = v0 ? (s_acc[0] + s_other.x + sm_mbias[c0 + 0]) : -1e30f;
            const float s1 = v1 ? (s_acc[1] + s_other.y + sm_mbias[c0 + 1]) : -1e30f;
            const float s2 = v2 ? (s_acc[2] + s_other.z + sm_mbias[c0 + 2]) : -1e30f;
            const float s3 = v3 ? (s_acc[3] + s_other.w + sm_mbias[c0 + 3]) : -1e30f;

            float lmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffffffffffULL, lmax, 32));
            const float tmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffffffffffULL, lmax, 16));

            v2u p_frag = {0u, 0u};
            if (tmax > -1e29f) {
                const float m_new = (l_val > 0.0f) ? fmaxf(m_val, tmax) : tmax;
                const float alpha = (l_val > 0.0f) ? exp2f((m_val - m_new) * LOG2E) : 0.0f;
                const float p0 = v0 ? exp2f((s0 - m_new) * LOG2E) : 0.0f;
                const float p1 = v1 ? exp2f((s1 - m_new) * LOG2E) : 0.0f;
                const float p2 = v2 ? exp2f((s2 - m_new) * LOG2E) : 0.0f;
                const float p3 = v3 ? exp2f((s3 - m_new) * LOG2E) : 0.0f;
                float lsum = (p0 + p1) + (p2 + p3);
                lsum += __shfl_xor_sync(0xffffffffffffffffULL, lsum, 32);
                lsum += __shfl_xor_sync(0xffffffffffffffffULL, lsum, 16);
                l_val = l_val * alpha + lsum;
                m_val = m_new;

                if (__any_sync(0xffffffffffffffffULL, alpha != 1.0f)) {
                    #pragma unroll
                    for (int vd = 0; vd < 8; ++vd) {
                        o_frag[vd][0] *= alpha; o_frag[vd][1] *= alpha;
                        o_frag[vd][2] *= alpha; o_frag[vd][3] *= alpha;
                    }
                }
                half2 ph0 = __floats2half2_rn(p0, p1), ph1 = __floats2half2_rn(p2, p3);
                p_frag = {*reinterpret_cast<uint32_t *>(&ph0), *reinterpret_cast<uint32_t *>(&ph1)};
            }
            __syncthreads();

            if (tmax > -1e29f) {
                #pragma unroll
                for (int vd = 0; vd < 8; ++vd) {
                    const int vdg = vd_off + vd;
                    const int base = (vdg << 7) | (g << 5) | ((h ^ vdg) << 1);
                    v2u v_frag = {sm_kv.vt[base | vt_b0], sm_kv.vt[base | (vt_b0 ^ 1)]};
                    o_frag[vd] = __builtin_mxc_mma_16x16x16f16(v_frag, p_frag, o_frag[vd]);
                }
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        const float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float * dst_qh = dst_f32 + (((size_t) seq * n_q + qi) * N_HEADS + h) * D_HEAD + d_off;
        #pragma unroll
        for (int vd = 0; vd < 8; ++vd) {
            *reinterpret_cast<float4 *>(dst_qh + vd * 16 + g * 4) =
                make_float4(o_frag[vd][0] * inv, o_frag[vd][1] * inv, o_frag[vd][2] * inv, o_frag[vd][3] * inv);
        }
    } else {
        const size_t base_ml = (((size_t) seq * n_q + qi) * num_splits + split_id) * N_HEADS + h;
        if (d_half == 0 && g == 0) {
            part_m[base_ml] = m_val;
            part_l[base_ml] = l_val;
        }
        if (l_val > 0.0f) {
            float * out_qh = part_o + base_ml * D_HEAD + d_off;
            #pragma unroll
            for (int vd = 0; vd < 8; ++vd) {
                *reinterpret_cast<float4 *>(out_qh + vd * 16 + g * 4) =
                    make_float4(o_frag[vd][0], o_frag[vd][1], o_frag[vd][2], o_frag[vd][3]);
            }
        }
    }
}

static __global__ __launch_bounds__(256) void combine_kernel(
        const float * __restrict__ part_o,
        const float * __restrict__ part_m,
        const float * __restrict__ part_l,
        float * __restrict__ dst_f32,
        int n_q, int num_splits) {
    const int h      = blockIdx.x >> 1;
    const int d_half = blockIdx.x & 1;
    const int d_off  = d_half * 128;
    const int qi     = blockIdx.y;
    const int seq    = blockIdx.z;
    if (qi >= n_q) return;

    const int tid = threadIdx.x;
    const size_t q_base = ((size_t) seq * n_q + qi) * num_splits;

    __shared__ float  sm_w[64];
    __shared__ float  sm_inv_l;
    __shared__ float4 sm_acc[8][32];

    if (tid < 64) {
        float pm = -1e30f;
        float pl = 0.0f;
        if (tid < num_splits) {
            const size_t idx = (q_base + tid) * N_HEADS + h;
            pl = part_l[idx];
            if (pl > 0.0f) pm = part_m[idx];
        }
        float m_max = pm;
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffffffffffULL, m_max, off));
        }
        const float w = (pl > 0.0f && m_max > -1e29f) ? exp2f((pm - m_max) * LOG2E) : 0.0f;
        float lw = pl * w;
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            lw += __shfl_xor_sync(0xffffffffffffffffULL, lw, off);
        }
        sm_w[tid] = w;
        if (tid == 0) sm_inv_l = (lw > 0.0f) ? (1.0f / lw) : 0.0f;
    }
    __syncthreads();

    const int g = tid >> 5;
    const int c = tid & 31;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = g; s < num_splits; s += 8) {
        const float w = sm_w[s];
        if (w > 0.0f) {
            const size_t idx = (q_base + s) * N_HEADS + h;
            const float4 po = reinterpret_cast<const float4 *>(part_o + idx * D_HEAD + d_off)[c];
            acc.x = fmaf(po.x, w, acc.x);
            acc.y = fmaf(po.y, w, acc.y);
            acc.z = fmaf(po.z, w, acc.z);
            acc.w = fmaf(po.w, w, acc.w);
        }
    }
    sm_acc[g][c] = acc;
    __syncthreads();

    if (tid < 32) {
        float4 tot = sm_acc[0][tid];
        #pragma unroll
        for (int k = 1; k < 8; ++k) {
            const float4 a = sm_acc[k][tid];
            tot.x += a.x; tot.y += a.y; tot.z += a.z; tot.w += a.w;
        }
        const float inv_l = sm_inv_l;
        reinterpret_cast<float4 *>(dst_f32 + (((size_t) seq * n_q + qi) * N_HEADS + h) * D_HEAD + d_off)[tid] =
            make_float4(tot.x * inv_l, tot.y * inv_l, tot.z * inv_l, tot.w * inv_l);
    }
}

// Dense Prefill Register-Q FP16 MMA (BR=4 256t or BR=8 512t, 2-step Wave64 shfl + half2 store_vt_pair)
template <int BR>
static __global__ __launch_bounds__(BR * 64) void prefill_mma_br_kernel(
        const float * __restrict__ q_f32,
        const half * __restrict__ k_f16,
        const half * __restrict__ v_f16,
        const half * __restrict__ mask_f16,
        const int32_t * __restrict__ kv_max_br4_ptr,
        int num_br4_blocks,
        float * __restrict__ dst_f32,
        int n_q, int n_kv, float scale,
        int64_t q_s1, int64_t q_s2, int64_t q_s3,
        int64_t k_s1, int64_t k_s3, int k_ne3,
        int64_t v_s1, int64_t v_s3, int v_ne3,
        int64_t m_s1, int64_t m_s3, int m_ne3) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);

    const int q_block = ((int) gridDim.x - 1) - (int) blockIdx.x;
    const int seq     = blockIdx.y;
    const int qi0     = q_block * BR;
    if (qi0 >= n_q) return;

    const int tid   = threadIdx.x;
    const int w     = tid >> 6;
    const int lane  = tid & 63;
    const int h     = lane & 15;
    const int g     = lane >> 4;
    const int qi    = qi0 + w;
    const bool q_ok = (qi < n_q);

    v2u q_frag[16];
    #pragma unroll
    for (int kd = 0; kd < 16; ++kd) {
        if (q_ok) {
            const float4 qf = *reinterpret_cast<const float4 *>(
                q_f32 + (int64_t) seq * q_s3 + (int64_t) qi * q_s1 + (int64_t) h * q_s2 + kd * 16 + g * 4);
            half2 h0 = __floats2half2_rn(qf.x * scale, qf.y * scale);
            half2 h1 = __floats2half2_rn(qf.z * scale, qf.w * scale);
            q_frag[kd] = {
                sanitize_half2_bits(*reinterpret_cast<uint32_t *>(&h0)),
                sanitize_half2_bits(*reinterpret_cast<uint32_t *>(&h1))
            };
        } else {
            q_frag[kd] = {0u, 0u};
        }
    }

    v4f o_frag[16];
    #pragma unroll
    for (int vd = 0; vd < 16; ++vd) o_frag[vd] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -1e30f;
    float l_val = 0.0f;

    __shared__ half    sm_K[16][KV_STRIDE];
    __shared__ half    sm_VT[256][18];
    __shared__ float   sm_mbias[BR][16];
    __shared__ uint8_t sm_mvalid[BR][16];
    __shared__ uint8_t sm_cvalid[16];
    __shared__ int     sm_tile_any;

    const half * k_seq = k_f16 + (int64_t) (seq % k_ne3) * k_s3;
    const half * v_seq = v_f16 + (int64_t) (seq % v_ne3) * v_s3;
    const half * m_seq = mask_f16 ? (mask_f16 + (int64_t) (seq % m_ne3) * m_s3) : nullptr;

    int kv_limit = n_kv;
    if (kv_max_br4_ptr) {
        if constexpr (BR == 4) {
            kv_limit = min(n_kv, kv_max_br4_ptr[seq * num_br4_blocks + q_block]);
        } else {
            const int b0 = q_block * 2;
            int km = kv_max_br4_ptr[seq * num_br4_blocks + b0];
            if (b0 + 1 < num_br4_blocks) {
                km = max(km, kv_max_br4_ptr[seq * num_br4_blocks + b0 + 1]);
            }
            kv_limit = min(n_kv, km);
        }
    }

    for (int kv_base = 0; kv_base < kv_limit; kv_base += 16) {
        if (tid < 16) {
            const int cl   = tid;
            const int kv_i = kv_base + cl;
            uint8_t cv     = 0u;
            #pragma unroll
            for (int ql = 0; ql < BR; ++ql) {
                const int q_i = qi0 + ql;
                uint8_t ok = (q_i < n_q && kv_i < kv_limit) ? 1u : 0u;
                float mv   = 0.0f;
                if (ok && m_seq) {
                    const half mh = m_seq[(int64_t) q_i * m_s1 + kv_i];
                    if (mask_half_is_valid(mh)) mv = __half2float(mh);
                    else ok = 0u;
                }
                sm_mvalid[ql][cl] = ok;
                sm_mbias[ql][cl]  = mv;
                cv |= ok;
            }
            sm_cvalid[cl] = cv;
        }
        if (tid < 64) {
            const uint8_t my_cv = (tid < 16) ? sm_cvalid[tid] : 0u;
            const uint64_t any_mask = __ballot_sync(0xffffffffffffffffULL, my_cv != 0u);
            if (tid == 0) sm_tile_any = (any_mask != 0ULL) ? 1 : 0;
        }
        __syncthreads();

        if (!sm_tile_any) {
            __syncthreads();
            continue;
        }

        if constexpr (BR == 4) {
            const int r_pair = tid >> 5;
            const int col    = tid & 31;
            const int c_even = r_pair * 2;
            const int kv0    = kv_base + c_even;
            const int kv1    = kv0 + 1;
            uint4 ku0 = make_uint4(0, 0, 0, 0), ku1 = make_uint4(0, 0, 0, 0);
            uint4 vu0 = make_uint4(0, 0, 0, 0), vu1 = make_uint4(0, 0, 0, 0);
            if (sm_cvalid[c_even + 0] != 0 && kv0 < kv_limit) {
                ku0 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(k_seq + (int64_t) kv0 * k_s1)[col]);
                vu0 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(v_seq + (int64_t) kv0 * v_s1)[col]);
            }
            if (sm_cvalid[c_even + 1] != 0 && kv1 < kv_limit) {
                ku1 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(k_seq + (int64_t) kv1 * k_s1)[col]);
                vu1 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(v_seq + (int64_t) kv1 * v_s1)[col]);
            }
            reinterpret_cast<uint4 *>(&sm_K[c_even + 0][0])[col] = ku0;
            reinterpret_cast<uint4 *>(&sm_K[c_even + 1][0])[col] = ku1;
            store_vt_pair_18(sm_VT, col * 8, c_even, vu0, vu1);
        } else {
            const int is_v_loader = tid >> 8;
            const int local256    = tid & 255;
            const int r_pair      = local256 >> 5;
            const int col         = local256 & 31;
            const int c_even      = r_pair * 2;
            const int kv0         = kv_base + c_even;
            const int kv1         = kv0 + 1;
            if (!is_v_loader) {
                uint4 ku0 = make_uint4(0, 0, 0, 0), ku1 = make_uint4(0, 0, 0, 0);
                if (sm_cvalid[c_even + 0] != 0 && kv0 < kv_limit) {
                    ku0 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(k_seq + (int64_t) kv0 * k_s1)[col]);
                }
                if (sm_cvalid[c_even + 1] != 0 && kv1 < kv_limit) {
                    ku1 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(k_seq + (int64_t) kv1 * k_s1)[col]);
                }
                reinterpret_cast<uint4 *>(&sm_K[c_even + 0][0])[col] = ku0;
                reinterpret_cast<uint4 *>(&sm_K[c_even + 1][0])[col] = ku1;
            } else {
                uint4 vu0 = make_uint4(0, 0, 0, 0), vu1 = make_uint4(0, 0, 0, 0);
                if (sm_cvalid[c_even + 0] != 0 && kv0 < kv_limit) {
                    vu0 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(v_seq + (int64_t) kv0 * v_s1)[col]);
                }
                if (sm_cvalid[c_even + 1] != 0 && kv1 < kv_limit) {
                    vu1 = sanitize_u4_f16(reinterpret_cast<const uint4 *>(v_seq + (int64_t) kv1 * v_s1)[col]);
                }
                store_vt_pair_18(sm_VT, col * 8, c_even, vu0, vu1);
            }
        }
        __syncthreads();

        if (q_ok) {
            v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kd = 0; kd < 16; ++kd) {
                const uint32_t * kp = reinterpret_cast<const uint32_t *>(&sm_K[h][kd * 16 + g * 4]);
                v2u k_frag = {kp[0], kp[1]};
                s_acc = __builtin_mxc_mma_16x16x16f16(k_frag, q_frag[kd], s_acc);
            }

            const int c0  = g * 4;
            const bool v0 = sm_mvalid[w][c0 + 0], v1 = sm_mvalid[w][c0 + 1];
            const bool v2 = sm_mvalid[w][c0 + 2], v3 = sm_mvalid[w][c0 + 3];
            const float s0 = v0 ? (s_acc[0] + sm_mbias[w][c0 + 0]) : -1e30f;
            const float s1 = v1 ? (s_acc[1] + sm_mbias[w][c0 + 1]) : -1e30f;
            const float s2 = v2 ? (s_acc[2] + sm_mbias[w][c0 + 2]) : -1e30f;
            const float s3 = v3 ? (s_acc[3] + sm_mbias[w][c0 + 3]) : -1e30f;

            float lmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffffffffffULL, lmax, 32));
            const float tmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffffffffffULL, lmax, 16));

            if (tmax > -1e29f) {
                const float m_new = (l_val > 0.0f) ? fmaxf(m_val, tmax) : tmax;
                const float alpha = (l_val > 0.0f) ? exp2f((m_val - m_new) * LOG2E) : 0.0f;
                const float p0 = v0 ? exp2f((s0 - m_new) * LOG2E) : 0.0f;
                const float p1 = v1 ? exp2f((s1 - m_new) * LOG2E) : 0.0f;
                const float p2 = v2 ? exp2f((s2 - m_new) * LOG2E) : 0.0f;
                const float p3 = v3 ? exp2f((s3 - m_new) * LOG2E) : 0.0f;

                float lsum = (p0 + p1) + (p2 + p3);
                lsum += __shfl_xor_sync(0xffffffffffffffffULL, lsum, 32);
                lsum += __shfl_xor_sync(0xffffffffffffffffULL, lsum, 16);

                l_val = l_val * alpha + lsum;
                m_val = m_new;

                if (__any_sync(0xffffffffffffffffULL, alpha != 1.0f)) {
                    #pragma unroll
                    for (int vd = 0; vd < 16; ++vd) {
                        o_frag[vd][0] *= alpha; o_frag[vd][1] *= alpha;
                        o_frag[vd][2] *= alpha; o_frag[vd][3] *= alpha;
                    }
                }

                half2 ph0 = __floats2half2_rn(p0, p1);
                half2 ph1 = __floats2half2_rn(p2, p3);
                v2u p_frag = {*reinterpret_cast<uint32_t *>(&ph0), *reinterpret_cast<uint32_t *>(&ph1)};

                #pragma unroll
                for (int vd = 0; vd < 16; ++vd) {
                    const uint32_t * vp = reinterpret_cast<const uint32_t *>(&sm_VT[vd * 16 + h][g * 4]);
                    v2u v_frag = {vp[0], vp[1]};
                    o_frag[vd] = __builtin_mxc_mma_16x16x16f16(v_frag, p_frag, o_frag[vd]);
                }
            }
        }
        __syncthreads();
    }

    if (q_ok) {
        const float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float * dst_qh = dst_f32 + (((size_t) seq * n_q + qi) * N_HEADS + h) * D_HEAD;
        #pragma unroll
        for (int vd = 0; vd < 16; ++vd) {
            *reinterpret_cast<float4 *>(dst_qh + vd * 16 + g * 4) =
                make_float4(o_frag[vd][0] * inv, o_frag[vd][1] * inv, o_frag[vd][2] * inv, o_frag[vd][3] * inv);
        }
    }
}


} // namespace xcore_mqa256

// Production v4.2 MQA256 dispatcher (NemoChonk DSA 8 layers: H=16, D=256, F16 K/V, F16 mask)
// Hotspots:
// - pp2048@d16k sparse (is_sparse=1, k=2048, has_mask=1): 105.8 ms (10.45% of pp2048_d16k)!
//   Currently splitkv_dsplit_mma_128t_kernel launches g=(1,2048,1) b=(128,1) — each query CTA
//   independently rereads K/V with heavy sm_VT transpose & per-16-step sync overhead!
// - pp2048@d0 dense (is_sparse=0, has_mask=1): prefill_mma_br_kernel<8>, 33.8 ms.
void launch_mqa256_xcore(
    const float* q_f32, const half* k_f16, const half* v_f16, const half* mask_f16,
    const int32_t* sparse_idx, const int32_t* sparse_cnt, float* dst_f32,
    void* workspace, size_t workspace_bytes,
    int n_q, int n_kv, int n_kv_max, int n_seq, int is_sparse, float scale, cudaStream_t stream
) {
    (void)workspace_bytes;
    using namespace xcore_mqa256;
    const int64_t q_s1 = (int64_t)N_HEADS * D_HEAD;
    const int64_t q_s2 = D_HEAD;
    const int64_t q_s3 = (int64_t)n_q * q_s1;
    const int64_t k_s1 = D_HEAD;
    const int64_t k_s3 = (int64_t)n_kv * D_HEAD;
    const int64_t v_s1 = D_HEAD;
    const int64_t v_s3 = (int64_t)n_kv * D_HEAD;
    const int64_t m_s1 = n_kv;
    const int64_t m_s3 = (int64_t)n_q * n_kv;

    if (!is_sparse && n_q >= 16) {
        const int num_br4_blocks = (n_q + 3) / 4;
        if (n_q * n_seq >= 448) {
            const int num_br8_blocks = (n_q + 7) / 8;
            prefill_mma_br_kernel<8><<<dim3(num_br8_blocks, n_seq, 1), 512, 0, stream>>>(
                q_f32, k_f16, v_f16, mask_f16, nullptr, num_br4_blocks, dst_f32,
                n_q, n_kv, scale, q_s1, q_s2, q_s3, k_s1, k_s3, n_seq, v_s1, v_s3, n_seq, m_s1, m_s3, n_seq);
        } else {
            prefill_mma_br_kernel<4><<<dim3(num_br4_blocks, n_seq, 1), 256, 0, stream>>>(
                q_f32, k_f16, v_f16, mask_f16, nullptr, num_br4_blocks, dst_f32,
                n_q, n_kv, scale, q_s1, q_s2, q_s3, k_s1, k_s3, n_seq, v_s1, v_s3, n_seq, m_s1, m_s3, n_seq);
        }
        return;
    }

    const int total_q = n_q * n_seq;
    const int eff_steps = is_sparse ? n_kv_max : n_kv;
    int num_splits = 1;
    if (total_q < 112 && eff_steps >= 64) {
        int desired = 1;
        if (total_q == 1) desired = 56;
        else if (total_q == 2) desired = 64;
        else if (total_q <= 4) desired = 32;
        else if (total_q <= 8) desired = 16;
        else if (total_q <= 16) desired = 8;
        else desired = (112 + total_q - 1) / total_q;
        const int max_by_steps = eff_steps / 32;
        if (desired > max_by_steps) desired = max_by_steps;
        if (desired > 64) desired = 64;
        if (desired < 1) desired = 1;
        num_splits = desired;
    }

    float* part_o = nullptr;
    float* part_m = nullptr;
    float* part_l = nullptr;
    if (num_splits > 1) {
        const size_t n_ml = (size_t)total_q * num_splits * N_HEADS;
        part_o = reinterpret_cast<float*>(workspace);
        part_m = part_o + n_ml * D_HEAD;
        part_l = part_m + n_ml;
    }

    splitkv_dsplit_mma_128t_kernel<<<dim3(num_splits, n_q, n_seq), 128, 0, stream>>>(
        q_f32, k_f16, v_f16, mask_f16, sparse_idx, sparse_cnt, nullptr,
        dst_f32, part_o, part_m, part_l,
        n_q, n_kv, n_kv_max, is_sparse, scale, num_splits,
        q_s1, q_s2, q_s3, k_s1, k_s3, n_seq, v_s1, v_s3, n_seq, m_s1, m_s3, n_seq);

    if (num_splits > 1) {
        combine_kernel<<<dim3(N_HEADS * 2, n_q, n_seq), 256, 0, stream>>>(
            part_o, part_m, part_l, dst_f32, n_q, num_splits);
    }
}
