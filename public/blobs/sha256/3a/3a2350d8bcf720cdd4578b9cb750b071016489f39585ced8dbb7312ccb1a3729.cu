#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// v3:
// 1) Sparse & small dense: 2-Wave D-Split Split-KV FP16 MMA (Wave 0 loads K & owns d=0..127,
//    Wave 1 loads V & owns d=128..255) with exact 56-AP multiple splits (56/56/14/7 for n_q=1/2/8/16)
//    to eliminate tail-wave imbalance and keep MTregs <= 104 (4 warps/PEU).
// 2) Dense Prefill (n_q >= 16): BR=8 (8 waves = 512t/CTA, 2x fewer KV HBM reads) streaming
//    pre-converted coalesced Q_mma[qi][kd][lane] from L1/L2 workspace -> ZERO sm_Q, 18.7 KiB WSM,
//    <= 128 MTregs (4 warps/PEU), only 2 __syncthreads()/tile, Wave64 shfl_xor(32,16), half2 sm_VT.

static constexpr int D_HEAD = 256;
static constexpr int N_HEADS = 16;
static constexpr int KV_STRIDE = 264;
static constexpr float LOG2E = 1.44269504088896340736f;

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

static __device__ __forceinline__ void store_vt_pair(
    half (&sm_VT)[256][20], int d0, int c_even, const uint4& vu0, const uint4& vu1
) {
    *reinterpret_cast<uint32_t*>(&sm_VT[d0 + 0][c_even]) = (vu0.x & 0xffffu) | (vu1.x << 16);
    *reinterpret_cast<uint32_t*>(&sm_VT[d0 + 1][c_even]) = (vu0.x >> 16)     | (vu1.x & 0xffff0000u);
    *reinterpret_cast<uint32_t*>(&sm_VT[d0 + 2][c_even]) = (vu0.y & 0xffffu) | (vu1.y << 16);
    *reinterpret_cast<uint32_t*>(&sm_VT[d0 + 3][c_even]) = (vu0.y >> 16)     | (vu1.y & 0xffff0000u);
    *reinterpret_cast<uint32_t*>(&sm_VT[d0 + 4][c_even]) = (vu0.z & 0xffffu) | (vu1.z << 16);
    *reinterpret_cast<uint32_t*>(&sm_VT[d0 + 5][c_even]) = (vu0.z >> 16)     | (vu1.z & 0xffff0000u);
    *reinterpret_cast<uint32_t*>(&sm_VT[d0 + 6][c_even]) = (vu0.w & 0xffffu) | (vu1.w << 16);
    *reinterpret_cast<uint32_t*>(&sm_VT[d0 + 7][c_even]) = (vu0.w >> 16)     | (vu1.w & 0xffff0000u);
}

// -----------------------------------------------------------------------------
// Sparse & small-dense 2-Wave D-Split Split-KV FP16 MMA (128t/CTA)
// Wave 0 loads K + computes d=0..127; Wave 1 loads V + computes d=128..255
// -----------------------------------------------------------------------------
static __global__ __launch_bounds__(128) void v3_splitkv_dsplit_mma_kernel(
    const float* __restrict__ q_f32, const half* __restrict__ k_f16, const half* __restrict__ v_f16,
    const int32_t* __restrict__ topk_idx, float* __restrict__ dst_f32,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_q, int n_kv, int top_k, int is_sparse, float scale, int num_splits
) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);

    int split_id = blockIdx.x;
    int qi = blockIdx.y;
    if (qi >= n_q) return;

    int tid = threadIdx.x;
    int d_half = tid >> 6;   // 0 -> d=0..127, 1 -> d=128..255
    int lane = tid & 63;
    int h = lane & 15;
    int g = lane >> 4;
    int d_off = d_half * 128;

    v2u q_frag[8];
    const float* q_ptr = q_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD + d_off;
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        float4 qf = *reinterpret_cast<const float4*>(q_ptr + kd * 16 + g * 4);
        half2 h0 = __floats2half2_rn(qf.x * scale, qf.y * scale);
        half2 h1 = __floats2half2_rn(qf.z * scale, qf.w * scale);
        q_frag[kd] = {
            sanitize_half2_bits(*reinterpret_cast<uint32_t*>(&h0)),
            sanitize_half2_bits(*reinterpret_cast<uint32_t*>(&h1))
        };
    }

    v4f o_frag[8];
    #pragma unroll
    for (int vd = 0; vd < 8; ++vd) o_frag[vd] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -1e30f, l_val = 0.0f;

    __shared__ half sm_K[16][KV_STRIDE];
    __shared__ half sm_VT[256][20];
    __shared__ float4 sm_S[2][64];
    __shared__ int32_t sm_sp_idx[16];

    int total_steps = is_sparse ? top_k : ((qi + 1 < n_kv) ? (qi + 1) : n_kv);
    int steps_per_split = (total_steps + num_splits - 1) / num_splits;
    int s_start = split_id * steps_per_split;
    int s_end = (s_start + steps_per_split < total_steps) ? (s_start + steps_per_split) : total_steps;

    const int32_t* my_sparse = is_sparse ? (topk_idx + (size_t)qi * top_k) : nullptr;
    int col = lane & 31;      // 0..31 -> d0 = col*8
    int r_sub = lane >> 5;    // 0 or 1

    for (int s_base = s_start; s_base < s_end; s_base += 16) {
        if (tid < 16) {
            int s = s_base + tid;
            int kv_i = (s < s_end) ? (is_sparse ? my_sparse[s] : s) : -1;
            if (kv_i < 0 || kv_i >= n_kv) kv_i = -1;
            sm_sp_idx[tid] = kv_i;
        }
        // Wave 0 loads K, Wave 1 loads V + half2 transpose simultaneously (halves live load regs!)
        if (d_half == 0) {
            #pragma unroll 1
            for (int pass = 0; pass < 8; ++pass) {
                int c = pass * 2 + r_sub;
                int s = s_base + c;
                int kv_i = (s < s_end) ? (is_sparse ? my_sparse[s] : s) : -1;
                if (kv_i < 0 || kv_i >= n_kv) kv_i = -1;
                uint4 ku = make_uint4(0, 0, 0, 0);
                if (kv_i >= 0) {
                    ku = sanitize_u4_f16(reinterpret_cast<const uint4*>(k_f16 + (size_t)kv_i * D_HEAD)[col]);
                }
                reinterpret_cast<uint4*>(&sm_K[c][0])[col] = ku;
            }
        } else {
            #pragma unroll 1
            for (int pair = 0; pair < 4; ++pair) {
                int c_even = (pair * 2 + r_sub) * 2;
                int s0 = s_base + c_even;
                int s1 = s0 + 1;
                int kv0 = (s0 < s_end) ? (is_sparse ? my_sparse[s0] : s0) : -1;
                int kv1 = (s1 < s_end) ? (is_sparse ? my_sparse[s1] : s1) : -1;
                if (kv0 < 0 || kv0 >= n_kv) kv0 = -1;
                if (kv1 < 0 || kv1 >= n_kv) kv1 = -1;
                uint4 vu0 = make_uint4(0, 0, 0, 0), vu1 = make_uint4(0, 0, 0, 0);
                if (kv0 >= 0) vu0 = sanitize_u4_f16(reinterpret_cast<const uint4*>(v_f16 + (size_t)kv0 * D_HEAD)[col]);
                if (kv1 >= 0) vu1 = sanitize_u4_f16(reinterpret_cast<const uint4*>(v_f16 + (size_t)kv1 * D_HEAD)[col]);
                store_vt_pair(sm_VT, col * 8, c_even, vu0, vu1);
            }
        }
        __syncthreads();

        // Q @ K^T: each wave computes half of D (8 MMAs)
        v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 2
        for (int kd = 0; kd < 8; ++kd) {
            const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_K[h][d_off + kd * 16 + g * 4]);
            v2u k_frag = {kp[0], kp[1]};
            s_acc = __builtin_mxc_mma_16x16x16f16(k_frag, q_frag[kd], s_acc);
        }
        sm_S[d_half][lane] = make_float4(s_acc[0], s_acc[1], s_acc[2], s_acc[3]);
        __syncthreads();

        float4 s_other = sm_S[1 - d_half][lane];
        int c0 = g * 4;
        bool v0 = (sm_sp_idx[c0 + 0] >= 0);
        bool v1 = (sm_sp_idx[c0 + 1] >= 0);
        bool v2 = (sm_sp_idx[c0 + 2] >= 0);
        bool v3 = (sm_sp_idx[c0 + 3] >= 0);
        float s0 = v0 ? (s_acc[0] + s_other.x) : -1e30f;
        float s1 = v1 ? (s_acc[1] + s_other.y) : -1e30f;
        float s2 = v2 ? (s_acc[2] + s_other.z) : -1e30f;
        float s3 = v3 ? (s_acc[3] + s_other.w) : -1e30f;

        float lmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffffffffffULL, lmax, 32));
        float tmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffffffffffULL, lmax, 16));

        if (tmax > -1e29f) {
            float m_new = (l_val > 0.0f) ? fmaxf(m_val, tmax) : tmax;
            float alpha = (l_val > 0.0f) ? exp2f((m_val - m_new) * LOG2E) : 0.0f;
            float p0 = v0 ? exp2f((s0 - m_new) * LOG2E) : 0.0f;
            float p1 = v1 ? exp2f((s1 - m_new) * LOG2E) : 0.0f;
            float p2 = v2 ? exp2f((s2 - m_new) * LOG2E) : 0.0f;
            float p3 = v3 ? exp2f((s3 - m_new) * LOG2E) : 0.0f;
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
            v2u p_frag = {*reinterpret_cast<uint32_t*>(&ph0), *reinterpret_cast<uint32_t*>(&ph1)};
            #pragma unroll 2
            for (int vd = 0; vd < 8; ++vd) {
                const uint32_t* vp = reinterpret_cast<const uint32_t*>(&sm_VT[d_off + vd * 16 + h][g * 4]);
                v2u v_frag = {vp[0], vp[1]};
                o_frag[vd] = __builtin_mxc_mma_16x16x16f16(v_frag, p_frag, o_frag[vd]);
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float* dst_qh = dst_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD + d_off;
        #pragma unroll
        for (int vd = 0; vd < 8; ++vd) {
            *reinterpret_cast<float4*>(dst_qh + vd * 16 + g * 4) =
                make_float4(o_frag[vd][0]*inv, o_frag[vd][1]*inv, o_frag[vd][2]*inv, o_frag[vd][3]*inv);
        }
    } else {
        size_t base_ml = ((size_t)qi * num_splits + split_id) * N_HEADS + h;
        if (d_half == 0 && g == 0) {
            part_m[base_ml] = m_val;
            part_l[base_ml] = l_val;
        }
        if (l_val > 0.0f) {
            float* out_qh = part_o + base_ml * D_HEAD + d_off;
            #pragma unroll
            for (int vd = 0; vd < 8; ++vd) {
                *reinterpret_cast<float4*>(out_qh + vd * 16 + g * 4) =
                    make_float4(o_frag[vd][0], o_frag[vd][1], o_frag[vd][2], o_frag[vd][3]);
            }
        }
    }
}

static __global__ __launch_bounds__(64) void v3_combine_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_m, const float* __restrict__ part_l,
    float* __restrict__ dst_f32, int n_q, int num_splits
) {
    int h = blockIdx.x, qi = blockIdx.y, lane = threadIdx.x;
    if (qi >= n_q) return;
    float m_max = -1e30f; bool has_valid = false;
    size_t q_base = (size_t)qi * num_splits;
    for (int s = 0; s < num_splits; ++s) {
        size_t idx = (q_base + s) * N_HEADS + h;
        if (part_l[idx] > 0.0f) {
            m_max = has_valid ? fmaxf(m_max, part_m[idx]) : part_m[idx];
            has_valid = true;
        }
    }
    float4 acc = {0,0,0,0}; float total_l = 0.0f;
    if (has_valid) {
        for (int s = 0; s < num_splits; ++s) {
            size_t idx = (q_base + s) * N_HEADS + h;
            float pl = part_l[idx];
            if (pl > 0.0f) {
                float w = exp2f((part_m[idx] - m_max) * LOG2E);
                total_l += pl * w;
                float4 po = reinterpret_cast<const float4*>(part_o + idx * D_HEAD)[lane];
                acc.x = fmaf(po.x, w, acc.x); acc.y = fmaf(po.y, w, acc.y);
                acc.z = fmaf(po.z, w, acc.z); acc.w = fmaf(po.w, w, acc.w);
            }
        }
    }
    float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    reinterpret_cast<float4*>(dst_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD)[lane] =
        make_float4(acc.x*inv_l, acc.y*inv_l, acc.z*inv_l, acc.w*inv_l);
}

// -----------------------------------------------------------------------------
// Dense Prefill: Pre-convert Q_f32 -> coalesced MMA-native Q_mma[qi][kd][lane]
// -----------------------------------------------------------------------------
static __global__ __launch_bounds__(256) void v3_convert_q_mma_f16_kernel(
    const float* __restrict__ q_f32, uint2* __restrict__ q_mma, int n_q, float scale
) {
    int qi = blockIdx.x;
    if (qi >= n_q) return;
    int tid = threadIdx.x;
    int w = tid >> 6;       // 0..3
    int lane = tid & 63;
    int h = lane & 15;
    int g = lane >> 4;
    const float* q_qh = q_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD;
    uint2* out_q = q_mma + (size_t)qi * 1024;
    #pragma unroll
    for (int kd = w; kd < 16; kd += 4) {
        float4 qf = *reinterpret_cast<const float4*>(q_qh + kd * 16 + g * 4);
        half2 h0 = __floats2half2_rn(qf.x * scale, qf.y * scale);
        half2 h1 = __floats2half2_rn(qf.z * scale, qf.w * scale);
        uint32_t u0 = sanitize_half2_bits(*reinterpret_cast<uint32_t*>(&h0));
        uint32_t u1 = sanitize_half2_bits(*reinterpret_cast<uint32_t*>(&h1));
        out_q[kd * 64 + lane] = make_uint2(u0, u1);
    }
}

// 8-wave (512t) BR=8 Prefill MMA streaming Q_mma from L1/L2 workspace:
// - 2x fewer KV HBM reads (BR=8 vs BR=4)
// - ZERO sm_Q, ZERO sm_S, ZERO sm_red_m/l -> WSM = 18.7 KiB
// - Only o_frag[16] (64 regs) persistent -> MTregs <= 128 (4 warps/PEU!)
// - Only 2 __syncthreads() per 16-token KV tile!
static __global__ __launch_bounds__(512) void v3_prefill_br8_qmma_512t_kernel(
    const uint2* __restrict__ q_mma, const half* __restrict__ k_f16, const half* __restrict__ v_f16,
    float* __restrict__ dst_f32, int n_q, int n_kv
) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);

    int q_block = ((int)gridDim.x - 1) - (int)blockIdx.x;
    int qi0 = q_block * 8;
    if (qi0 >= n_q) return;

    int tid = threadIdx.x;
    int w = tid >> 6;         // 0..7 -> 1 wave per query
    int lane = tid & 63;
    int h = lane & 15;
    int g = lane >> 4;
    int qi = qi0 + w;
    bool q_ok = (qi < n_q);

    v4f o_frag[16];
    #pragma unroll
    for (int vd = 0; vd < 16; ++vd) o_frag[vd] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -1e30f, l_val = 0.0f;

    __shared__ half sm_K[16][KV_STRIDE];
    __shared__ half sm_VT[256][20];

    int q_max = (qi0 + 7 < n_q) ? (qi0 + 7) : (n_q - 1);
    int kv_limit = (q_max + 1 < n_kv) ? (q_max + 1) : n_kv;

    int is_v_loader = tid >> 8;     // 0 for K (0..255), 1 for V (256..511)
    int local256 = tid & 255;
    int r_pair = local256 >> 5;     // 0..7
    int col = local256 & 31;        // 0..31
    int c_even = r_pair * 2;

    const uint2* q_base = q_ok ? (q_mma + (size_t)qi * 1024 + lane) : nullptr;

    for (int kv_base = 0; kv_base < kv_limit; kv_base += 16) {
        int kv0 = kv_base + c_even;
        int kv1 = kv0 + 1;
        if (!is_v_loader) {
            uint4 ku0 = make_uint4(0,0,0,0), ku1 = make_uint4(0,0,0,0);
            if (kv0 < kv_limit) ku0 = sanitize_u4_f16(reinterpret_cast<const uint4*>(k_f16 + (size_t)kv0 * D_HEAD)[col]);
            if (kv1 < kv_limit) ku1 = sanitize_u4_f16(reinterpret_cast<const uint4*>(k_f16 + (size_t)kv1 * D_HEAD)[col]);
            reinterpret_cast<uint4*>(&sm_K[c_even + 0][0])[col] = ku0;
            reinterpret_cast<uint4*>(&sm_K[c_even + 1][0])[col] = ku1;
        } else {
            uint4 vu0 = make_uint4(0,0,0,0), vu1 = make_uint4(0,0,0,0);
            if (kv0 < kv_limit) vu0 = sanitize_u4_f16(reinterpret_cast<const uint4*>(v_f16 + (size_t)kv0 * D_HEAD)[col]);
            if (kv1 < kv_limit) vu1 = sanitize_u4_f16(reinterpret_cast<const uint4*>(v_f16 + (size_t)kv1 * D_HEAD)[col]);
            store_vt_pair(sm_VT, col * 8, c_even, vu0, vu1);
        }
        __syncthreads();

        if (q_ok && kv_base <= qi) {
            v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 2
            for (int kd = 0; kd < 16; ++kd) {
                uint2 q2 = q_base[kd * 64];
                v2u q_frag = {q2.x, q2.y};
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_K[h][kd * 16 + g * 4]);
                v2u k_frag = {kp[0], kp[1]};
                s_acc = __builtin_mxc_mma_16x16x16f16(k_frag, q_frag, s_acc);
            }

            float s0, s1, s2, s3;
            bool v0, v1, v2, v3;
            if (kv_base + 15 <= qi && kv_base + 15 < n_kv) {
                v0 = v1 = v2 = v3 = true;
                s0 = s_acc[0]; s1 = s_acc[1]; s2 = s_acc[2]; s3 = s_acc[3];
            } else {
                int c0 = kv_base + g * 4;
                v0 = (c0 + 0 <= qi && c0 + 0 < n_kv);
                v1 = (c0 + 1 <= qi && c0 + 1 < n_kv);
                v2 = (c0 + 2 <= qi && c0 + 2 < n_kv);
                v3 = (c0 + 3 <= qi && c0 + 3 < n_kv);
                s0 = v0 ? s_acc[0] : -1e30f;
                s1 = v1 ? s_acc[1] : -1e30f;
                s2 = v2 ? s_acc[2] : -1e30f;
                s3 = v3 ? s_acc[3] : -1e30f;
            }

            float lmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffffffffffULL, lmax, 32));
            float tmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffffffffffULL, lmax, 16));

            if (tmax > -1e29f) {
                float m_new = (l_val > 0.0f) ? fmaxf(m_val, tmax) : tmax;
                float alpha = (l_val > 0.0f) ? exp2f((m_val - m_new) * LOG2E) : 0.0f;
                float p0 = v0 ? exp2f((s0 - m_new) * LOG2E) : 0.0f;
                float p1 = v1 ? exp2f((s1 - m_new) * LOG2E) : 0.0f;
                float p2 = v2 ? exp2f((s2 - m_new) * LOG2E) : 0.0f;
                float p3 = v3 ? exp2f((s3 - m_new) * LOG2E) : 0.0f;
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
                half2 ph0 = __floats2half2_rn(p0, p1), ph1 = __floats2half2_rn(p2, p3);
                v2u p_frag = {*reinterpret_cast<uint32_t*>(&ph0), *reinterpret_cast<uint32_t*>(&ph1)};
                #pragma unroll 2
                for (int vd = 0; vd < 16; ++vd) {
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(&sm_VT[vd * 16 + h][g * 4]);
                    v2u v_frag = {vp[0], vp[1]};
                    o_frag[vd] = __builtin_mxc_mma_16x16x16f16(v_frag, p_frag, o_frag[vd]);
                }
            }
        }
        __syncthreads();
    }

    if (q_ok) {
        float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float* dst_qh = dst_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD;
        #pragma unroll
        for (int vd = 0; vd < 16; ++vd) {
            *reinterpret_cast<float4*>(dst_qh + vd * 16 + g * 4) =
                make_float4(o_frag[vd][0]*inv, o_frag[vd][1]*inv, o_frag[vd][2]*inv, o_frag[vd][3]*inv);
        }
    }
}

// Fallback if workspace is too small for Q_mma (no sm_Q, 18.7 KiB WSM, Wave64 shfl + half2 sm_VT)
static __global__ __launch_bounds__(256) void v3_prefill_br4_256t_fallback_kernel(
    const float* __restrict__ q_f32, const half* __restrict__ k_f16, const half* __restrict__ v_f16,
    float* __restrict__ dst_f32, int n_q, int n_kv, float scale
) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);
    int q_block = ((int)gridDim.x - 1) - (int)blockIdx.x;
    int qi0 = q_block * 4;
    if (qi0 >= n_q) return;
    int tid = threadIdx.x, w = tid >> 6, lane = tid & 63, h = lane & 15, g = lane >> 4;
    int qi = qi0 + w;
    bool q_ok = (qi < n_q);

    v2u q_frag[16];
    #pragma unroll
    for (int kd = 0; kd < 16; ++kd) {
        if (q_ok) {
            float4 qf = *reinterpret_cast<const float4*>(q_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD + kd * 16 + g * 4);
            half2 h0 = __floats2half2_rn(qf.x * scale, qf.y * scale);
            half2 h1 = __floats2half2_rn(qf.z * scale, qf.w * scale);
            q_frag[kd] = {sanitize_half2_bits(*reinterpret_cast<uint32_t*>(&h0)), sanitize_half2_bits(*reinterpret_cast<uint32_t*>(&h1))};
        } else {
            q_frag[kd] = {0u, 0u};
        }
    }

    v4f o_frag[16];
    #pragma unroll
    for (int vd = 0; vd < 16; ++vd) o_frag[vd] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -1e30f, l_val = 0.0f;

    __shared__ half sm_K[16][KV_STRIDE];
    __shared__ half sm_VT[256][20];

    int q_max = (qi0 + 3 < n_q) ? (qi0 + 3) : (n_q - 1);
    int kv_limit = (q_max + 1 < n_kv) ? (q_max + 1) : n_kv;
    int r_pair = tid >> 5, col = tid & 31, c_even = r_pair * 2;

    for (int kv_base = 0; kv_base < kv_limit; kv_base += 16) {
        int kv0 = kv_base + c_even, kv1 = kv0 + 1;
        uint4 ku0 = make_uint4(0,0,0,0), ku1 = make_uint4(0,0,0,0);
        uint4 vu0 = make_uint4(0,0,0,0), vu1 = make_uint4(0,0,0,0);
        if (kv0 < kv_limit) {
            ku0 = sanitize_u4_f16(reinterpret_cast<const uint4*>(k_f16 + (size_t)kv0 * D_HEAD)[col]);
            vu0 = sanitize_u4_f16(reinterpret_cast<const uint4*>(v_f16 + (size_t)kv0 * D_HEAD)[col]);
        }
        if (kv1 < kv_limit) {
            ku1 = sanitize_u4_f16(reinterpret_cast<const uint4*>(k_f16 + (size_t)kv1 * D_HEAD)[col]);
            vu1 = sanitize_u4_f16(reinterpret_cast<const uint4*>(v_f16 + (size_t)kv1 * D_HEAD)[col]);
        }
        reinterpret_cast<uint4*>(&sm_K[c_even + 0][0])[col] = ku0;
        reinterpret_cast<uint4*>(&sm_K[c_even + 1][0])[col] = ku1;
        store_vt_pair(sm_VT, col * 8, c_even, vu0, vu1);
        __syncthreads();

        if (q_ok && kv_base <= qi) {
            v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 2
            for (int kd = 0; kd < 16; ++kd) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_K[h][kd * 16 + g * 4]);
                v2u k_frag = {kp[0], kp[1]};
                s_acc = __builtin_mxc_mma_16x16x16f16(k_frag, q_frag[kd], s_acc);
            }
            int c0 = kv_base + g * 4;
            bool v0 = (c0 + 0 <= qi && c0 + 0 < n_kv);
            bool v1 = (c0 + 1 <= qi && c0 + 1 < n_kv);
            bool v2 = (c0 + 2 <= qi && c0 + 2 < n_kv);
            bool v3 = (c0 + 3 <= qi && c0 + 3 < n_kv);
            float s0 = v0 ? s_acc[0] : -1e30f;
            float s1 = v1 ? s_acc[1] : -1e30f;
            float s2 = v2 ? s_acc[2] : -1e30f;
            float s3 = v3 ? s_acc[3] : -1e30f;

            float lmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffffffffffULL, lmax, 32));
            float tmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffffffffffULL, lmax, 16));

            if (tmax > -1e29f) {
                float m_new = (l_val > 0.0f) ? fmaxf(m_val, tmax) : tmax;
                float alpha = (l_val > 0.0f) ? exp2f((m_val - m_new) * LOG2E) : 0.0f;
                float p0 = v0 ? exp2f((s0 - m_new) * LOG2E) : 0.0f;
                float p1 = v1 ? exp2f((s1 - m_new) * LOG2E) : 0.0f;
                float p2 = v2 ? exp2f((s2 - m_new) * LOG2E) : 0.0f;
                float p3 = v3 ? exp2f((s3 - m_new) * LOG2E) : 0.0f;
                float lsum = (p0 + p1) + (p2 + p3);
                lsum += __shfl_xor_sync(0xffffffffffffffffULL, lsum, 32);
                lsum += __shfl_xor_sync(0xffffffffffffffffULL, lsum, 16);
                l_val = l_val * alpha + lsum;
                m_val = m_new;
                #pragma unroll
                for (int vd = 0; vd < 16; ++vd) {
                    o_frag[vd][0] *= alpha; o_frag[vd][1] *= alpha;
                    o_frag[vd][2] *= alpha; o_frag[vd][3] *= alpha;
                }
                half2 ph0 = __floats2half2_rn(p0, p1), ph1 = __floats2half2_rn(p2, p3);
                v2u p_frag = {*reinterpret_cast<uint32_t*>(&ph0), *reinterpret_cast<uint32_t*>(&ph1)};
                #pragma unroll 2
                for (int vd = 0; vd < 16; ++vd) {
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(&sm_VT[vd * 16 + h][g * 4]);
                    v2u v_frag = {vp[0], vp[1]};
                    o_frag[vd] = __builtin_mxc_mma_16x16x16f16(v_frag, p_frag, o_frag[vd]);
                }
            }
        }
        __syncthreads();
    }
    if (q_ok) {
        float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float* dst_qh = dst_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD;
        #pragma unroll
        for (int vd = 0; vd < 16; ++vd) {
            *reinterpret_cast<float4*>(dst_qh + vd * 16 + g * 4) =
                make_float4(o_frag[vd][0]*inv, o_frag[vd][1]*inv, o_frag[vd][2]*inv, o_frag[vd][3]*inv);
        }
    }
}

void launch_dsa_mqa256_xcore(
    const float* q_f32, const half* k_f16, const half* v_f16, const int32_t* topk_idx,
    float* dst_f32, void* workspace, size_t workspace_bytes,
    int n_q, int n_kv, int top_k, int is_sparse, float scale, cudaStream_t stream
) {
    if (n_q <= 0) return;
    if (!is_sparse && n_q >= 16) {
        size_t q_mma_bytes = (size_t)n_q * 1024 * sizeof(uint2);
        if (workspace != nullptr && workspace_bytes >= q_mma_bytes && n_q >= 32) {
            uint2* q_mma = reinterpret_cast<uint2*>(workspace);
            v3_convert_q_mma_f16_kernel<<<n_q, 256, 0, stream>>>(q_f32, q_mma, n_q, scale);
            v3_prefill_br8_qmma_512t_kernel<<<(n_q + 7) / 8, 512, 0, stream>>>(
                q_mma, k_f16, v_f16, dst_f32, n_q, n_kv
            );
        } else {
            v3_prefill_br4_256t_fallback_kernel<<<(n_q + 3) / 4, 256, 0, stream>>>(
                q_f32, k_f16, v_f16, dst_f32, n_q, n_kv, scale
            );
        }
        return;
    }

    int eff_steps = is_sparse ? top_k : n_kv;
    int num_splits = 1;
    if (eff_steps >= 64) {
        // Exact 56-AP multiples: n_q=1 -> 56 CTAs, n_q=2 -> 112 CTAs, n_q=8 -> 112 CTAs, n_q=16 -> 112 CTAs
        int desired = 1;
        if (n_q == 1) desired = 56;
        else if (n_q == 2) desired = 56;
        else if (n_q <= 4) desired = 28;
        else if (n_q <= 8) desired = 14;
        else if (n_q <= 16) desired = 7;
        else desired = (112 + n_q - 1) / n_q;

        int max_by_steps = eff_steps / 32;
        if (max_by_steps < 1) max_by_steps = 1;
        if (desired > max_by_steps) desired = max_by_steps;
        if (desired > 64) desired = 64;
        if (desired < 1) desired = 1;
        size_t need = (size_t)n_q * desired * N_HEADS * (D_HEAD + 2) * sizeof(float);
        while (desired > 1 && need > workspace_bytes) {
            desired /= 2;
            need = (size_t)n_q * desired * N_HEADS * (D_HEAD + 2) * sizeof(float);
        }
        if (need <= workspace_bytes) num_splits = desired;
    }
    float* part_o = nullptr; float* part_m = nullptr; float* part_l = nullptr;
    if (num_splits > 1) {
        size_t n_ml = (size_t)n_q * num_splits * N_HEADS;
        part_o = reinterpret_cast<float*>(workspace);
        part_m = part_o + n_ml * D_HEAD;
        part_l = part_m + n_ml;
    }
    v3_splitkv_dsplit_mma_kernel<<<dim3(num_splits, n_q), 128, 0, stream>>>(
        q_f32, k_f16, v_f16, topk_idx, dst_f32, part_o, part_m, part_l,
        n_q, n_kv, top_k, is_sparse, scale, num_splits
    );
    if (num_splits > 1) {
        v3_combine_kernel<<<dim3(N_HEADS, n_q), 64, 0, stream>>>(
            part_o, part_m, part_l, dst_f32, n_q, num_splits
        );
    }
}
