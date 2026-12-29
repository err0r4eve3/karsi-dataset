#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static constexpr int D_HEAD = 256;
static constexpr int N_HEADS = 16;
static constexpr int KV_STRIDE = 264; // 256 + 8 half padding (16-byte aligned, bank-conflict free)
static constexpr float LOG2E = 1.44269504088896340736f;

static __device__ __forceinline__ float reduce_sum_16(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float dot16_q_k_u4(
    const float4& q0, const float4& q1, const float4& q2, const float4& q3,
    const uint4& ku0, const uint4& ku1
) {
    const half2* kp0 = reinterpret_cast<const half2*>(&ku0);
    const half2* kp1 = reinterpret_cast<const half2*>(&ku1);
    float2 k0 = __half22float2(kp0[0]);
    float2 k1 = __half22float2(kp0[1]);
    float2 k2 = __half22float2(kp0[2]);
    float2 k3 = __half22float2(kp0[3]);
    float2 k4 = __half22float2(kp1[0]);
    float2 k5 = __half22float2(kp1[1]);
    float2 k6 = __half22float2(kp1[2]);
    float2 k7 = __half22float2(kp1[3]);

    float acc = fmaf(q0.x, k0.x, q0.y * k0.y);
    acc = fmaf(q0.z, k1.x, fmaf(q0.w, k1.y, acc));
    acc = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, acc));
    acc = fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, acc));
    acc = fmaf(q2.x, k4.x, fmaf(q2.y, k4.y, acc));
    acc = fmaf(q2.z, k5.x, fmaf(q2.w, k5.y, acc));
    acc = fmaf(q3.x, k6.x, fmaf(q3.y, k6.y, acc));
    acc = fmaf(q3.z, k7.x, fmaf(q3.w, k7.y, acc));
    return acc;
}

static __device__ __forceinline__ void fma16_p_v_u4(
    float4& o0, float4& o1, float4& o2, float4& o3,
    float p, const uint4& vu0, const uint4& vu1
) {
    const half2* vp0 = reinterpret_cast<const half2*>(&vu0);
    const half2* vp1 = reinterpret_cast<const half2*>(&vu1);
    float2 v0 = __half22float2(vp0[0]);
    float2 v1 = __half22float2(vp0[1]);
    float2 v2 = __half22float2(vp0[2]);
    float2 v3 = __half22float2(vp0[3]);
    float2 v4 = __half22float2(vp1[0]);
    float2 v5 = __half22float2(vp1[1]);
    float2 v6 = __half22float2(vp1[2]);
    float2 v7 = __half22float2(vp1[3]);

    o0.x = fmaf(p, v0.x, o0.x);
    o0.y = fmaf(p, v0.y, o0.y);
    o0.z = fmaf(p, v1.x, o0.z);
    o0.w = fmaf(p, v1.y, o0.w);
    o1.x = fmaf(p, v2.x, o1.x);
    o1.y = fmaf(p, v2.y, o1.y);
    o1.z = fmaf(p, v3.x, o1.z);
    o1.w = fmaf(p, v3.y, o1.w);
    o2.x = fmaf(p, v4.x, o2.x);
    o2.y = fmaf(p, v4.y, o2.y);
    o2.z = fmaf(p, v5.x, o2.z);
    o2.w = fmaf(p, v5.y, o2.w);
    o3.x = fmaf(p, v6.x, o3.x);
    o3.y = fmaf(p, v6.y, o3.y);
    o3.z = fmaf(p, v7.x, o3.z);
    o3.w = fmaf(p, v7.y, o3.w);
}

static __device__ __forceinline__ void scale16_o(
    float4& o0, float4& o1, float4& o2, float4& o3, float alpha
) {
    o0.x *= alpha; o0.y *= alpha; o0.z *= alpha; o0.w *= alpha;
    o1.x *= alpha; o1.y *= alpha; o1.z *= alpha; o1.w *= alpha;
    o2.x *= alpha; o2.y *= alpha; o2.z *= alpha; o2.w *= alpha;
    o3.x *= alpha; o3.y *= alpha; o3.z *= alpha; o3.w *= alpha;
}

// ============================================================================
// Mode A: 16-Head Shared-KV + 56-AP-Aligned Split-KV with 4-Key Micro-Tiled
// Softmax, 128-bit uint4 SMEM Loads, and Hardware exp2f
// ============================================================================
static __global__ __launch_bounds__(256) void dsa_mqa256_sharedkv_microtile_kernel(
    const float* __restrict__ q_f32,
    const half* __restrict__ k_f16,
    const half* __restrict__ v_f16,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ dst_f32,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_q, int n_kv, int top_k, int is_sparse, float scale, int num_splits
) {
    const int split_id = blockIdx.x;
    const int qi = blockIdx.y;
    if (qi >= n_q) return;

    const int tid = threadIdx.x;
    const int h = tid >> 4;
    const int lane16 = tid & 15;

    const float4* q4_ptr = reinterpret_cast<const float4*>(
        q_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD + lane16 * 16
    );
    const float4 q0 = q4_ptr[0];
    const float4 q1 = q4_ptr[1];
    const float4 q2 = q4_ptr[2];
    const float4 q3 = q4_ptr[3];

    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float m_val = -1e30f;
    float l_val = 0.0f;

    const int total_steps = is_sparse ? top_k : (qi + 1 < n_kv ? qi + 1 : n_kv);
    const int steps_per_split = (total_steps + num_splits - 1) / num_splits;
    const int s_start = split_id * steps_per_split;
    const int s_end = (s_start + steps_per_split < total_steps) ? (s_start + steps_per_split) : total_steps;

    __shared__ half smem_K[16][KV_STRIDE];
    __shared__ half smem_V[16][KV_STRIDE];
    __shared__ int32_t smem_idx[16];

    const int r_in_group = tid >> 5;
    const int c_u4 = tid & 31;
    const int d_u4 = lane16 * 2; // 2 uint4s = 16 halfs

    for (int s_base = s_start; s_base < s_end; s_base += 16) {
        if (tid < 16) {
            int s = s_base + tid;
            int kv_i = -1;
            if (s < s_end) {
                kv_i = is_sparse ? topk_idx[(size_t)qi * top_k + s] : s;
                if (kv_i < 0 || kv_i >= n_kv) kv_i = -1;
            }
            smem_idx[tid] = kv_i;
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int r = g * 8 + r_in_group;
            int kv_i = smem_idx[r];
            if (kv_i >= 0) {
                reinterpret_cast<uint4*>(&smem_K[r][0])[c_u4] =
                    reinterpret_cast<const uint4*>(k_f16 + (size_t)kv_i * D_HEAD)[c_u4];
                reinterpret_cast<uint4*>(&smem_V[r][0])[c_u4] =
                    reinterpret_cast<const uint4*>(v_f16 + (size_t)kv_i * D_HEAD)[c_u4];
            }
        }
        __syncthreads();

        // 4 micro-tiles of 4 keys each -> 4x fewer alpha exp2f & o rescalings!
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            int c0 = mt * 4;
            bool val0 = (smem_idx[c0 + 0] >= 0);
            bool val1 = (smem_idx[c0 + 1] >= 0);
            bool val2 = (smem_idx[c0 + 2] >= 0);
            bool val3 = (smem_idx[c0 + 3] >= 0);
            if (!(val0 || val1 || val2 || val3)) continue;

            float s0 = -1e30f, s1 = -1e30f, s2 = -1e30f, s3 = -1e30f;
            if (val0) {
                const uint4* kp = reinterpret_cast<const uint4*>(&smem_K[c0 + 0][0]) + d_u4;
                s0 = reduce_sum_16(dot16_q_k_u4(q0, q1, q2, q3, kp[0], kp[1])) * scale;
            }
            if (val1) {
                const uint4* kp = reinterpret_cast<const uint4*>(&smem_K[c0 + 1][0]) + d_u4;
                s1 = reduce_sum_16(dot16_q_k_u4(q0, q1, q2, q3, kp[0], kp[1])) * scale;
            }
            if (val2) {
                const uint4* kp = reinterpret_cast<const uint4*>(&smem_K[c0 + 2][0]) + d_u4;
                s2 = reduce_sum_16(dot16_q_k_u4(q0, q1, q2, q3, kp[0], kp[1])) * scale;
            }
            if (val3) {
                const uint4* kp = reinterpret_cast<const uint4*>(&smem_K[c0 + 3][0]) + d_u4;
                s3 = reduce_sum_16(dot16_q_k_u4(q0, q1, q2, q3, kp[0], kp[1])) * scale;
            }

            float tmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            float m_new = (l_val > 0.0f) ? fmaxf(m_val, tmax) : tmax;
            float alpha = (l_val > 0.0f) ? exp2f((m_val - m_new) * LOG2E) : 0.0f;

            float p0 = val0 ? exp2f((s0 - m_new) * LOG2E) : 0.0f;
            float p1 = val1 ? exp2f((s1 - m_new) * LOG2E) : 0.0f;
            float p2 = val2 ? exp2f((s2 - m_new) * LOG2E) : 0.0f;
            float p3 = val3 ? exp2f((s3 - m_new) * LOG2E) : 0.0f;

            l_val = l_val * alpha + ((p0 + p1) + (p2 + p3));
            m_val = m_new;

            scale16_o(o0, o1, o2, o3, alpha);

            if (val0) {
                const uint4* vp = reinterpret_cast<const uint4*>(&smem_V[c0 + 0][0]) + d_u4;
                fma16_p_v_u4(o0, o1, o2, o3, p0, vp[0], vp[1]);
            }
            if (val1) {
                const uint4* vp = reinterpret_cast<const uint4*>(&smem_V[c0 + 1][0]) + d_u4;
                fma16_p_v_u4(o0, o1, o2, o3, p1, vp[0], vp[1]);
            }
            if (val2) {
                const uint4* vp = reinterpret_cast<const uint4*>(&smem_V[c0 + 2][0]) + d_u4;
                fma16_p_v_u4(o0, o1, o2, o3, p2, vp[0], vp[1]);
            }
            if (val3) {
                const uint4* vp = reinterpret_cast<const uint4*>(&smem_V[c0 + 3][0]) + d_u4;
                fma16_p_v_u4(o0, o1, o2, o3, p3, vp[0], vp[1]);
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float4* dst4 = reinterpret_cast<float4*>(
            dst_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD + lane16 * 16
        );
        dst4[0] = make_float4(o0.x * inv_l, o0.y * inv_l, o0.z * inv_l, o0.w * inv_l);
        dst4[1] = make_float4(o1.x * inv_l, o1.y * inv_l, o1.z * inv_l, o1.w * inv_l);
        dst4[2] = make_float4(o2.x * inv_l, o2.y * inv_l, o2.z * inv_l, o2.w * inv_l);
        dst4[3] = make_float4(o3.x * inv_l, o3.y * inv_l, o3.z * inv_l, o3.w * inv_l);
    } else {
        size_t base_ml = ((size_t)qi * num_splits + split_id) * N_HEADS + h;
        if (lane16 == 0) {
            part_m[base_ml] = m_val;
            part_l[base_ml] = l_val;
        }
        if (l_val > 0.0f) {
            float4* out4 = reinterpret_cast<float4*>(
                part_o + base_ml * D_HEAD + lane16 * 16
            );
            out4[0] = o0;
            out4[1] = o1;
            out4[2] = o2;
            out4[3] = o3;
        }
    }
}

static __global__ __launch_bounds__(64) void dsa_mqa256_combine_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ dst_f32,
    int n_q, int num_splits
) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int lane = threadIdx.x;
    if (qi >= n_q) return;

    float m_max = -1e30f;
    bool has_valid = false;
    for (int s = 0; s < num_splits; ++s) {
        size_t idx = ((size_t)qi * num_splits + s) * N_HEADS + h;
        float pl = part_l[idx];
        if (pl > 0.0f) {
            float pm = part_m[idx];
            m_max = has_valid ? fmaxf(m_max, pm) : pm;
            has_valid = true;
        }
    }

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float total_l = 0.0f;

    if (has_valid) {
        for (int s = 0; s < num_splits; ++s) {
            size_t idx = ((size_t)qi * num_splits + s) * N_HEADS + h;
            float pl = part_l[idx];
            if (pl > 0.0f) {
                float w = exp2f((part_m[idx] - m_max) * LOG2E);
                total_l += pl * w;
                float4 po = reinterpret_cast<const float4*>(part_o + idx * D_HEAD)[lane];
                acc.x = fmaf(po.x, w, acc.x);
                acc.y = fmaf(po.y, w, acc.y);
                acc.z = fmaf(po.z, w, acc.z);
                acc.w = fmaf(po.w, w, acc.w);
            }
        }
    }

    float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    float4 res = make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
    reinterpret_cast<float4*>(dst_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD)[lane] = res;
}

// ============================================================================
// Mode B: Dual-Query (BR = 2 -> 32 heads/CTA) Dense Causal Prefill FP32 Kernel
// Each thread holds 2 queries (qi0, qi1) -> 2x fewer SMEM loads & half2 unpacks,
// 32x KV HBM reuse, 4-key micro-tiled softmax with hardware exp2f!
// ============================================================================
static __global__ __launch_bounds__(256) void dsa_mqa256_prefill_br2_fp32_kernel(
    const float* __restrict__ q_f32,
    const half* __restrict__ k_f16,
    const half* __restrict__ v_f16,
    float* __restrict__ dst_f32,
    int n_q, int n_kv, float scale
) {
    const int qi0 = blockIdx.x * 2;
    const int qi1 = qi0 + 1;
    const bool q0_valid = (qi0 < n_q);
    const bool q1_valid = (qi1 < n_q);
    if (!q0_valid) return;

    const int tid = threadIdx.x;
    const int h = tid >> 4;
    const int lane16 = tid & 15;

    const float4* q0_ptr = reinterpret_cast<const float4*>(
        q_f32 + ((size_t)qi0 * N_HEADS + h) * D_HEAD + lane16 * 16
    );
    const float4 qa0 = q0_ptr[0], qa1 = q0_ptr[1], qa2 = q0_ptr[2], qa3 = q0_ptr[3];

    float4 qb0 = make_float4(0, 0, 0, 0), qb1 = make_float4(0, 0, 0, 0);
    float4 qb2 = make_float4(0, 0, 0, 0), qb3 = make_float4(0, 0, 0, 0);
    if (q1_valid) {
        const float4* q1_ptr = reinterpret_cast<const float4*>(
            q_f32 + ((size_t)qi1 * N_HEADS + h) * D_HEAD + lane16 * 16
        );
        qb0 = q1_ptr[0]; qb1 = q1_ptr[1]; qb2 = q1_ptr[2]; qb3 = q1_ptr[3];
    }

    float4 oa0 = make_float4(0, 0, 0, 0), oa1 = make_float4(0, 0, 0, 0);
    float4 oa2 = make_float4(0, 0, 0, 0), oa3 = make_float4(0, 0, 0, 0);
    float4 ob0 = make_float4(0, 0, 0, 0), ob1 = make_float4(0, 0, 0, 0);
    float4 ob2 = make_float4(0, 0, 0, 0), ob3 = make_float4(0, 0, 0, 0);

    float ma = -1e30f, la = 0.0f;
    float mb = -1e30f, lb = 0.0f;

    __shared__ half smem_K[16][KV_STRIDE];
    __shared__ half smem_V[16][KV_STRIDE];

    const int r_in_group = tid >> 5;
    const int c_u4 = tid & 31;
    const int d_u4 = lane16 * 2;

    int q_max = q1_valid ? qi1 : qi0;
    int kv_limit = (q_max + 1 < n_kv) ? (q_max + 1) : n_kv;

    for (int kv_base = 0; kv_base < kv_limit; kv_base += 16) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int r = g * 8 + r_in_group;
            int kv_i = kv_base + r;
            if (kv_i < kv_limit) {
                reinterpret_cast<uint4*>(&smem_K[r][0])[c_u4] =
                    reinterpret_cast<const uint4*>(k_f16 + (size_t)kv_i * D_HEAD)[c_u4];
                reinterpret_cast<uint4*>(&smem_V[r][0])[c_u4] =
                    reinterpret_cast<const uint4*>(v_f16 + (size_t)kv_i * D_HEAD)[c_u4];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            int c0 = mt * 4;
            int k0_i = kv_base + c0;
            if (k0_i >= kv_limit) break;

            bool va0 = (k0_i + 0 <= qi0) && (k0_i + 0 < n_kv);
            bool va1 = (k0_i + 1 <= qi0) && (k0_i + 1 < n_kv);
            bool va2 = (k0_i + 2 <= qi0) && (k0_i + 2 < n_kv);
            bool va3 = (k0_i + 3 <= qi0) && (k0_i + 3 < n_kv);

            bool vb0 = q1_valid && (k0_i + 0 <= qi1) && (k0_i + 0 < n_kv);
            bool vb1 = q1_valid && (k0_i + 1 <= qi1) && (k0_i + 1 < n_kv);
            bool vb2 = q1_valid && (k0_i + 2 <= qi1) && (k0_i + 2 < n_kv);
            bool vb3 = q1_valid && (k0_i + 3 <= qi1) && (k0_i + 3 < n_kv);

            float sa0 = -1e30f, sa1 = -1e30f, sa2 = -1e30f, sa3 = -1e30f;
            float sb0 = -1e30f, sb1 = -1e30f, sb2 = -1e30f, sb3 = -1e30f;

            // Reuse each K load across both qi0 and qi1!
            if (va0 || vb0) {
                const uint4* kp = reinterpret_cast<const uint4*>(&smem_K[c0 + 0][0]) + d_u4;
                uint4 ku0 = kp[0], ku1 = kp[1];
                if (va0) sa0 = reduce_sum_16(dot16_q_k_u4(qa0, qa1, qa2, qa3, ku0, ku1)) * scale;
                if (vb0) sb0 = reduce_sum_16(dot16_q_k_u4(qb0, qb1, qb2, qb3, ku0, ku1)) * scale;
            }
            if (va1 || vb1) {
                const uint4* kp = reinterpret_cast<const uint4*>(&smem_K[c0 + 1][0]) + d_u4;
                uint4 ku0 = kp[0], ku1 = kp[1];
                if (va1) sa1 = reduce_sum_16(dot16_q_k_u4(qa0, qa1, qa2, qa3, ku0, ku1)) * scale;
                if (vb1) sb1 = reduce_sum_16(dot16_q_k_u4(qb0, qb1, qb2, qb3, ku0, ku1)) * scale;
            }
            if (va2 || vb2) {
                const uint4* kp = reinterpret_cast<const uint4*>(&smem_K[c0 + 2][0]) + d_u4;
                uint4 ku0 = kp[0], ku1 = kp[1];
                if (va2) sa2 = reduce_sum_16(dot16_q_k_u4(qa0, qa1, qa2, qa3, ku0, ku1)) * scale;
                if (vb2) sb2 = reduce_sum_16(dot16_q_k_u4(qb0, qb1, qb2, qb3, ku0, ku1)) * scale;
            }
            if (va3 || vb3) {
                const uint4* kp = reinterpret_cast<const uint4*>(&smem_K[c0 + 3][0]) + d_u4;
                uint4 ku0 = kp[0], ku1 = kp[1];
                if (va3) sa3 = reduce_sum_16(dot16_q_k_u4(qa0, qa1, qa2, qa3, ku0, ku1)) * scale;
                if (vb3) sb3 = reduce_sum_16(dot16_q_k_u4(qb0, qb1, qb2, qb3, ku0, ku1)) * scale;
            }

            float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
            if (va0 || va1 || va2 || va3) {
                float tmax = fmaxf(fmaxf(sa0, sa1), fmaxf(sa2, sa3));
                float m_new = (la > 0.0f) ? fmaxf(ma, tmax) : tmax;
                float alpha = (la > 0.0f) ? exp2f((ma - m_new) * LOG2E) : 0.0f;
                pa0 = va0 ? exp2f((sa0 - m_new) * LOG2E) : 0.0f;
                pa1 = va1 ? exp2f((sa1 - m_new) * LOG2E) : 0.0f;
                pa2 = va2 ? exp2f((sa2 - m_new) * LOG2E) : 0.0f;
                pa3 = va3 ? exp2f((sa3 - m_new) * LOG2E) : 0.0f;
                la = la * alpha + ((pa0 + pa1) + (pa2 + pa3));
                ma = m_new;
                scale16_o(oa0, oa1, oa2, oa3, alpha);
            }

            float pb0 = 0.0f, pb1 = 0.0f, pb2 = 0.0f, pb3 = 0.0f;
            if (vb0 || vb1 || vb2 || vb3) {
                float tmax = fmaxf(fmaxf(sb0, sb1), fmaxf(sb2, sb3));
                float m_new = (lb > 0.0f) ? fmaxf(mb, tmax) : tmax;
                float alpha = (lb > 0.0f) ? exp2f((mb - m_new) * LOG2E) : 0.0f;
                pb0 = vb0 ? exp2f((sb0 - m_new) * LOG2E) : 0.0f;
                pb1 = vb1 ? exp2f((sb1 - m_new) * LOG2E) : 0.0f;
                pb2 = vb2 ? exp2f((sb2 - m_new) * LOG2E) : 0.0f;
                pb3 = vb3 ? exp2f((sb3 - m_new) * LOG2E) : 0.0f;
                lb = lb * alpha + ((pb0 + pb1) + (pb2 + pb3));
                mb = m_new;
                scale16_o(ob0, ob1, ob2, ob3, alpha);
            }

            // Reuse each V load across both qi0 and qi1!
            if (va0 || vb0) {
                const uint4* vp = reinterpret_cast<const uint4*>(&smem_V[c0 + 0][0]) + d_u4;
                uint4 vu0 = vp[0], vu1 = vp[1];
                if (va0) fma16_p_v_u4(oa0, oa1, oa2, oa3, pa0, vu0, vu1);
                if (vb0) fma16_p_v_u4(ob0, ob1, ob2, ob3, pb0, vu0, vu1);
            }
            if (va1 || vb1) {
                const uint4* vp = reinterpret_cast<const uint4*>(&smem_V[c0 + 1][0]) + d_u4;
                uint4 vu0 = vp[0], vu1 = vp[1];
                if (va1) fma16_p_v_u4(oa0, oa1, oa2, oa3, pa1, vu0, vu1);
                if (vb1) fma16_p_v_u4(ob0, ob1, ob2, ob3, pb1, vu0, vu1);
            }
            if (va2 || vb2) {
                const uint4* vp = reinterpret_cast<const uint4*>(&smem_V[c0 + 2][0]) + d_u4;
                uint4 vu0 = vp[0], vu1 = vp[1];
                if (va2) fma16_p_v_u4(oa0, oa1, oa2, oa3, pa2, vu0, vu1);
                if (vb2) fma16_p_v_u4(ob0, ob1, ob2, ob3, pb2, vu0, vu1);
            }
            if (va3 || vb3) {
                const uint4* vp = reinterpret_cast<const uint4*>(&smem_V[c0 + 3][0]) + d_u4;
                uint4 vu0 = vp[0], vu1 = vp[1];
                if (va3) fma16_p_v_u4(oa0, oa1, oa2, oa3, pa3, vu0, vu1);
                if (vb3) fma16_p_v_u4(ob0, ob1, ob2, ob3, pb3, vu0, vu1);
            }
        }
        __syncthreads();
    }

    {
        float inv_la = (la > 0.0f) ? (1.0f / la) : 0.0f;
        float4* dst4 = reinterpret_cast<float4*>(
            dst_f32 + ((size_t)qi0 * N_HEADS + h) * D_HEAD + lane16 * 16
        );
        dst4[0] = make_float4(oa0.x * inv_la, oa0.y * inv_la, oa0.z * inv_la, oa0.w * inv_la);
        dst4[1] = make_float4(oa1.x * inv_la, oa1.y * inv_la, oa1.z * inv_la, oa1.w * inv_la);
        dst4[2] = make_float4(oa2.x * inv_la, oa2.y * inv_la, oa2.z * inv_la, oa2.w * inv_la);
        dst4[3] = make_float4(oa3.x * inv_la, oa3.y * inv_la, oa3.z * inv_la, oa3.w * inv_la);
    }
    if (q1_valid) {
        float inv_lb = (lb > 0.0f) ? (1.0f / lb) : 0.0f;
        float4* dst4 = reinterpret_cast<float4*>(
            dst_f32 + ((size_t)qi1 * N_HEADS + h) * D_HEAD + lane16 * 16
        );
        dst4[0] = make_float4(ob0.x * inv_lb, ob0.y * inv_lb, ob0.z * inv_lb, ob0.w * inv_lb);
        dst4[1] = make_float4(ob1.x * inv_lb, ob1.y * inv_lb, ob1.z * inv_lb, ob1.w * inv_lb);
        dst4[2] = make_float4(ob2.x * inv_lb, ob2.y * inv_lb, ob2.z * inv_lb, ob2.w * inv_lb);
        dst4[3] = make_float4(ob3.x * inv_lb, ob3.y * inv_lb, ob3.z * inv_lb, ob3.w * inv_lb);
    }
}

void launch_dsa_mqa256_xcore(
    const float* q_f32,
    const half* k_f16,
    const half* v_f16,
    const int32_t* topk_idx,
    float* dst_f32,
    void* workspace,
    size_t workspace_bytes,
    int n_q, int n_kv, int top_k, int is_sparse, float scale,
    cudaStream_t stream
) {
    if (n_q <= 0) return;

    if (!is_sparse && n_q >= 8) {
        int num_blocks = (n_q + 1) / 2;
        dsa_mqa256_prefill_br2_fp32_kernel<<<num_blocks, 256, 0, stream>>>(
            q_f32, k_f16, v_f16, dst_f32, n_q, n_kv, scale
        );
        return;
    }

    int total_steps = is_sparse ? top_k : n_kv;
    int num_splits = 1;
    if (workspace != nullptr && n_q < 56 && total_steps >= 64) {
        // Align total CTAs (n_q * num_splits) to 56 APs (1x or 2x56) to eliminate tail waves!
        int desired = 1;
        if (n_q == 1) desired = 56;
        else if (n_q == 2) desired = 56; // 112 CTAs = 2x56
        else if (n_q <= 4) desired = 28; // 112 CTAs
        else if (n_q <= 8) desired = 14; // 112 CTAs
        else desired = (112 + n_q - 1) / n_q;

        int max_by_steps = total_steps / 32;
        if (desired > max_by_steps) desired = max_by_steps;
        if (desired > 64) desired = 64;
        if (desired < 1) desired = 1;

        size_t bytes_per_split = (size_t)n_q * N_HEADS * (D_HEAD + 2) * sizeof(float);
        while (desired > 1 && (size_t)desired * bytes_per_split > workspace_bytes) {
            desired >>= 1;
        }
        num_splits = desired;
    }

    float* part_o = nullptr;
    float* part_m = nullptr;
    float* part_l = nullptr;
    if (num_splits > 1) {
        size_t n_ml = (size_t)n_q * num_splits * N_HEADS;
        part_o = reinterpret_cast<float*>(workspace);
        part_m = part_o + n_ml * D_HEAD;
        part_l = part_m + n_ml;
    }

    dsa_mqa256_sharedkv_microtile_kernel<<<dim3(num_splits, n_q), 256, 0, stream>>>(
        q_f32, k_f16, v_f16, topk_idx, dst_f32, part_o, part_m, part_l,
        n_q, n_kv, top_k, is_sparse, scale, num_splits
    );

    if (num_splits > 1) {
        dsa_mqa256_combine_kernel<<<dim3(16, n_q), 64, 0, stream>>>(
            part_o, part_m, part_l, dst_f32, n_q, num_splits
        );
    }
}
