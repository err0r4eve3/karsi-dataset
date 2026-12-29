#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// Production karsi_5x_v2.3 MQA256 baseline:
// - is_sparse == 0 && n_q >= 16: prefill_mma_br4_256t_kernel (BR=4, __builtin_mxc_mma_16x16x16f16, scalar sm_VT scatter)
// - is_sparse == 1 && n_q >= 16: sparse_mma_1wave_64t_kernel (1 wave per query, NO Split-KV -> underutilizes 56 APs at n_q=16!)
// - n_q < 16: FP32 sharedkv_microtile_kernel + combine_kernel (56-AP Split-KV, NO FP16 Matrix Core!)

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

static __device__ __forceinline__ float reduce_sum_16(float v) {
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
    return v;
}

static __device__ __forceinline__ float dot16_q_k_u4(
    const float4& q0, const float4& q1, const float4& q2, const float4& q3,
    const uint4& ku0, const uint4& ku1
) {
    const half2* kp0 = reinterpret_cast<const half2*>(&ku0);
    const half2* kp1 = reinterpret_cast<const half2*>(&ku1);
    float2 k0 = __half22float2(kp0[0]), k1 = __half22float2(kp0[1]);
    float2 k2 = __half22float2(kp0[2]), k3 = __half22float2(kp0[3]);
    float2 k4 = __half22float2(kp1[0]), k5 = __half22float2(kp1[1]);
    float2 k6 = __half22float2(kp1[2]), k7 = __half22float2(kp1[3]);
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
    float2 v0 = __half22float2(vp0[0]), v1 = __half22float2(vp0[1]);
    float2 v2 = __half22float2(vp0[2]), v3 = __half22float2(vp0[3]);
    float2 v4 = __half22float2(vp1[0]), v5 = __half22float2(vp1[1]);
    float2 v6 = __half22float2(vp1[2]), v7 = __half22float2(vp1[3]);
    o0.x = fmaf(p, v0.x, o0.x); o0.y = fmaf(p, v0.y, o0.y); o0.z = fmaf(p, v1.x, o0.z); o0.w = fmaf(p, v1.y, o0.w);
    o1.x = fmaf(p, v2.x, o1.x); o1.y = fmaf(p, v2.y, o1.y); o1.z = fmaf(p, v3.x, o1.z); o1.w = fmaf(p, v3.y, o1.w);
    o2.x = fmaf(p, v4.x, o2.x); o2.y = fmaf(p, v4.y, o2.y); o2.z = fmaf(p, v5.x, o2.z); o2.w = fmaf(p, v5.y, o2.w);
    o3.x = fmaf(p, v6.x, o3.x); o3.y = fmaf(p, v6.y, o3.y); o3.z = fmaf(p, v7.x, o3.z); o3.w = fmaf(p, v7.y, o3.w);
}

static __device__ __forceinline__ void scale16_o(float4& o0, float4& o1, float4& o2, float4& o3, float a) {
    o0.x *= a; o0.y *= a; o0.z *= a; o0.w *= a;
    o1.x *= a; o1.y *= a; o1.z *= a; o1.w *= a;
    o2.x *= a; o2.y *= a; o2.z *= a; o2.w *= a;
    o3.x *= a; o3.y *= a; o3.z *= a; o3.w *= a;
}

static __global__ __launch_bounds__(256) void v23_sharedkv_microtile_kernel(
    const float* __restrict__ q_f32, const half* __restrict__ k_f16, const half* __restrict__ v_f16,
    const int32_t* __restrict__ topk_idx, float* __restrict__ dst_f32,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_q, int n_kv, int top_k, int is_sparse, float scale, int num_splits
) {
    int split_id = blockIdx.x, qi = blockIdx.y;
    if (qi >= n_q) return;
    int tid = threadIdx.x, h = tid >> 4, lane16 = tid & 15;
    const float4* q4_ptr = reinterpret_cast<const float4*>(q_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD + lane16 * 16);
    float4 q0 = q4_ptr[0], q1 = q4_ptr[1], q2 = q4_ptr[2], q3 = q4_ptr[3];
    float4 o0 = {0,0,0,0}, o1 = {0,0,0,0}, o2 = {0,0,0,0}, o3 = {0,0,0,0};
    float m_val = -1e30f, l_val = 0.0f;

    int total_steps = is_sparse ? top_k : (qi + 1 < n_kv ? qi + 1 : n_kv);
    int steps_per_split = (total_steps + num_splits - 1) / num_splits;
    int s_start = split_id * steps_per_split;
    int s_end = (s_start + steps_per_split < total_steps) ? (s_start + steps_per_split) : total_steps;

    __shared__ half smem_K[16][KV_STRIDE];
    __shared__ half smem_V[16][KV_STRIDE];
    __shared__ int32_t smem_idx[16];

    int r_in_group = tid >> 5, c_u4 = tid & 31, d_u4 = lane16 * 2;
    const int32_t* my_sparse = is_sparse ? (topk_idx + (size_t)qi * top_k) : nullptr;

    for (int s_base = s_start; s_base < s_end; s_base += 16) {
        if (tid < 16) {
            int s = s_base + tid;
            int kv_i = (s < s_end) ? (is_sparse ? my_sparse[s] : s) : -1;
            if (kv_i < 0 || kv_i >= n_kv) kv_i = -1;
            smem_idx[tid] = kv_i;
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int r = g * 8 + r_in_group;
            int kv_i = smem_idx[r];
            if (kv_i >= 0) {
                reinterpret_cast<uint4*>(&smem_K[r][0])[c_u4] = sanitize_u4_f16(reinterpret_cast<const uint4*>(k_f16 + (size_t)kv_i * D_HEAD)[c_u4]);
                reinterpret_cast<uint4*>(&smem_V[r][0])[c_u4] = sanitize_u4_f16(reinterpret_cast<const uint4*>(v_f16 + (size_t)kv_i * D_HEAD)[c_u4]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            int c0 = mt * 4;
            bool val0 = (smem_idx[c0+0] >= 0), val1 = (smem_idx[c0+1] >= 0), val2 = (smem_idx[c0+2] >= 0), val3 = (smem_idx[c0+3] >= 0);
            if (val0 || val1 || val2 || val3) {
                float s0 = -1e30f, s1 = -1e30f, s2 = -1e30f, s3 = -1e30f;
                if (val0) { const uint4* kp = reinterpret_cast<const uint4*>(&smem_K[c0+0][0]) + d_u4; s0 = reduce_sum_16(dot16_q_k_u4(q0,q1,q2,q3,kp[0],kp[1])) * scale; }
                if (val1) { const uint4* kp = reinterpret_cast<const uint4*>(&smem_K[c0+1][0]) + d_u4; s1 = reduce_sum_16(dot16_q_k_u4(q0,q1,q2,q3,kp[0],kp[1])) * scale; }
                if (val2) { const uint4* kp = reinterpret_cast<const uint4*>(&smem_K[c0+2][0]) + d_u4; s2 = reduce_sum_16(dot16_q_k_u4(q0,q1,q2,q3,kp[0],kp[1])) * scale; }
                if (val3) { const uint4* kp = reinterpret_cast<const uint4*>(&smem_K[c0+3][0]) + d_u4; s3 = reduce_sum_16(dot16_q_k_u4(q0,q1,q2,q3,kp[0],kp[1])) * scale; }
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
                if (val0) { const uint4* vp = reinterpret_cast<const uint4*>(&smem_V[c0+0][0]) + d_u4; fma16_p_v_u4(o0,o1,o2,o3,p0,vp[0],vp[1]); }
                if (val1) { const uint4* vp = reinterpret_cast<const uint4*>(&smem_V[c0+1][0]) + d_u4; fma16_p_v_u4(o0,o1,o2,o3,p1,vp[0],vp[1]); }
                if (val2) { const uint4* vp = reinterpret_cast<const uint4*>(&smem_V[c0+2][0]) + d_u4; fma16_p_v_u4(o0,o1,o2,o3,p2,vp[0],vp[1]); }
                if (val3) { const uint4* vp = reinterpret_cast<const uint4*>(&smem_V[c0+3][0]) + d_u4; fma16_p_v_u4(o0,o1,o2,o3,p3,vp[0],vp[1]); }
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float4* dst4 = reinterpret_cast<float4*>(dst_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD + lane16 * 16);
        dst4[0] = make_float4(o0.x*inv_l, o0.y*inv_l, o0.z*inv_l, o0.w*inv_l);
        dst4[1] = make_float4(o1.x*inv_l, o1.y*inv_l, o1.z*inv_l, o1.w*inv_l);
        dst4[2] = make_float4(o2.x*inv_l, o2.y*inv_l, o2.z*inv_l, o2.w*inv_l);
        dst4[3] = make_float4(o3.x*inv_l, o3.y*inv_l, o3.z*inv_l, o3.w*inv_l);
    } else {
        size_t base_ml = ((size_t)qi * num_splits + split_id) * N_HEADS + h;
        if (lane16 == 0) { part_m[base_ml] = m_val; part_l[base_ml] = l_val; }
        if (l_val > 0.0f) {
            float4* out4 = reinterpret_cast<float4*>(part_o + base_ml * D_HEAD + lane16 * 16);
            out4[0] = o0; out4[1] = o1; out4[2] = o2; out4[3] = o3;
        }
    }
}

static __global__ __launch_bounds__(64) void v23_combine_kernel(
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

static __global__ __launch_bounds__(256) void v23_prefill_mma_br4_256t_kernel(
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

    __shared__ half  sm_K[16][KV_STRIDE];
    __shared__ half  sm_VT[256][20];
    __shared__ float sm_red_m[4][16][2];
    __shared__ float sm_red_l[4][16][2];

    int q_max = (qi0 + 3 < n_q) ? (qi0 + 3) : (n_q - 1);
    int kv_limit = (q_max + 1 < n_kv) ? (q_max + 1) : n_kv;

    for (int kv_base = 0; kv_base < kv_limit; kv_base += 16) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 256 + tid;
            int c = idx >> 5, col = idx & 31, kv_i = kv_base + c;
            uint4 ku = make_uint4(0,0,0,0), vu = make_uint4(0,0,0,0);
            if (kv_i < kv_limit) {
                ku = sanitize_u4_f16(reinterpret_cast<const uint4*>(k_f16 + (size_t)kv_i * D_HEAD)[col]);
                vu = sanitize_u4_f16(reinterpret_cast<const uint4*>(v_f16 + (size_t)kv_i * D_HEAD)[col]);
            }
            reinterpret_cast<uint4*>(&sm_K[c][0])[col] = ku;
            const half* vh = reinterpret_cast<const half*>(&vu);
            int d0 = col * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm_VT[d0 + j][c] = vh[j];
        }
        __syncthreads();

        if (q_ok) {
            v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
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
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffffffffffULL, lmax, 16));
            if (g == 0) sm_red_m[w][h][0] = lmax;
            if (g == 2) sm_red_m[w][h][1] = lmax;
            __syncwarp();
            float tmax = fmaxf(sm_red_m[w][h][0], sm_red_m[w][h][1]);

            if (tmax > -1e29f) {
                float m_new = (l_val > 0.0f) ? fmaxf(m_val, tmax) : tmax;
                float alpha = (l_val > 0.0f) ? exp2f((m_val - m_new) * LOG2E) : 0.0f;
                float p0 = v0 ? exp2f((s0 - m_new) * LOG2E) : 0.0f;
                float p1 = v1 ? exp2f((s1 - m_new) * LOG2E) : 0.0f;
                float p2 = v2 ? exp2f((s2 - m_new) * LOG2E) : 0.0f;
                float p3 = v3 ? exp2f((s3 - m_new) * LOG2E) : 0.0f;
                float lsum = (p0 + p1) + (p2 + p3);
                lsum += __shfl_xor_sync(0xffffffffffffffffULL, lsum, 16);
                if (g == 0) sm_red_l[w][h][0] = lsum;
                if (g == 2) sm_red_l[w][h][1] = lsum;
                __syncwarp();
                l_val = l_val * alpha + (sm_red_l[w][h][0] + sm_red_l[w][h][1]);
                m_val = m_new;
                #pragma unroll
                for (int vd = 0; vd < 16; ++vd) {
                    o_frag[vd][0] *= alpha; o_frag[vd][1] *= alpha;
                    o_frag[vd][2] *= alpha; o_frag[vd][3] *= alpha;
                }
                half2 ph0 = __floats2half2_rn(p0, p1), ph1 = __floats2half2_rn(p2, p3);
                v2u p_frag = {*reinterpret_cast<uint32_t*>(&ph0), *reinterpret_cast<uint32_t*>(&ph1)};
                #pragma unroll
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

static __global__ __launch_bounds__(64) void v23_sparse_mma_1wave_64t_kernel(
    const float* __restrict__ q_f32, const half* __restrict__ k_f16, const half* __restrict__ v_f16,
    const int32_t* __restrict__ topk_idx, float* __restrict__ dst_f32,
    int n_q, int n_kv, int top_k, float scale
) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);
    int qi = blockIdx.x;
    if (qi >= n_q) return;
    int lane = threadIdx.x, h = lane & 15, g = lane >> 4;
    v2u q_frag[16];
    #pragma unroll
    for (int kd = 0; kd < 16; ++kd) {
        float4 qf = *reinterpret_cast<const float4*>(q_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD + kd * 16 + g * 4);
        half2 h0 = __floats2half2_rn(qf.x * scale, qf.y * scale);
        half2 h1 = __floats2half2_rn(qf.z * scale, qf.w * scale);
        q_frag[kd] = {sanitize_half2_bits(*reinterpret_cast<uint32_t*>(&h0)), sanitize_half2_bits(*reinterpret_cast<uint32_t*>(&h1))};
    }
    v4f o_frag[16];
    #pragma unroll
    for (int vd = 0; vd < 16; ++vd) o_frag[vd] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -1e30f, l_val = 0.0f;

    __shared__ half    sm_K[16][KV_STRIDE];
    __shared__ half    sm_VT[256][20];
    __shared__ int32_t sm_sp_idx[16];
    __shared__ float   sm_red_m[16][2];
    __shared__ float   sm_red_l[16][2];

    const int32_t* my_sparse = topk_idx + (size_t)qi * top_k;
    for (int s_base = 0; s_base < top_k; s_base += 16) {
        if (lane < 16) {
            int s = s_base + lane;
            int kv_i = (s < top_k) ? my_sparse[s] : -1;
            if (kv_i < 0 || kv_i >= n_kv) kv_i = -1;
            sm_sp_idx[lane] = kv_i;
        }
        __syncwarp();
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            int idx = pass * 64 + lane;
            int c = idx >> 5, col = idx & 31, kv_i = sm_sp_idx[c];
            uint4 ku = make_uint4(0,0,0,0), vu = make_uint4(0,0,0,0);
            if (kv_i >= 0) {
                ku = sanitize_u4_f16(reinterpret_cast<const uint4*>(k_f16 + (size_t)kv_i * D_HEAD)[col]);
                vu = sanitize_u4_f16(reinterpret_cast<const uint4*>(v_f16 + (size_t)kv_i * D_HEAD)[col]);
            }
            reinterpret_cast<uint4*>(&sm_K[c][0])[col] = ku;
            const half* vh = reinterpret_cast<const half*>(&vu);
            int d0 = col * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm_VT[d0 + j][c] = vh[j];
        }
        __syncwarp();

        v4f s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kd = 0; kd < 16; ++kd) {
            const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_K[h][kd * 16 + g * 4]);
            v2u k_frag = {kp[0], kp[1]};
            s_acc = __builtin_mxc_mma_16x16x16f16(k_frag, q_frag[kd], s_acc);
        }
        int c0 = g * 4;
        bool v0 = (sm_sp_idx[c0+0] >= 0), v1 = (sm_sp_idx[c0+1] >= 0), v2 = (sm_sp_idx[c0+2] >= 0), v3 = (sm_sp_idx[c0+3] >= 0);
        float s0 = v0 ? s_acc[0] : -1e30f, s1 = v1 ? s_acc[1] : -1e30f;
        float s2 = v2 ? s_acc[2] : -1e30f, s3 = v3 ? s_acc[3] : -1e30f;
        float lmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffffffffffULL, lmax, 16));
        if (g == 0) sm_red_m[h][0] = lmax;
        if (g == 2) sm_red_m[h][1] = lmax;
        __syncwarp();
        float tmax = fmaxf(sm_red_m[h][0], sm_red_m[h][1]);
        if (tmax > -1e29f) {
            float m_new = (l_val > 0.0f) ? fmaxf(m_val, tmax) : tmax;
            float alpha = (l_val > 0.0f) ? exp2f((m_val - m_new) * LOG2E) : 0.0f;
            float p0 = v0 ? exp2f((s0 - m_new) * LOG2E) : 0.0f;
            float p1 = v1 ? exp2f((s1 - m_new) * LOG2E) : 0.0f;
            float p2 = v2 ? exp2f((s2 - m_new) * LOG2E) : 0.0f;
            float p3 = v3 ? exp2f((s3 - m_new) * LOG2E) : 0.0f;
            float lsum = (p0 + p1) + (p2 + p3);
            lsum += __shfl_xor_sync(0xffffffffffffffffULL, lsum, 16);
            if (g == 0) sm_red_l[h][0] = lsum;
            if (g == 2) sm_red_l[h][1] = lsum;
            __syncwarp();
            l_val = l_val * alpha + (sm_red_l[h][0] + sm_red_l[h][1]);
            m_val = m_new;
            #pragma unroll
            for (int vd = 0; vd < 16; ++vd) {
                o_frag[vd][0] *= alpha; o_frag[vd][1] *= alpha;
                o_frag[vd][2] *= alpha; o_frag[vd][3] *= alpha;
            }
            half2 ph0 = __floats2half2_rn(p0, p1), ph1 = __floats2half2_rn(p2, p3);
            v2u p_frag = {*reinterpret_cast<uint32_t*>(&ph0), *reinterpret_cast<uint32_t*>(&ph1)};
            #pragma unroll
            for (int vd = 0; vd < 16; ++vd) {
                const uint32_t* vp = reinterpret_cast<const uint32_t*>(&sm_VT[vd * 16 + h][g * 4]);
                v2u v_frag = {vp[0], vp[1]};
                o_frag[vd] = __builtin_mxc_mma_16x16x16f16(v_frag, p_frag, o_frag[vd]);
            }
        }
        __syncwarp();
    }
    float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float* dst_qh = dst_f32 + ((size_t)qi * N_HEADS + h) * D_HEAD;
    #pragma unroll
    for (int vd = 0; vd < 16; ++vd) {
        *reinterpret_cast<float4*>(dst_qh + vd * 16 + g * 4) =
            make_float4(o_frag[vd][0]*inv, o_frag[vd][1]*inv, o_frag[vd][2]*inv, o_frag[vd][3]*inv);
    }
}

void launch_dsa_mqa256_xcore(
    const float* q_f32, const half* k_f16, const half* v_f16, const int32_t* topk_idx,
    float* dst_f32, void* workspace, size_t workspace_bytes,
    int n_q, int n_kv, int top_k, int is_sparse, float scale, cudaStream_t stream
) {
    if (n_q <= 0) return;
    if (!is_sparse && n_q >= 16) {
        v23_prefill_mma_br4_256t_kernel<<<(n_q + 3) / 4, 256, 0, stream>>>(q_f32, k_f16, v_f16, dst_f32, n_q, n_kv, scale);
        return;
    }
    if (is_sparse && n_q >= 16) {
        v23_sparse_mma_1wave_64t_kernel<<<n_q, 64, 0, stream>>>(q_f32, k_f16, v_f16, topk_idx, dst_f32, n_q, n_kv, top_k, scale);
        return;
    }
    int eff_steps = is_sparse ? top_k : n_kv;
    int num_splits = 1;
    if (n_q < 56 && eff_steps >= 64) {
        int desired = (n_q <= 2) ? 56 : (n_q <= 4) ? 28 : (n_q <= 8) ? 14 : ((112 + n_q - 1) / n_q);
        int max_by_steps = eff_steps / 32;
        if (desired > max_by_steps) desired = max_by_steps;
        if (desired > 64) desired = 64;
        if (desired < 1) desired = 1;
        size_t need = (size_t)n_q * desired * N_HEADS * (D_HEAD + 2) * sizeof(float);
        if (need <= workspace_bytes) num_splits = desired;
    }
    float* part_o = nullptr; float* part_m = nullptr; float* part_l = nullptr;
    if (num_splits > 1) {
        size_t n_ml = (size_t)n_q * num_splits * N_HEADS;
        part_o = reinterpret_cast<float*>(workspace);
        part_m = part_o + n_ml * D_HEAD;
        part_l = part_m + n_ml;
    }
    v23_sharedkv_microtile_kernel<<<dim3(num_splits, n_q), 256, 0, stream>>>(
        q_f32, k_f16, v_f16, topk_idx, dst_f32, part_o, part_m, part_l, n_q, n_kv, top_k, is_sparse, scale, num_splits
    );
    if (num_splits > 1) {
        v23_combine_kernel<<<dim3(N_HEADS, n_q), 64, 0, stream>>>(part_o, part_m, part_l, dst_f32, n_q, num_splits);
    }
}
