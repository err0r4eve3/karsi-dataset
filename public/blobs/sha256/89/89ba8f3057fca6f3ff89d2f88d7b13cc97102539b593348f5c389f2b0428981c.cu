#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static constexpr int D_HEAD = 256;
static constexpr int N_HEADS = 16;
static constexpr int KV_STRIDE = 264; // 256 + 8 half padding (16-byte aligned, bank-conflict free)

static __device__ __forceinline__ float reduce_sum_16(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// ============================================================================
// 16-Head Shared-KV + Split-KV FP32 Online-Softmax Kernel
// CTA = 256 threads (16 heads x 16 threads/head; each thread owns 16 dims)
// SMEM = 16.56 KiB (<= 32 KiB -> >=2 CTAs/AP), 16x less KV HBM traffic!
// ============================================================================
static __global__ __launch_bounds__(256) void dsa_mqa256_sharedkv_fp32_kernel(
    const float* __restrict__ q_f32,      // [n_q, 16, 256]
    const half* __restrict__ k_f16,       // [n_kv, 256]
    const half* __restrict__ v_f16,       // [n_kv, 256]
    const int32_t* __restrict__ topk_idx, // [n_q, top_k] if is_sparse
    float* __restrict__ dst_f32,          // [n_q, 16, 256] if num_splits == 1
    float* __restrict__ part_o,           // [n_q, num_splits, 16, 256] if num_splits > 1
    float* __restrict__ part_m,           // [n_q, num_splits, 16]
    float* __restrict__ part_l,           // [n_q, num_splits, 16]
    int n_q, int n_kv, int top_k, int is_sparse, float scale, int num_splits
) {
    const int split_id = blockIdx.x;
    const int qi = blockIdx.y;
    if (qi >= n_q) return;

    const int tid = threadIdx.x;     // 0..255
    const int h = tid >> 4;          // 0..15 (query head)
    const int lane16 = tid & 15;     // 0..15 (16 dims per thread: lane16*16 .. lane16*16+15)

    // Load 16 dims of Q[qi, h] into registers (4 x float4)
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

    __shared__ half smem_K[16][KV_STRIDE]; // 8,448 B
    __shared__ half smem_V[16][KV_STRIDE]; // 8,448 B
    __shared__ int32_t smem_idx[16];       // 64 B

    const int r_in_group = tid >> 5; // 0..7
    const int c_u4 = tid & 31;       // 0..31 (32 uint4s = 256 halfs)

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

        // Cooperatively load K_tile[16][256] and V_tile[16][256] with 128-bit uint4 loads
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

        // Process up to 16 keys from SMEM (uniform branch on kv_i < 0)
        #pragma unroll 4
        for (int c = 0; c < 16; ++c) {
            if (smem_idx[c] < 0) continue;

            const half2* kp = reinterpret_cast<const half2*>(&smem_K[c][lane16 * 16]);
            float2 k0 = __half22float2(kp[0]);
            float2 k1 = __half22float2(kp[1]);
            float2 k2 = __half22float2(kp[2]);
            float2 k3 = __half22float2(kp[3]);
            float2 k4 = __half22float2(kp[4]);
            float2 k5 = __half22float2(kp[5]);
            float2 k6 = __half22float2(kp[6]);
            float2 k7 = __half22float2(kp[7]);

            float part = fmaf(q0.x, k0.x, q0.y * k0.y)
                       + fmaf(q0.z, k1.x, q0.w * k1.y)
                       + fmaf(q1.x, k2.x, q1.y * k2.y)
                       + fmaf(q1.z, k3.x, q1.w * k3.y)
                       + fmaf(q2.x, k4.x, q2.y * k4.y)
                       + fmaf(q2.z, k5.x, q2.w * k5.y)
                       + fmaf(q3.x, k6.x, q3.y * k6.y)
                       + fmaf(q3.z, k7.x, q3.w * k7.y);

            float score = reduce_sum_16(part) * scale;

            float m_new = (l_val > 0.0f) ? fmaxf(m_val, score) : score;
            float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_val = l_val * alpha + p;
            m_val = m_new;

            const half2* vp = reinterpret_cast<const half2*>(&smem_V[c][lane16 * 16]);
            float2 v0 = __half22float2(vp[0]);
            float2 v1 = __half22float2(vp[1]);
            float2 v2 = __half22float2(vp[2]);
            float2 v3 = __half22float2(vp[3]);
            float2 v4 = __half22float2(vp[4]);
            float2 v5 = __half22float2(vp[5]);
            float2 v6 = __half22float2(vp[6]);
            float2 v7 = __half22float2(vp[7]);

            o0.x = fmaf(o0.x, alpha, p * v0.x);
            o0.y = fmaf(o0.y, alpha, p * v0.y);
            o0.z = fmaf(o0.z, alpha, p * v1.x);
            o0.w = fmaf(o0.w, alpha, p * v1.y);
            o1.x = fmaf(o1.x, alpha, p * v2.x);
            o1.y = fmaf(o1.y, alpha, p * v2.y);
            o1.z = fmaf(o1.z, alpha, p * v3.x);
            o1.w = fmaf(o1.w, alpha, p * v3.y);
            o2.x = fmaf(o2.x, alpha, p * v4.x);
            o2.y = fmaf(o2.y, alpha, p * v4.y);
            o2.z = fmaf(o2.z, alpha, p * v5.x);
            o2.w = fmaf(o2.w, alpha, p * v5.y);
            o3.x = fmaf(o3.x, alpha, p * v6.x);
            o3.y = fmaf(o3.y, alpha, p * v6.y);
            o3.z = fmaf(o3.z, alpha, p * v7.x);
            o3.w = fmaf(o3.w, alpha, p * v7.y);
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

// ============================================================================
// Stage-2 LSE Combine Kernel for Split-KV
// ============================================================================
static __global__ __launch_bounds__(64) void dsa_mqa256_combine_kernel(
    const float* __restrict__ part_o, // [n_q, num_splits, 16, 256]
    const float* __restrict__ part_m, // [n_q, num_splits, 16]
    const float* __restrict__ part_l, // [n_q, num_splits, 16]
    float* __restrict__ dst_f32,      // [n_q, 16, 256]
    int n_q, int num_splits
) {
    const int h = blockIdx.x;     // 0..15
    const int qi = blockIdx.y;    // 0..n_q-1
    const int lane = threadIdx.x; // 0..63 (4 floats per lane)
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
                float w = expf(part_m[idx] - m_max);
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

    int total_steps = is_sparse ? top_k : n_kv;
    int num_splits = 1;
    if (workspace != nullptr && n_q < 56 && total_steps >= 64) {
        int target_ctas = 112;
        int desired = (target_ctas + n_q - 1) / n_q;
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

    dsa_mqa256_sharedkv_fp32_kernel<<<dim3(num_splits, n_q), 256, 0, stream>>>(
        q_f32, k_f16, v_f16, topk_idx, dst_f32, part_o, part_m, part_l,
        n_q, n_kv, top_k, is_sparse, scale, num_splits
    );

    if (num_splits > 1) {
        dsa_mqa256_combine_kernel<<<dim3(16, n_q), 64, 0, stream>>>(
            part_o, part_m, part_l, dst_f32, n_q, num_splits
        );
    }
}
