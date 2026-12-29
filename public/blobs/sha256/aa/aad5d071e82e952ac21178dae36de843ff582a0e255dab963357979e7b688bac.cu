#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// Baseline reproducing per-(query, head) flash_attn_tile<256, 256>:
// Each (q_idx, head) runs its own block and reads shared K, V 16 separate times!
static __device__ __forceinline__ float w64_reduce_half(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __global__ void baseline_fattn_tile_256(
    const float* __restrict__ q_f32,     // [n_q, 16, 256]
    const half* __restrict__ k_f16,      // [n_kv, 256]
    const half* __restrict__ v_f16,      // [n_kv, 256]
    const int32_t* __restrict__ topk_idx,// [n_q, top_k] if is_sparse==1
    float* __restrict__ dst_f32,         // [n_q, 16, 256]
    int n_q, int n_kv, int top_k, int is_sparse, float scale
) {
    int h = blockIdx.x;   // 0..15
    int qi = blockIdx.y;  // 0..n_q-1
    int lane = threadIdx.x; // 0..63 (each lane owns 4 dims of D=256)
    if (qi >= n_q) return;

    const float4 q4 = reinterpret_cast<const float4*>(q_f32 + ((size_t)qi * 16 + h) * 256)[lane];
    float4 o4 = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -1e30f;
    float l = 0.0f;

    int steps = is_sparse ? top_k : (qi + 1 < n_kv ? qi + 1 : n_kv);
    __shared__ float sm_red[2];
    int valid_cnt = 0;

    for (int s = 0; s < steps; ++s) {
        int kv_i = is_sparse ? topk_idx[(size_t)qi * top_k + s] : s;
        if (kv_i < 0 || kv_i >= n_kv) continue;
        ++valid_cnt;
        const half2* kp = reinterpret_cast<const half2*>(k_f16 + (size_t)kv_i * 256) + lane * 2;
        float2 k0 = __half22float2(kp[0]);
        float2 k1 = __half22float2(kp[1]);
        float part = (q4.x * k0.x + q4.y * k0.y) + (q4.z * k1.x + q4.w * k1.y);
        float hr = w64_reduce_half(part);
        if (lane == 0)  sm_red[0] = hr;
        if (lane == 32) sm_red[1] = hr;
        __syncthreads();
        float score = (sm_red[0] + sm_red[1]) * scale;

        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;

        const half2* vp = reinterpret_cast<const half2*>(v_f16 + (size_t)kv_i * 256) + lane * 2;
        float2 v0 = __half22float2(vp[0]);
        float2 v1 = __half22float2(vp[1]);
        o4.x = o4.x * alpha + p * v0.x;
        o4.y = o4.y * alpha + p * v0.y;
        o4.z = o4.z * alpha + p * v1.x;
        o4.w = o4.w * alpha + p * v1.y;
    }

    float inv_l = (valid_cnt > 0 && l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 res = {o4.x * inv_l, o4.y * inv_l, o4.z * inv_l, o4.w * inv_l};
    reinterpret_cast<float4*>(dst_f32 + ((size_t)qi * 16 + h) * 256)[lane] = res;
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
    (void)workspace; (void)workspace_bytes;
    baseline_fattn_tile_256<<<dim3(16, n_q), 64, 0, stream>>>(
        q_f32, k_f16, v_f16, topk_idx, dst_f32, n_q, n_kv, top_k, is_sparse, scale
    );
}
