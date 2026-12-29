// Step 1: 128-bit coalesced float4 Q/out + uint2 (64-bit) coalesced K/V + branchless sentinel clamp + unroll 2
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float dsa_warp_sum64(float x) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

__global__ void __launch_bounds__(64) op3_dsa_vec_kernel(
    const float* __restrict__ q,          // [n_q, H_q, D]
    const half* __restrict__ k_pool,      // [N_kv, D]
    const half* __restrict__ v_pool,      // [N_kv, D]
    const int32_t* __restrict__ indices,  // [n_q, top_k]
    float* __restrict__ out,              // [n_q, H_q, D]
    int n_q, int H_q, int D, int top_k, float scale
) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    if (h >= H_q || qi >= n_q) return;

    const int lane = threadIdx.x; // 0..63, 4 contiguous elems/lane for D=256
    const int d_off = lane * 4;

    const float4 qv = *reinterpret_cast<const float4*>(q + ((size_t)qi * H_q + h) * D + d_off);
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    const int32_t* idx_row = indices + (size_t)qi * top_k;
    for (int s = 0; s < top_k; ++s) {
        int raw_idx = idx_row[s];
        bool valid = (raw_idx >= 0);
        int kv_idx = valid ? raw_idx : 0;

        uint2 k_u2 = *reinterpret_cast<const uint2*>(k_pool + (size_t)kv_idx * D + d_off);
        uint2 v_u2 = *reinterpret_cast<const uint2*>(v_pool + (size_t)kv_idx * D + d_off);
        const half2* kh = reinterpret_cast<const half2*>(&k_u2);
        const half2* vh = reinterpret_cast<const half2*>(&v_u2);

        float2 kf0 = __half22float2(kh[0]);
        float2 kf1 = __half22float2(kh[1]);
        float dot = qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y;

        float score = valid ? (dsa_warp_sum64(dot) * scale) : -1e30f;
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = valid ? expf(score - m_new) : 0.0f;

        float2 vf0 = __half22float2(vh[0]);
        float2 vf1 = __half22float2(vh[1]);
        l_i = l_i * alpha + p;
        o0 = o0 * alpha + p * vf0.x;
        o1 = o1 * alpha + p * vf0.y;
        o2 = o2 * alpha + p * vf1.x;
        o3 = o3 * alpha + p * vf1.y;
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float4 ov = make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    *reinterpret_cast<float4*>(out + ((size_t)qi * H_q + h) * D + d_off) = ov;
}

void launch_op3_dsa(
    const float* q, const half* k_pool, const half* v_pool, const int32_t* indices, float* out,
    int n_q, int H_q, int D, int top_k, float scale, cudaStream_t stream
) {
    dim3 grid(H_q, n_q);
    dim3 block(64);
    op3_dsa_vec_kernel<<<grid, block, 0, stream>>>(q, k_pool, v_pool, indices, out, n_q, H_q, D, top_k, scale);
}
