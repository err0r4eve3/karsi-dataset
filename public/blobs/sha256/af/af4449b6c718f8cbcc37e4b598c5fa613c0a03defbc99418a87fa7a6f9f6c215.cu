// Step 2: 16-head MQA WSM KV reuse (4 warps = 256 threads/CTA, 4 heads/warp, TILE_S=16 int4 coalesced staging)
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

constexpr int TILE_S = 16;

__global__ void __launch_bounds__(256) op3_dsa_wsm_mqa_kernel(
    const float* __restrict__ q,          // [n_q, H_q, D]
    const half* __restrict__ k_pool,      // [N_kv, D]
    const half* __restrict__ v_pool,      // [N_kv, D]
    const int32_t* __restrict__ indices,  // [n_q, top_k]
    float* __restrict__ out,              // [n_q, H_q, D]
    int n_q, int H_q, int D, int top_k, float scale
) {
    const int qi = blockIdx.x;
    if (qi >= n_q) return;

    const int tid = threadIdx.x;      // 0..255
    const int warp_id = tid >> 6;     // 0..3
    const int lane = tid & 63;        // 0..63
    const int d_off = lane * 4;

    __shared__ half smem_k[TILE_S][256];
    __shared__ half smem_v[TILE_S][256];
    __shared__ int32_t smem_idx[TILE_S];
    __shared__ uint8_t smem_valid[TILE_S];

    // Each warp handles 4 query heads: h = warp_id * 4 + j
    float4 qv[4];
    float o0[4], o1[4], o2[4], o3[4];
    float m_i[4], l_i[4];

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int h = warp_id * 4 + j;
        if (h < H_q) {
            qv[j] = *reinterpret_cast<const float4*>(q + ((size_t)qi * H_q + h) * D + d_off);
        } else {
            qv[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        o0[j] = 0.0f; o1[j] = 0.0f; o2[j] = 0.0f; o3[j] = 0.0f;
        m_i[j] = -1e30f;
        l_i[j] = 0.0f;
    }

    const int32_t* idx_row = indices + (size_t)qi * top_k;
    const int col = (tid & 31) * 8; // 0, 8, ..., 248 (128-bit int4 = 8 halfs)
    const int r0 = tid >> 5;        // 0..7
    const int r1 = r0 + 8;          // 8..15

    for (int s0 = 0; s0 < top_k; s0 += TILE_S) {
        if (tid < TILE_S) {
            int raw = (s0 + tid < top_k) ? idx_row[s0 + tid] : -1;
            smem_valid[tid] = (raw >= 0) ? 1 : 0;
            smem_idx[tid] = (raw >= 0) ? raw : 0;
        }
        __syncthreads();

        int kv0 = smem_idx[r0];
        int kv1 = smem_idx[r1];
        *reinterpret_cast<int4*>(&smem_k[r0][col]) = *reinterpret_cast<const int4*>(k_pool + (size_t)kv0 * D + col);
        *reinterpret_cast<int4*>(&smem_k[r1][col]) = *reinterpret_cast<const int4*>(k_pool + (size_t)kv1 * D + col);
        *reinterpret_cast<int4*>(&smem_v[r0][col]) = *reinterpret_cast<const int4*>(v_pool + (size_t)kv0 * D + col);
        *reinterpret_cast<int4*>(&smem_v[r1][col]) = *reinterpret_cast<const int4*>(v_pool + (size_t)kv1 * D + col);
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < TILE_S; ++t) {
            if (!smem_valid[t]) continue;
            uint2 ku = *reinterpret_cast<const uint2*>(&smem_k[t][d_off]);
            uint2 vu = *reinterpret_cast<const uint2*>(&smem_v[t][d_off]);
            const half2* kh = reinterpret_cast<const half2*>(&ku);
            const half2* vh = reinterpret_cast<const half2*>(&vu);
            float2 kf0 = __half22float2(kh[0]);
            float2 kf1 = __half22float2(kh[1]);
            float2 vf0 = __half22float2(vh[0]);
            float2 vf1 = __half22float2(vh[1]);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float dot = qv[j].x * kf0.x + qv[j].y * kf0.y + qv[j].z * kf1.x + qv[j].w * kf1.y;
                float score = dsa_warp_sum64(dot) * scale;
                float m_new = fmaxf(m_i[j], score);
                float alpha = expf(m_i[j] - m_new);
                float p = expf(score - m_new);
                l_i[j] = l_i[j] * alpha + p;
                o0[j] = o0[j] * alpha + p * vf0.x;
                o1[j] = o1[j] * alpha + p * vf0.y;
                o2[j] = o2[j] * alpha + p * vf1.x;
                o3[j] = o3[j] * alpha + p * vf1.y;
                m_i[j] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int h = warp_id * 4 + j;
        if (h < H_q) {
            float inv_l = (l_i[j] > 0.0f) ? (1.0f / l_i[j]) : 0.0f;
            float4 ov = make_float4(o0[j] * inv_l, o1[j] * inv_l, o2[j] * inv_l, o3[j] * inv_l);
            *reinterpret_cast<float4*>(out + ((size_t)qi * H_q + h) * D + d_off) = ov;
        }
    }
}

void launch_op3_dsa(
    const float* q, const half* k_pool, const half* v_pool, const int32_t* indices, float* out,
    int n_q, int H_q, int D, int top_k, float scale, cudaStream_t stream
) {
    dim3 grid(n_q);
    dim3 block(256);
    op3_dsa_wsm_mqa_kernel<<<grid, block, 0, stream>>>(q, k_pool, v_pool, indices, out, n_q, H_q, D, top_k, scale);
}
