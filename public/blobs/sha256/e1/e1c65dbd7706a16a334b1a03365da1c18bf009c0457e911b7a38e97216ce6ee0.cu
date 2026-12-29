// Step 5: Shape-adaptive MQA WSM + Split-K
// - Small n_q (<=16): 1024-thread Split-K S=56/n_q (20x+ on Cases 1-4)
// - Large n_q (>16):  512-thread (8 warps = 2 heads/warp, 16 heads/CTA) TILE_S=16 WSM (16x KV reuse + 2 CTAs/CU)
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
constexpr int MAX_SLOTS = 64;

__device__ float g_split_o[MAX_SLOTS * 16 * 256];
__device__ float g_split_ml[MAX_SLOTS * 16 * 2];

__global__ void __launch_bounds__(1024) op3_dsa_wsm1024_splitk_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
    const int32_t* __restrict__ indices,
    float* __restrict__ out,
    int n_q, int H_q, int D, int top_k, float scale, int S
) {
    const int qi = blockIdx.x;
    const int split = blockIdx.y;
    if (qi >= n_q || split >= S) return;

    const int tid = threadIdx.x;
    const int h = tid >> 6;
    const int lane = tid & 63;
    const int d_off = lane * 4;

    __shared__ half smem_k[TILE_S][256];
    __shared__ half smem_v[TILE_S][256];
    __shared__ int32_t smem_idx[TILE_S];
    __shared__ uint8_t smem_valid[TILE_S];

    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (h < H_q) {
        qv = *reinterpret_cast<const float4*>(q + ((size_t)qi * H_q + h) * D + d_off);
    }
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    const int s_begin = (split * top_k) / S;
    const int s_end   = ((split + 1) * top_k) / S;
    const int32_t* idx_row = indices + (size_t)qi * top_k;

    const int load_is_v = tid >> 9;
    const int ltid = tid & 511;
    const int load_row = ltid >> 5;
    const int load_col = (ltid & 31) * 8;

    for (int s0 = s_begin; s0 < s_end; s0 += TILE_S) {
        int tile_len = s_end - s0;
        if (tile_len > TILE_S) tile_len = TILE_S;

        if (tid < TILE_S) {
            int raw = (tid < tile_len) ? idx_row[s0 + tid] : -1;
            smem_valid[tid] = (raw >= 0) ? 1 : 0;
            smem_idx[tid] = (raw >= 0) ? raw : 0;
        }
        __syncthreads();

        int kv_idx = smem_idx[load_row];
        if (load_is_v == 0) {
            *reinterpret_cast<int4*>(&smem_k[load_row][load_col]) =
                *reinterpret_cast<const int4*>(k_pool + (size_t)kv_idx * D + load_col);
        } else {
            *reinterpret_cast<int4*>(&smem_v[load_row][load_col]) =
                *reinterpret_cast<const int4*>(v_pool + (size_t)kv_idx * D + load_col);
        }
        __syncthreads();

        if (h < H_q) {
            float scores[TILE_S];
            float tile_max = -1e30f;
            bool any_valid = false;

            #pragma unroll
            for (int t = 0; t < TILE_S; ++t) {
                if (smem_valid[t]) {
                    uint2 ku = *reinterpret_cast<const uint2*>(&smem_k[t][d_off]);
                    const half2* kh = reinterpret_cast<const half2*>(&ku);
                    float2 kf0 = __half22float2(kh[0]);
                    float2 kf1 = __half22float2(kh[1]);
                    float dot = qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y;
                    float sc = dsa_warp_sum64(dot) * scale;
                    scores[t] = sc;
                    if (!any_valid || sc > tile_max) tile_max = sc;
                    any_valid = true;
                } else {
                    scores[t] = -1e30f;
                }
            }

            if (any_valid) {
                float m_new = (l_i > 0.0f) ? fmaxf(m_i, tile_max) : tile_max;
                float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                l_i *= alpha;
                o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;

                #pragma unroll
                for (int t = 0; t < TILE_S; ++t) {
                    if (smem_valid[t]) {
                        float p = expf(scores[t] - m_new);
                        l_i += p;
                        uint2 vu = *reinterpret_cast<const uint2*>(&smem_v[t][d_off]);
                        const half2* vh = reinterpret_cast<const half2*>(&vu);
                        float2 vf0 = __half22float2(vh[0]);
                        float2 vf1 = __half22float2(vh[1]);
                        o0 += p * vf0.x;
                        o1 += p * vf0.y;
                        o2 += p * vf1.x;
                        o3 += p * vf1.y;
                    }
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (h < H_q) {
        size_t slot_head = (size_t)(qi * S + split) * H_q + h;
        *reinterpret_cast<float4*>(g_split_o + slot_head * D + d_off) = make_float4(o0, o1, o2, o3);
        if (lane == 0) {
            g_split_ml[slot_head * 2 + 0] = m_i;
            g_split_ml[slot_head * 2 + 1] = l_i;
        }
    }
}

__global__ void __launch_bounds__(64) op3_dsa_splitk_combine_kernel(
    float* __restrict__ out, int n_q, int H_q, int D, int S
) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    if (h >= H_q || qi >= n_q) return;
    const int d_off = threadIdx.x * 4;

    float m_max = -1e30f;
    bool any = false;
    for (int s = 0; s < S; ++s) {
        size_t slot_head = (size_t)(qi * S + s) * H_q + h;
        float ms = g_split_ml[slot_head * 2 + 0];
        float ls = g_split_ml[slot_head * 2 + 1];
        if (ls > 0.0f) {
            if (!any || ms > m_max) m_max = ms;
            any = true;
        }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float l_tot = 0.0f;
    if (any) {
        for (int s = 0; s < S; ++s) {
            size_t slot_head = (size_t)(qi * S + s) * H_q + h;
            float ms = g_split_ml[slot_head * 2 + 0];
            float ls = g_split_ml[slot_head * 2 + 1];
            if (ls > 0.0f) {
                float w = expf(ms - m_max);
                l_tot += w * ls;
                float4 ov = *reinterpret_cast<const float4*>(g_split_o + slot_head * D + d_off);
                a0 += w * ov.x; a1 += w * ov.y; a2 += w * ov.z; a3 += w * ov.w;
            }
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    *reinterpret_cast<float4*>(out + ((size_t)qi * H_q + h) * D + d_off) =
        make_float4(a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l);
}

// Large n_q kernel: 8 warps (512 threads) = 16 heads/CTA (2 heads/warp), TILE_S=16 in WSM
__global__ void __launch_bounds__(512) op3_dsa_wsm512_2head_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
    const int32_t* __restrict__ indices,
    float* __restrict__ out,
    int n_q, int H_q, int D, int top_k, float scale
) {
    const int qi = blockIdx.x;
    if (qi >= n_q) return;

    const int tid = threadIdx.x;   // 0..511
    const int warp_id = tid >> 6;  // 0..7
    const int lane = tid & 63;     // 0..63
    const int d_off = lane * 4;

    __shared__ half smem_k[TILE_S][256];
    __shared__ half smem_v[TILE_S][256];
    __shared__ int32_t smem_idx[TILE_S];
    __shared__ uint8_t smem_valid[TILE_S];

    const int h0 = warp_id;
    const int h1 = warp_id + 8;

    float4 qv0 = (h0 < H_q) ? *reinterpret_cast<const float4*>(q + ((size_t)qi * H_q + h0) * D + d_off) : make_float4(0,0,0,0);
    float4 qv1 = (h1 < H_q) ? *reinterpret_cast<const float4*>(q + ((size_t)qi * H_q + h1) * D + d_off) : make_float4(0,0,0,0);

    float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    const int32_t* idx_row = indices + (size_t)qi * top_k;
    const int load_row = tid >> 5;       // 0..15
    const int load_col = (tid & 31) * 8; // 0, 8, ..., 248

    for (int s0 = 0; s0 < top_k; s0 += TILE_S) {
        int tile_len = top_k - s0;
        if (tile_len > TILE_S) tile_len = TILE_S;

        if (tid < TILE_S) {
            int raw = (tid < tile_len) ? idx_row[s0 + tid] : -1;
            smem_valid[tid] = (raw >= 0) ? 1 : 0;
            smem_idx[tid] = (raw >= 0) ? raw : 0;
        }
        __syncthreads();

        int kv_idx = smem_idx[load_row];
        *reinterpret_cast<int4*>(&smem_k[load_row][load_col]) =
            *reinterpret_cast<const int4*>(k_pool + (size_t)kv_idx * D + load_col);
        *reinterpret_cast<int4*>(&smem_v[load_row][load_col]) =
            *reinterpret_cast<const int4*>(v_pool + (size_t)kv_idx * D + load_col);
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

            float d0 = qv0.x * kf0.x + qv0.y * kf0.y + qv0.z * kf1.x + qv0.w * kf1.y;
            float d1 = qv1.x * kf0.x + qv1.y * kf0.y + qv1.z * kf1.x + qv1.w * kf1.y;

            float sc0 = dsa_warp_sum64(d0) * scale;
            float sc1 = dsa_warp_sum64(d1) * scale;

            float mn0 = fmaxf(m0, sc0);
            float a0 = expf(m0 - mn0);
            float p0 = expf(sc0 - mn0);
            l0 = l0 * a0 + p0;
            o0_0 = o0_0 * a0 + p0 * vf0.x;
            o0_1 = o0_1 * a0 + p0 * vf0.y;
            o0_2 = o0_2 * a0 + p0 * vf1.x;
            o0_3 = o0_3 * a0 + p0 * vf1.y;
            m0 = mn0;

            float mn1 = fmaxf(m1, sc1);
            float a1 = expf(m1 - mn1);
            float p1 = expf(sc1 - mn1);
            l1 = l1 * a1 + p1;
            o1_0 = o1_0 * a1 + p1 * vf0.x;
            o1_1 = o1_1 * a1 + p1 * vf0.y;
            o1_2 = o1_2 * a1 + p1 * vf1.x;
            o1_3 = o1_3 * a1 + p1 * vf1.y;
            m1 = mn1;
        }
        __syncthreads();
    }

    if (h0 < H_q) {
        float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        *reinterpret_cast<float4*>(out + ((size_t)qi * H_q + h0) * D + d_off) =
            make_float4(o0_0 * inv_l, o0_1 * inv_l, o0_2 * inv_l, o0_3 * inv_l);
    }
    if (h1 < H_q) {
        float inv_l = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        *reinterpret_cast<float4*>(out + ((size_t)qi * H_q + h1) * D + d_off) =
            make_float4(o1_0 * inv_l, o1_1 * inv_l, o1_2 * inv_l, o1_3 * inv_l);
    }
}

void launch_op3_dsa(
    const float* q, const half* k_pool, const half* v_pool, const int32_t* indices, float* out,
    int n_q, int H_q, int D, int top_k, float scale, cudaStream_t stream
) {
    if (n_q <= 16) {
        int S = 56 / n_q;
        if (n_q * S > MAX_SLOTS) S = MAX_SLOTS / n_q;
        if (S < 1) S = 1;
        dim3 grid(n_q, S);
        dim3 block(1024);
        op3_dsa_wsm1024_splitk_kernel<<<grid, block, 0, stream>>>(
            q, k_pool, v_pool, indices, out, n_q, H_q, D, top_k, scale, S
        );
        dim3 cgrid(H_q, n_q);
        dim3 cblock(64);
        op3_dsa_splitk_combine_kernel<<<cgrid, cblock, 0, stream>>>(out, n_q, H_q, D, S);
    } else {
        dim3 grid(n_q);
        dim3 block(512);
        op3_dsa_wsm512_2head_kernel<<<grid, block, 0, stream>>>(
            q, k_pool, v_pool, indices, out, n_q, H_q, D, top_k, scale
        );
    }
}
