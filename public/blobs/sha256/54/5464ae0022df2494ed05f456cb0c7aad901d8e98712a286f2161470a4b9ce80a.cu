// Step 4: Shape-adaptive MQA WSM + Split-K
// - Small n_q (<=16): 1024-thread (16 heads/CTA) WSM + Split-K (S=~56/n_q) to saturate all 56 CUs
// - Large n_q (>16):  256-thread (4 heads/CTA, 1 warp/head) WSM TILE_S=8 (4x KV reuse + high multi-CTA occupancy)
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

constexpr int TILE_S_BIG = 16;
constexpr int TILE_S_LRG = 8;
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

    __shared__ half smem_k[TILE_S_BIG][256];
    __shared__ half smem_v[TILE_S_BIG][256];
    __shared__ int32_t smem_idx[TILE_S_BIG];
    __shared__ uint8_t smem_valid[TILE_S_BIG];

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

    for (int s0 = s_begin; s0 < s_end; s0 += TILE_S_BIG) {
        int tile_len = s_end - s0;
        if (tile_len > TILE_S_BIG) tile_len = TILE_S_BIG;

        if (tid < TILE_S_BIG) {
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
            float scores[TILE_S_BIG];
            float tile_max = -1e30f;
            bool any_valid = false;

            #pragma unroll
            for (int t = 0; t < TILE_S_BIG; ++t) {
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
                for (int t = 0; t < TILE_S_BIG; ++t) {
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

// Large n_q kernel: 4 warps (256 threads) = 4 heads/CTA (1 warp/head), TILE_S=8 in WSM (8 KiB -> high CTA/CU occupancy)
__global__ void __launch_bounds__(256) op3_dsa_wsm256_4head_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
    const int32_t* __restrict__ indices,
    float* __restrict__ out,
    int n_q, int H_q, int D, int top_k, float scale
) {
    const int h_grp = blockIdx.x; // 0..3
    const int qi = blockIdx.y;
    if (qi >= n_q) return;

    const int tid = threadIdx.x;   // 0..255
    const int warp_id = tid >> 6;  // 0..3
    const int lane = tid & 63;     // 0..63
    const int h = h_grp * 4 + warp_id;
    const int d_off = lane * 4;

    __shared__ half smem_k[TILE_S_LRG][256];
    __shared__ half smem_v[TILE_S_LRG][256];
    __shared__ int32_t smem_idx[TILE_S_LRG];
    __shared__ uint8_t smem_valid[TILE_S_LRG];

    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (h < H_q) {
        qv = *reinterpret_cast<const float4*>(q + ((size_t)qi * H_q + h) * D + d_off);
    }
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    const int32_t* idx_row = indices + (size_t)qi * top_k;
    const int load_row = tid >> 5;       // 0..7
    const int load_col = (tid & 31) * 8; // 0, 8, ..., 248

    for (int s0 = 0; s0 < top_k; s0 += TILE_S_LRG) {
        int tile_len = top_k - s0;
        if (tile_len > TILE_S_LRG) tile_len = TILE_S_LRG;

        if (tid < TILE_S_LRG) {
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

        if (h < H_q) {
            float scores[TILE_S_LRG];
            float tile_max = -1e30f;
            bool any_valid = false;

            #pragma unroll
            for (int t = 0; t < TILE_S_LRG; ++t) {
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
                for (int t = 0; t < TILE_S_LRG; ++t) {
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
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        *reinterpret_cast<float4*>(out + ((size_t)qi * H_q + h) * D + d_off) =
            make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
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
        int h_groups = (H_q + 3) / 4;
        dim3 grid(h_groups, n_q);
        dim3 block(256);
        op3_dsa_wsm256_4head_kernel<<<grid, block, 0, stream>>>(
            q, k_pool, v_pool, indices, out, n_q, H_q, D, top_k, scale
        );
    }
}
