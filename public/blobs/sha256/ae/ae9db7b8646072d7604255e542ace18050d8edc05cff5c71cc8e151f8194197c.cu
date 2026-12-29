// op3_dsa_sparse_fattn cand2: Double-buffered LDS (B_K=8, 16.25 KiB) + Register Prefetch + Batched 64-idx Loads + Packed 4-Dot Shuffle + Adaptive Split-KV
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static constexpr float kLog2e = 1.4426950408889634f;
static constexpr int kBk = 8;
static constexpr int kBatchIdx = 64;
static constexpr int kThreads = 512; // 8 waves of 64 lanes, 2 heads per wave

static __device__ __forceinline__ float dsa_warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

__global__ void op3_dsa_fallback_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_pool,
    const half* __restrict__ v_pool,
    const int32_t* __restrict__ indices,
    float* __restrict__ out,
    int n_q, int H_q, int D, int top_k, float scale
) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    if (h >= H_q || qi >= n_q) return;

    const int lane = threadIdx.x;
    const float* q_row = q + ((size_t)qi * H_q + h) * D;
    const int32_t* idx_row = indices + (size_t)qi * top_k;
    float* o_row = out + ((size_t)qi * H_q + h) * D;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float q_reg[16];
    float o_reg[16];
    int elems = 0;
    for (int d = lane; d < D; d += 64) {
        q_reg[elems] = q_row[d];
        o_reg[elems] = 0.0f;
        elems++;
    }
    for (int s = 0; s < top_k; ++s) {
        int kv_idx = idx_row[s];
        if (kv_idx < 0) continue;
        const half* k_row = k_pool + (size_t)kv_idx * D;
        const half* v_row = v_pool + (size_t)kv_idx * D;
        float dot = 0.0f;
        for (int e = 0, d = lane; d < D; d += 64, ++e) {
            dot += q_reg[e] * __half2float(k_row[d]);
        }
        float score = dsa_warp_sum64(dot) * scale;
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        for (int e = 0, d = lane; d < D; d += 64, ++e) {
            o_reg[e] = o_reg[e] * alpha + p * __half2float(v_row[d]);
        }
        m_i = m_new;
    }
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int e = 0, d = lane; d < D; d += 64, ++e) {
        o_row[d] = o_reg[e] * inv_l;
    }
}

template <bool kIsSplit>
__global__ __launch_bounds__(kThreads) void op3_dsa_mqa16_d256_kernel(
    const float* __restrict__ q,          // [n_q, 16, 256]
    const half* __restrict__ k_pool,      // [N_kv, 256]
    const half* __restrict__ v_pool,      // [N_kv, 256]
    const int32_t* __restrict__ indices,  // [n_q, top_k]
    float* __restrict__ out,              // [n_q, 16, 256]
    float* __restrict__ mid_o,            // [n_q, num_splits, 16, 256]
    float* __restrict__ mid_m,            // [n_q, num_splits, 16] (log2 units)
    float* __restrict__ mid_l,            // [n_q, num_splits, 16]
    int n_q, int top_k, int num_splits, float scale_log2
) {
    const int qi = blockIdx.x;
    const int split_id = kIsSplit ? (int)blockIdx.y : 0;
    if (qi >= n_q) return;

    const int tid = threadIdx.x;     // 0..511
    const int wave = tid >> 6;       // 0..7
    const int lane = tid & 63;       // 0..63
    const int h0 = wave * 2;
    const int h1 = h0 + 1;

    int split_start = 0;
    int split_end = top_k;
    if (kIsSplit) {
        int chunk = (top_k + num_splits - 1) / num_splits;
        chunk = ((chunk + kBk - 1) / kBk) * kBk;
        split_start = split_id * chunk;
        split_end = split_start + chunk;
        if (split_end > top_k) split_end = top_k;
    }

    const float* q_base = q + (size_t)qi * (16 * 256);
    float4 q0 = reinterpret_cast<const float4*>(q_base + h0 * 256)[lane];
    float4 q1 = reinterpret_cast<const float4*>(q_base + h1 * 256)[lane];

    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    // Total LDS = 16,384 + 256 + 8 = 16,648 B (~16.25 KiB) -> fits 3 CTAs/CU
    __shared__ half s_K[2][kBk][256];
    __shared__ half s_V[2][kBk][256];
    __shared__ int s_idx[kBatchIdx];
    __shared__ uint64_t s_vmask64;

    // Thread mapping for cooperative 128-bit load:
    // Threads 0..255 load K (8 rows * 32 uint4s); threads 256..511 load V (8 rows * 32 uint4s)
    const bool is_v = (tid >= 256);
    const int ltid = tid & 255;
    const int ld_row = ltid >> 5;   // 0..7
    const int ld_col4 = ltid & 31;  // 0..31
    const half* pool = is_v ? v_pool : k_pool;
    half* s_buf0 = is_v ? &s_V[0][0][0] : &s_K[0][0][0];
    half* s_buf1 = is_v ? &s_V[1][0][0] : &s_K[1][0][0];

    const int32_t* idx_row = indices + (size_t)qi * top_k;

    for (int batch_start = split_start; batch_start < split_end; batch_start += kBatchIdx) {
        // Wave 0 loads 64 indices and clamps -1 to a valid index in the batch
        if (tid < 64) {
            int raw_idx = ((batch_start + tid) < split_end) ? idx_row[batch_start + tid] : -1;
            int max_idx = raw_idx;
            max_idx = max(max_idx, __shfl_xor_sync(0xffffffffffffffffULL, max_idx, 32, 64));
            max_idx = max(max_idx, __shfl_xor_sync(0xffffffffffffffffULL, max_idx, 16, 64));
            max_idx = max(max_idx, __shfl_xor_sync(0xffffffffffffffffULL, max_idx, 8, 64));
            max_idx = max(max_idx, __shfl_xor_sync(0xffffffffffffffffULL, max_idx, 4, 64));
            max_idx = max(max_idx, __shfl_xor_sync(0xffffffffffffffffULL, max_idx, 2, 64));
            max_idx = max(max_idx, __shfl_xor_sync(0xffffffffffffffffULL, max_idx, 1, 64));
            uint64_t vmask = __ballot_sync(0xffffffffffffffffULL, raw_idx >= 0);
            if (tid == 0) {
                s_vmask64 = vmask;
            }
            if (max_idx >= 0) {
                s_idx[tid] = (raw_idx >= 0) ? raw_idx : max_idx;
            }
        }
        __syncthreads();

        uint64_t vmask64 = s_vmask64;
        if (vmask64 == 0ULL) {
            continue;
        }

        // Collect active 8-token sub-tiles in this 64-token batch
        int active_subs[8];
        int n_active = 0;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            if ((vmask64 >> (s * 8)) & 0xFFULL) {
                active_subs[n_active++] = s;
            }
        }

        // Prologue: load first active sub-tile into buffer 0
        {
            int kv_idx0 = s_idx[active_subs[0] * 8 + ld_row];
            reinterpret_cast<uint4*>(s_buf0)[ltid] =
                reinterpret_cast<const uint4*>(pool + (size_t)kv_idx0 * 256)[ld_col4];
        }
        __syncthreads();

        // Double-buffered sub-tile loop (1 barrier per 8 tokens, global prefetch overlapped with compute)
        for (int i = 0; i < n_active; ++i) {
            const int sub = active_subs[i];
            const unsigned int vmask8 = (unsigned int)((vmask64 >> (sub * 8)) & 0xFFULL);

            uint4 kv_next;
            if (i + 1 < n_active) {
                int kv_idx_next = s_idx[active_subs[i + 1] * 8 + ld_row];
                kv_next = reinterpret_cast<const uint4*>(pool + (size_t)kv_idx_next * 256)[ld_col4];
            }

            const half (*sK_cur)[256] = (i & 1) ? s_K[1] : s_K[0];
            const half (*sV_cur)[256] = (i & 1) ? s_V[1] : s_V[0];

            float s0[kBk];
            float s1[kBk];
            float m_tile0 = -1e30f;
            float m_tile1 = -1e30f;

            // Q @ K^T in pairs (k, k+1) with packed 4-dot butterfly reduction (10 shuffles per 4 dots)
            #pragma unroll
            for (int k = 0; k < kBk; k += 2) {
                if ((vmask8 & (3u << k)) == 0u) {
                    s0[k] = -1e30f; s1[k] = -1e30f;
                    s0[k + 1] = -1e30f; s1[k + 1] = -1e30f;
                    continue;
                }
                uint2 ka = reinterpret_cast<const uint2*>(&sK_cur[k][lane * 4])[0];
                uint2 kb = reinterpret_cast<const uint2*>(&sK_cur[k + 1][lane * 4])[0];
                const __half2* kha = reinterpret_cast<const __half2*>(&ka);
                const __half2* khb = reinterpret_cast<const __half2*>(&kb);
                float2 kfa0 = __half22float2(kha[0]);
                float2 kfa1 = __half22float2(kha[1]);
                float2 kfb0 = __half22float2(khb[0]);
                float2 kfb1 = __half22float2(khb[1]);

                float d0a = q0.x * kfa0.x + q0.y * kfa0.y + q0.z * kfa1.x + q0.w * kfa1.y;
                float d1a = q1.x * kfa0.x + q1.y * kfa0.y + q1.z * kfa1.x + q1.w * kfa1.y;
                float d0b = q0.x * kfb0.x + q0.y * kfb0.y + q0.z * kfb1.x + q0.w * kfb1.y;
                float d1b = q1.x * kfb0.x + q1.y * kfb0.y + q1.z * kfb1.x + q1.w * kfb1.y;

                float send_x = (lane < 32) ? d0b : d0a;
                float send_y = (lane < 32) ? d1b : d1a;
                float recv_x = __shfl_xor_sync(0xffffffffffffffffULL, send_x, 32, 64);
                float recv_y = __shfl_xor_sync(0xffffffffffffffffULL, send_y, 32, 64);
                float p_x = ((lane < 32) ? d0a : d0b) + recv_x;
                float p_y = ((lane < 32) ? d1a : d1b) + recv_y;

                float send_xy = (lane & 16) ? p_x : p_y;
                float recv_xy = __shfl_xor_sync(0xffffffffffffffffULL, send_xy, 16, 64);
                float val = ((lane & 16) ? p_y : p_x) + recv_xy;

                val += __shfl_xor_sync(0xffffffffffffffffULL, val, 8, 64);
                val += __shfl_xor_sync(0xffffffffffffffffULL, val, 4, 64);
                val += __shfl_xor_sync(0xffffffffffffffffULL, val, 2, 64);
                val += __shfl_xor_sync(0xffffffffffffffffULL, val, 1, 64);

                float val_16 = __shfl_xor_sync(0xffffffffffffffffULL, val, 16, 64);
                float my_a = (lane & 16) ? val_16 : val;
                float my_b = (lane & 16) ? val : val_16;
                float other_a = __shfl_xor_sync(0xffffffffffffffffULL, my_a, 32, 64);
                float other_b = __shfl_xor_sync(0xffffffffffffffffULL, my_b, 32, 64);

                float sc0a = ((lane < 32) ? my_a : other_a) * scale_log2;
                float sc1a = ((lane < 32) ? my_b : other_b) * scale_log2;
                float sc0b = ((lane < 32) ? other_a : my_a) * scale_log2;
                float sc1b = ((lane < 32) ? other_b : my_b) * scale_log2;

                s0[k] = sc0a; s1[k] = sc1a;
                s0[k + 1] = sc0b; s1[k + 1] = sc1b;
                if (vmask8 & (1u << k)) {
                    m_tile0 = fmaxf(m_tile0, sc0a);
                    m_tile1 = fmaxf(m_tile1, sc1a);
                }
                if (vmask8 & (1u << (k + 1))) {
                    m_tile0 = fmaxf(m_tile0, sc0b);
                    m_tile1 = fmaxf(m_tile1, sc1b);
                }
            }

            float m_new0 = (l0 > 0.0f) ? fmaxf(m0, m_tile0) : m_tile0;
            float m_new1 = (l1 > 0.0f) ? fmaxf(m1, m_tile1) : m_tile1;
            float alpha0 = (l0 > 0.0f) ? exp2f(m0 - m_new0) : 0.0f;
            float alpha1 = (l1 > 0.0f) ? exp2f(m1 - m_new1) : 0.0f;

            l0 *= alpha0;
            l1 *= alpha1;
            o0.x *= alpha0; o0.y *= alpha0; o0.z *= alpha0; o0.w *= alpha0;
            o1.x *= alpha1; o1.y *= alpha1; o1.z *= alpha1; o1.w *= alpha1;

            #pragma unroll
            for (int k = 0; k < kBk; ++k) {
                if (!(vmask8 & (1u << k))) continue;
                float p0 = exp2f(s0[k] - m_new0);
                float p1 = exp2f(s1[k] - m_new1);
                l0 += p0;
                l1 += p1;

                uint2 v_u2 = reinterpret_cast<const uint2*>(&sV_cur[k][lane * 4])[0];
                const __half2* vh2 = reinterpret_cast<const __half2*>(&v_u2);
                float2 vf0 = __half22float2(vh2[0]);
                float2 vf1 = __half22float2(vh2[1]);
                o0.x = fmaf(p0, vf0.x, o0.x);
                o0.y = fmaf(p0, vf0.y, o0.y);
                o0.z = fmaf(p0, vf1.x, o0.z);
                o0.w = fmaf(p0, vf1.y, o0.w);
                o1.x = fmaf(p1, vf0.x, o1.x);
                o1.y = fmaf(p1, vf0.y, o1.y);
                o1.z = fmaf(p1, vf1.x, o1.z);
                o1.w = fmaf(p1, vf1.y, o1.w);
            }

            m0 = m_new0;
            m1 = m_new1;

            if (i + 1 < n_active) {
                half* s_dst = (i & 1) ? s_buf0 : s_buf1;
                reinterpret_cast<uint4*>(s_dst)[ltid] = kv_next;
            }
            __syncthreads();
        }
    }

    if (!kIsSplit) {
        float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float4 res0 = make_float4(o0.x * inv_l0, o0.y * inv_l0, o0.z * inv_l0, o0.w * inv_l0);
        float4 res1 = make_float4(o1.x * inv_l1, o1.y * inv_l1, o1.z * inv_l1, o1.w * inv_l1);
        float* o_base = out + (size_t)qi * (16 * 256);
        reinterpret_cast<float4*>(o_base + h0 * 256)[lane] = res0;
        reinterpret_cast<float4*>(o_base + h1 * 256)[lane] = res1;
    } else {
        const size_t split_head_base = ((size_t)qi * num_splits + split_id) * 16;
        if (lane == 0) {
            mid_m[split_head_base + h0] = m0;
            mid_m[split_head_base + h1] = m1;
            mid_l[split_head_base + h0] = l0;
            mid_l[split_head_base + h1] = l1;
        }
        float* mo_base = mid_o + split_head_base * 256;
        if (l0 > 0.0f) {
            reinterpret_cast<float4*>(mo_base + h0 * 256)[lane] = o0;
        }
        if (l1 > 0.0f) {
            reinterpret_cast<float4*>(mo_base + h1 * 256)[lane] = o1;
        }
    }
}

__global__ __launch_bounds__(64) void op3_dsa_combine_d256_kernel(
    const float* __restrict__ mid_o,
    const float* __restrict__ mid_m,
    const float* __restrict__ mid_l,
    float* __restrict__ out,
    int n_q, int num_splits
) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int lane = threadIdx.x;
    if (h >= 16 || qi >= n_q) return;

    float m_global = -1e30f;
    bool any_valid = false;
    for (int s = 0; s < num_splits; ++s) {
        size_t idx = ((size_t)qi * num_splits + s) * 16 + h;
        float ls = mid_l[idx];
        if (ls > 0.0f) {
            float ms = mid_m[idx];
            m_global = any_valid ? fmaxf(m_global, ms) : ms;
            any_valid = true;
        }
    }

    float* o_dst = out + ((size_t)qi * 16 + h) * 256;
    if (!any_valid) {
        reinterpret_cast<float4*>(o_dst)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float l_sum = 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < num_splits; ++s) {
        size_t idx = ((size_t)qi * num_splits + s) * 16 + h;
        float ls = mid_l[idx];
        if (ls > 0.0f) {
            float ms = mid_m[idx];
            float w = exp2f(ms - m_global);
            l_sum += w * ls;
            float4 vo = reinterpret_cast<const float4*>(mid_o + idx * 256)[lane];
            o_acc.x = fmaf(w, vo.x, o_acc.x);
            o_acc.y = fmaf(w, vo.y, o_acc.y);
            o_acc.z = fmaf(w, vo.z, o_acc.z);
            o_acc.w = fmaf(w, vo.w, o_acc.w);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    reinterpret_cast<float4*>(o_dst)[lane] = make_float4(
        o_acc.x * inv_l, o_acc.y * inv_l, o_acc.z * inv_l, o_acc.w * inv_l
    );
}

static int get_num_sms() {
    static int cached_sms = 0;
    if (cached_sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        int val = 0;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && val > 0) {
            cached_sms = val;
        } else {
            cached_sms = 56;
        }
    }
    return cached_sms;
}

void launch_op3_dsa(
    const float* q, const half* k_pool, const half* v_pool, const int32_t* indices, float* out,
    int n_q, int H_q, int D, int top_k, float scale, cudaStream_t stream
) {
    if (n_q <= 0 || H_q <= 0 || D <= 0) return;

    if (H_q != 16 || D != 256) {
        dim3 grid(H_q, n_q);
        dim3 block(64);
        op3_dsa_fallback_kernel<<<grid, block, 0, stream>>>(
            q, k_pool, v_pool, indices, out, n_q, H_q, D, top_k, scale
        );
        return;
    }

    const int num_sms = get_num_sms();
    const int target_ctas = num_sms * 3;
    const int max_splits_by_k = (top_k + 31) / 32;
    int num_splits = 1;
    if (n_q < num_sms * 2 && max_splits_by_k > 1) {
        num_splits = (target_ctas + n_q - 1) / n_q;
        if (num_splits > max_splits_by_k) num_splits = max_splits_by_k;
        if (num_splits > 64) num_splits = 64;
    }

    static float* d_ws = nullptr;
    static size_t ws_floats = 0;
    if (num_splits > 1) {
        const size_t n_slots = (size_t)n_q * num_splits * 16;
        const size_t need_floats = n_slots * 256 + n_slots * 2;
        if (need_floats > ws_floats) {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(stream, &cap_status);
            if (cap_status == cudaStreamCaptureStatusNone) {
                size_t alloc_floats = need_floats;
                if (alloc_floats < 4194304ULL) alloc_floats = 4194304ULL;
                float* new_ws = nullptr;
                if (cudaMalloc(&new_ws, alloc_floats * sizeof(float)) == cudaSuccess) {
                    if (d_ws) cudaFree(d_ws);
                    d_ws = new_ws;
                    ws_floats = alloc_floats;
                } else {
                    num_splits = 1;
                }
            } else {
                if (ws_floats >= (size_t)n_q * 2 * 16 * 258) {
                    num_splits = (int)(ws_floats / ((size_t)n_q * 16 * 258));
                    if (num_splits < 2) num_splits = 1;
                } else {
                    num_splits = 1;
                }
            }
        }
    }

    const float scale_log2 = scale * kLog2e;
    if (num_splits <= 1) {
        dim3 grid(n_q);
        dim3 block(kThreads);
        op3_dsa_mqa16_d256_kernel<false><<<grid, block, 0, stream>>>(
            q, k_pool, v_pool, indices, out, nullptr, nullptr, nullptr,
            n_q, top_k, 1, scale_log2
        );
    } else {
        const size_t n_slots = (size_t)n_q * num_splits * 16;
        float* mid_o = d_ws;
        float* mid_m = d_ws + n_slots * 256;
        float* mid_l = mid_m + n_slots;
        dim3 grid1(n_q, num_splits);
        dim3 block1(kThreads);
        op3_dsa_mqa16_d256_kernel<true><<<grid1, block1, 0, stream>>>(
            q, k_pool, v_pool, indices, nullptr, mid_o, mid_m, mid_l,
            n_q, top_k, num_splits, scale_log2
        );
        dim3 grid2(16, n_q);
        dim3 block2(64);
        op3_dsa_combine_d256_kernel<<<grid2, block2, 0, stream>>>(
            mid_o, mid_m, mid_l, out, n_q, num_splits
        );
    }
}
