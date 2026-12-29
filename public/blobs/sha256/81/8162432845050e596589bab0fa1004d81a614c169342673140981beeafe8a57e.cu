// op3_dsa_sparse_fattn: MQA Head-Grouped (16 heads/CTA) + 128-bit Vectorized LDS Gather + Adaptive Split-KV + exp2f
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static constexpr float kLog2e = 1.4426950408889634f;
static constexpr int kBk = 16;
static constexpr int kThreads = 512; // 8 waves of 64 lanes, 2 heads per wave

static __device__ __forceinline__ float dsa_warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

// Fallback baseline kernel for unexpected (H_q != 16 || D != 256) shapes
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

    for (int d_off = 0; d_off < D; d_off += 256) {
        // Only valid if D <= 256 or handled per element; general loop below
    }
    // General fallback matching baseline semantics
    float m_i = -1e30f;
    float l_i = 0.0f;
    // Assume D <= 1024; 16 regs per lane max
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

// Fast-path fused kernel for H_q=16, D=256.
// If num_splits == 1, writes directly to `out` (mid_m == nullptr).
// If num_splits > 1, writes partial (o, m, l) to `mid_o`, `mid_m`, `mid_l`.
template <bool kIsSplit>
__global__ __launch_bounds__(kThreads) void op3_dsa_mqa16_d256_kernel(
    const float* __restrict__ q,          // [n_q, 16, 256]
    const half* __restrict__ k_pool,      // [N_kv, 256]
    const half* __restrict__ v_pool,      // [N_kv, 256]
    const int32_t* __restrict__ indices,  // [n_q, top_k]
    float* __restrict__ out,              // [n_q, 16, 256] (used when !kIsSplit)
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

    // Split range along top_k aligned to kBk when possible
    int split_start = 0;
    int split_end = top_k;
    if constexpr (kIsSplit) {
        int chunk = (top_k + num_splits - 1) / num_splits;
        chunk = ((chunk + kBk - 1) / kBk) * kBk;
        split_start = split_id * chunk;
        split_end = split_start + chunk;
        if (split_end > top_k) split_end = top_k;
    }

    // Load Q into registers once (4 consecutive floats per lane = 128-bit float4)
    const float* q_base = q + (size_t)qi * (16 * 256);
    float4 q0 = reinterpret_cast<const float4*>(q_base + h0 * 256)[lane];
    float4 q1 = reinterpret_cast<const float4*>(q_base + h1 * 256)[lane];

    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    __shared__ int s_idx[kBk];
    __shared__ unsigned int s_valid_mask;
    __shared__ half s_K[kBk][256];
    __shared__ half s_V[kBk][256];

    const int32_t* idx_row = indices + (size_t)qi * top_k;

    for (int tile_start = split_start; tile_start < split_end; tile_start += kBk) {
        // Step 1: Wave 0 loads up to 16 indices and checks validity via warp shuffles
        if (tid < 64) {
            int raw_idx = -1;
            if (tid < kBk && (tile_start + tid) < split_end) {
                raw_idx = idx_row[tile_start + tid];
            }
            int max_idx = raw_idx;
            max_idx = max(max_idx, __shfl_xor_sync(0xffffffffffffffffULL, max_idx, 8, 64));
            max_idx = max(max_idx, __shfl_xor_sync(0xffffffffffffffffULL, max_idx, 4, 64));
            max_idx = max(max_idx, __shfl_xor_sync(0xffffffffffffffffULL, max_idx, 2, 64));
            max_idx = max(max_idx, __shfl_xor_sync(0xffffffffffffffffULL, max_idx, 1, 64));
            uint64_t vmask = __ballot_sync(0xffffffffffffffffULL, raw_idx >= 0);
            if (tid == 0) {
                s_valid_mask = (unsigned int)(vmask & 0xFFFFu);
            }
            if (tid < kBk && max_idx >= 0) {
                s_idx[tid] = (raw_idx >= 0) ? raw_idx : max_idx;
            }
        }
        __syncthreads();

        unsigned int vmask = s_valid_mask;
        if (vmask == 0u) {
            continue;
        }

        // Step 2: Cooperative 128-bit coalesced load of K and V into LDS
        // 512 threads -> 16 rows * 32 uint4s/row = 1 uint4 for K and 1 uint4 for V per thread
        {
            const int row = tid >> 5;   // 0..15
            const int col4 = tid & 31;  // 0..31
            const int kv_idx = s_idx[row];
            uint4 k_vec = reinterpret_cast<const uint4*>(k_pool + (size_t)kv_idx * 256)[col4];
            uint4 v_vec = reinterpret_cast<const uint4*>(v_pool + (size_t)kv_idx * 256)[col4];
            reinterpret_cast<uint4*>(&s_K[row][0])[col4] = k_vec;
            reinterpret_cast<uint4*>(&s_V[row][0])[col4] = v_vec;
        }
        __syncthreads();

        // Step 3: Q @ K^T for 2 heads across 16 KV tokens using packed 2-head butterfly reduction
        float s0[kBk];
        float s1[kBk];
        float m_tile0 = -1e30f;
        float m_tile1 = -1e30f;

        #pragma unroll
        for (int k = 0; k < kBk; ++k) {
            if (!(vmask & (1u << k))) {
                s0[k] = -1e30f;
                s1[k] = -1e30f;
                continue;
            }
            uint2 k_u2 = reinterpret_cast<const uint2*>(&s_K[k][lane * 4])[0];
            const __half2* kh2 = reinterpret_cast<const __half2*>(&k_u2);
            float2 kf0 = __half22float2(kh2[0]);
            float2 kf1 = __half22float2(kh2[1]);
            float d0 = q0.x * kf0.x + q0.y * kf0.y + q0.z * kf1.x + q0.w * kf1.y;
            float d1 = q1.x * kf0.x + q1.y * kf0.y + q1.z * kf1.x + q1.w * kf1.y;

            // Packed 2-head reduction across 64 lanes (7 shuffles instead of 12)
            float other = __shfl_xor_sync(0xffffffffffffffffULL, (lane < 32) ? d1 : d0, 32, 64);
            float d = ((lane < 32) ? d0 : d1) + other;
            d += __shfl_xor_sync(0xffffffffffffffffULL, d, 16, 64);
            d += __shfl_xor_sync(0xffffffffffffffffULL, d, 8, 64);
            d += __shfl_xor_sync(0xffffffffffffffffULL, d, 4, 64);
            d += __shfl_xor_sync(0xffffffffffffffffULL, d, 2, 64);
            d += __shfl_xor_sync(0xffffffffffffffffULL, d, 1, 64);
            float d_other = __shfl_xor_sync(0xffffffffffffffffULL, d, 32, 64);
            float sc0 = ((lane < 32) ? d : d_other) * scale_log2;
            float sc1 = ((lane < 32) ? d_other : d) * scale_log2;
            s0[k] = sc0;
            s1[k] = sc1;
            m_tile0 = fmaxf(m_tile0, sc0);
            m_tile1 = fmaxf(m_tile1, sc1);
        }

        // Step 4: Online softmax rescale once per tile + P @ V accumulation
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
            if (!(vmask & (1u << k))) continue;
            float p0 = exp2f(s0[k] - m_new0);
            float p1 = exp2f(s1[k] - m_new1);
            l0 += p0;
            l1 += p1;

            uint2 v_u2 = reinterpret_cast<const uint2*>(&s_V[k][lane * 4])[0];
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
        __syncthreads();
    }

    if constexpr (!kIsSplit) {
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

// Stage-2 Combine kernel: 1 wave (64 lanes) per (qi, h), 128-bit float4 loads/stores
__global__ __launch_bounds__(64) void op3_dsa_combine_d256_kernel(
    const float* __restrict__ mid_o,  // [n_q, num_splits, 16, 256]
    const float* __restrict__ mid_m,  // [n_q, num_splits, 16] (log2 units)
    const float* __restrict__ mid_l,  // [n_q, num_splits, 16]
    float* __restrict__ out,          // [n_q, 16, 256]
    int n_q, int num_splits
) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int lane = threadIdx.x; // 0..63 -> 4 elems
    if (h >= 16 || qi >= n_q) return;

    // Pass 1: find global max across splits with l_s > 0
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

    // Pass 2: combine partial outputs & l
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
    const int max_splits_by_k = (top_k + 31) / 32; // >= 32 tokens per split
    int num_splits = 1;
    if (n_q < num_sms * 2 && max_splits_by_k > 1) {
        num_splits = (target_ctas + n_q - 1) / n_q;
        if (num_splits > max_splits_by_k) num_splits = max_splits_by_k;
        if (num_splits > 64) num_splits = 64;
    }

    // Persistent workspace for Split-KV (Graph-capture safe)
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
                if (alloc_floats < 4194304ULL) alloc_floats = 4194304ULL; // >= 16 MiB once
                float* new_ws = nullptr;
                if (cudaMalloc(&new_ws, alloc_floats * sizeof(float)) == cudaSuccess) {
                    if (d_ws) cudaFree(d_ws);
                    d_ws = new_ws;
                    ws_floats = alloc_floats;
                } else {
                    num_splits = 1;
                }
            } else {
                // Inside graph capture without sufficient preallocated buffer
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
