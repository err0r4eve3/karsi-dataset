#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

using namespace nvcuda;

static constexpr int D_HEAD = 256;
static constexpr int N_HEADS = 16;
static constexpr int Q_STRIDE = 264;   // 256 + 8 half padding (16-byte aligned, bank-conflict free)
static constexpr int KV_STRIDE = 264;  // 256 + 8 half padding

static __device__ __forceinline__ float reduce_max_16(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

static __device__ __forceinline__ float reduce_sum_16(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float reduce_max_4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

static __device__ __forceinline__ float reduce_sum_4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// ============================================================================
// Mode A: Single-Query M=16 WMMA Split-KV Kernel (for Sparse Decode & Small n_q)
// CTA = 256 threads (4 Wave64s), SMEM <= 31 KiB (2 CTAs/AP residency)
// ============================================================================
static __global__ __launch_bounds__(256) void dsa_mqa256_splitkv_wmma_kernel(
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

    const int tid = threadIdx.x;      // 0..255
    const int wid = tid >> 6;         // 0..3 (Wave64 id)
    const int row = tid >> 4;         // 0..15 (head id for softmax & O_reg)
    const int col = tid & 15;         // 0..15 (col id for softmax & O_reg)

    __shared__ half smem_Q[16][Q_STRIDE];      // 8,448 B
    __shared__ half smem_KV[32][KV_STRIDE];    // 16,896 B
    __shared__ float smem_scratch[4][16][16];  // 4,096 B
    __shared__ half smem_P[16][32];            // 1,024 B
    __shared__ int32_t smem_idx[32];           // 128 B
    __shared__ int smem_tile_has_valid;        // 4 B

    // 1. Load Q[qi, 0..15, 0..255] -> smem_Q as FP16
    // 256 threads, each loads 16 floats (4 float4s) = 16*256 total
    {
        const float4* q4_ptr = reinterpret_cast<const float4*>(q_f32 + (size_t)qi * 16 * D_HEAD);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx4 = tid + i * 256; // 0..1023
            int h = idx4 >> 6;        // 0..15
            int d4 = idx4 & 63;       // 0..63
            float4 qv = q4_ptr[idx4];
            half2 h0 = __floats2half2_rn(qv.x, qv.y);
            half2 h1 = __floats2half2_rn(qv.z, qv.w);
            half2* dst_h2 = reinterpret_cast<half2*>(&smem_Q[h][d4 * 4]);
            dst_h2[0] = h0;
            dst_h2[1] = h1;
        }
    }

    const int total_steps = is_sparse ? top_k : (qi + 1 < n_kv ? qi + 1 : n_kv);
    const int steps_per_split = (total_steps + num_splits - 1) / num_splits;
    // Align split boundaries to 32 when possible for clean tiles
    const int s_start = split_id * steps_per_split;
    const int s_end = (s_start + steps_per_split < total_steps) ? (s_start + steps_per_split) : total_steps;

    float o_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_reg[i] = 0.0f;
    float m_val = -INFINITY;
    float l_val = 0.0f;

    __syncthreads();

    for (int s_base = s_start; s_base < s_end; s_base += 32) {
        // Load 32 indices into smem_idx
        if (tid < 32) {
            int s = s_base + tid;
            int kv_i = -1;
            if (s < s_end) {
                kv_i = is_sparse ? topk_idx[(size_t)qi * top_k + s] : s;
                if (kv_i < 0 || kv_i >= n_kv) kv_i = -1;
            }
            smem_idx[tid] = kv_i;
        }
        if (tid == 0) smem_tile_has_valid = 0;
        __syncthreads();

        // Check if any valid key in this 32-tile
        if (tid < 32 && smem_idx[tid] >= 0) {
            smem_tile_has_valid = 1;
        }
        __syncthreads();
        if (!smem_tile_has_valid) {
            __syncthreads();
            continue;
        }

        // Load K_tile [32][256] using uint4 (128-bit coalesced, 32 threads per row, 8 rows/iter)
        {
            const int r_in_group = tid >> 5;  // 0..7
            const int c_u4 = tid & 31;        // 0..31 (each uint4 = 8 halfs -> 32*8 = 256)
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int r = g * 8 + r_in_group;
                int kv_i = smem_idx[r];
                uint4 kv4 = make_uint4(0, 0, 0, 0);
                if (kv_i >= 0) {
                    kv4 = reinterpret_cast<const uint4*>(k_f16 + (size_t)kv_i * D_HEAD)[c_u4];
                }
                reinterpret_cast<uint4*>(&smem_KV[r][0])[c_u4] = kv4;
            }
        }
        __syncthreads();

        // Compute S = Q @ K^T: 16x256 @ 256x32 -> 16x32
        // Wave 0: N-tile 0, K=0..127;   Wave 1: N-tile 0, K=128..255
        // Wave 2: N-tile 1, K=0..127;   Wave 3: N-tile 1, K=128..255
        {
            const int n_tile = wid >> 1;          // 0 or 1
            const int k_start = (wid & 1) * 128;  // 0 or 128
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
            wmma::fill_fragment(s_frag, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> k_frag;

            #pragma unroll
            for (int k = 0; k < 128; k += 16) {
                wmma::load_matrix_sync(q_frag, &smem_Q[0][k_start + k], Q_STRIDE);
                wmma::load_matrix_sync(k_frag, &smem_KV[n_tile * 16][k_start + k], KV_STRIDE);
                wmma::mma_sync(s_frag, q_frag, k_frag, s_frag);
            }
            wmma::store_matrix_sync(&smem_scratch[wid][0][0], s_frag, 16, wmma::mem_row_major);
        }
        __syncthreads();

        // Softmax on 16x32: thread (row, col) handles columns col and col+16
        bool v0 = (smem_idx[col] >= 0);
        bool v1 = (smem_idx[col + 16] >= 0);
        float s0 = v0 ? ((smem_scratch[0][row][col] + smem_scratch[1][row][col]) * scale) : -INFINITY;
        float s1 = v1 ? ((smem_scratch[2][row][col] + smem_scratch[3][row][col]) * scale) : -INFINITY;

        float tile_max = reduce_max_16(fmaxf(s0, s1));
        float m_new = fmaxf(m_val, tile_max);
        float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
        float p0 = v0 ? expf(s0 - m_new) : 0.0f;
        float p1 = v1 ? expf(s1 - m_new) : 0.0f;
        float tile_l = reduce_sum_16(p0 + p1);
        l_val = l_val * alpha + tile_l;
        m_val = m_new;

        smem_P[row][col] = __float2half_rn(p0);
        smem_P[row][col + 16] = __float2half_rn(p1);

        // Rescale o_reg by alpha
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_reg[i] *= alpha;
        }

        // Load V_tile [32][256] into smem_KV
        {
            const int r_in_group = tid >> 5;
            const int c_u4 = tid & 31;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int r = g * 8 + r_in_group;
                int kv_i = smem_idx[r];
                uint4 vv4 = make_uint4(0, 0, 0, 0);
                if (kv_i >= 0) {
                    vv4 = reinterpret_cast<const uint4*>(v_f16 + (size_t)kv_i * D_HEAD)[c_u4];
                }
                reinterpret_cast<uint4*>(&smem_KV[r][0])[c_u4] = vv4;
            }
        }
        __syncthreads();

        // Compute O += P @ V: 16x32 @ 32x256 -> 16x256 in 4 passes of 4 tiles (64 dims/pass)
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> p_frag0, p_frag1;
        wmma::load_matrix_sync(p_frag0, &smem_P[0][0], 32);
        wmma::load_matrix_sync(p_frag1, &smem_P[0][16], 32);

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int d_col = (pass * 4 + wid) * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_frag;
            wmma::fill_fragment(pv_frag, 0.0f);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v_frag0, v_frag1;
            wmma::load_matrix_sync(v_frag0, &smem_KV[0][d_col], KV_STRIDE);
            wmma::mma_sync(pv_frag, p_frag0, v_frag0, pv_frag);
            wmma::load_matrix_sync(v_frag1, &smem_KV[16][d_col], KV_STRIDE);
            wmma::mma_sync(pv_frag, p_frag1, v_frag1, pv_frag);

            wmma::store_matrix_sync(&smem_scratch[wid][0][0], pv_frag, 16, wmma::mem_row_major);
            __syncthreads();

            o_reg[pass * 4 + 0] += smem_scratch[0][row][col];
            o_reg[pass * 4 + 1] += smem_scratch[1][row][col];
            o_reg[pass * 4 + 2] += smem_scratch[2][row][col];
            o_reg[pass * 4 + 3] += smem_scratch[3][row][col];
            __syncthreads();
        }
    }

    // Store output
    if (num_splits == 1) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float* out_row = dst_f32 + ((size_t)qi * 16 + row) * D_HEAD;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_row[i * 16 + col] = o_reg[i] * inv_l;
        }
    } else {
        size_t base_ml = ((size_t)qi * num_splits + split_id) * 16 + row;
        if (col == 0) {
            part_m[base_ml] = m_val;
            part_l[base_ml] = l_val;
        }
        if (l_val > 0.0f) {
            float* out_row = part_o + base_ml * D_HEAD;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                out_row[i * 16 + col] = o_reg[i];
            }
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
    const int h = blockIdx.x;    // 0..15
    const int qi = blockIdx.y;   // 0..n_q-1
    const int lane = threadIdx.x; // 0..63 (4 floats per lane)
    if (qi >= n_q) return;

    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        size_t idx = ((size_t)qi * num_splits + s) * 16 + h;
        float pl = part_l[idx];
        if (pl > 0.0f) {
            m_max = fmaxf(m_max, part_m[idx]);
        }
    }

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float total_l = 0.0f;

    if (m_max > -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            size_t idx = ((size_t)qi * num_splits + s) * 16 + h;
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
    reinterpret_cast<float4*>(dst_f32 + ((size_t)qi * 16 + h) * D_HEAD)[lane] = res;
}

// ============================================================================
// Mode B: Multi-Query Causal Prefill WMMA Kernel (BR = 4 queries = 64 rows/CTA)
// CTA = 256 threads (4 Wave64s), each Wave64 owns 1 query token (16 heads)
// SMEM = 57.5 KiB <= 64 KiB, 64x KV HBM reuse!
// ============================================================================
static __global__ __launch_bounds__(256) void dsa_mqa256_prefill_causal_wmma_kernel(
    const float* __restrict__ q_f32, // [n_q, 16, 256]
    const half* __restrict__ k_f16,  // [n_kv, 256]
    const half* __restrict__ v_f16,  // [n_kv, 256]
    float* __restrict__ dst_f32,     // [n_q, 16, 256]
    int n_q, int n_kv, float scale
) {
    const int q_base = blockIdx.x * 4;
    const int tid = threadIdx.x;    // 0..255
    const int wid = tid >> 6;       // 0..3 (which query token in this CTA)
    const int lane = tid & 63;      // 0..63 within Wave64
    const int row = lane >> 2;      // 0..15 (head id within this wave)
    const int col4 = lane & 3;      // 0..3 (4 lanes per head row)

    const int qi = q_base + wid;
    const bool q_valid = (qi < n_q);

    __shared__ half smem_Q[4][16][Q_STRIDE];    // 33,792 B
    __shared__ half smem_KV[32][KV_STRIDE];     // 16,896 B
    __shared__ float smem_S[4][16][32];         // 8,192 B (also used for PV staging)
    __shared__ half smem_P[4][16][32];          // 4,096 B
    // Total SMEM = 62,976 B <= 65,536 B (64 KiB)

    // 1. Load Q for up to 4 query tokens into smem_Q[0..3]
    for (int w = 0; w < 4; ++w) {
        int q_idx = q_base + w;
        if (q_idx < n_q) {
            const float4* q4_ptr = reinterpret_cast<const float4*>(q_f32 + (size_t)q_idx * 16 * D_HEAD);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int idx4 = tid + i * 256; // 0..1023
                int h = idx4 >> 6;
                int d4 = idx4 & 63;
                float4 qv = q4_ptr[idx4];
                half2* dst_h2 = reinterpret_cast<half2*>(&smem_Q[w][h][d4 * 4]);
                dst_h2[0] = __floats2half2_rn(qv.x, qv.y);
                dst_h2[1] = __floats2half2_rn(qv.z, qv.w);
            }
        }
    }

    // Each lane in Wave64 owns 64 floats of O for its head `row`:
    // specifically, for each of 16 output tiles (d_tile = 0..15), 4 columns: col4*4 + 0..3
    float o_reg[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) o_reg[i] = 0.0f;
    float m_val = -INFINITY;
    float l_val = 0.0f;

    __syncthreads();

    // Max valid kv_pos for this CTA (causal upper bound)
    int q_max = q_base + 3;
    if (q_max >= n_q) q_max = n_q - 1;
    int kv_limit = (q_max + 1 < n_kv) ? (q_max + 1) : n_kv;

    for (int kv_base = 0; kv_base < kv_limit; kv_base += 32) {
        // Cooperatively load K_tile [32][256]
        {
            const int r_in_group = tid >> 5;  // 0..7
            const int c_u4 = tid & 31;        // 0..31
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int r = g * 8 + r_in_group;
                int kv_i = kv_base + r;
                uint4 kv4 = make_uint4(0, 0, 0, 0);
                if (kv_i < n_kv) {
                    kv4 = reinterpret_cast<const uint4*>(k_f16 + (size_t)kv_i * D_HEAD)[c_u4];
                }
                reinterpret_cast<uint4*>(&smem_KV[r][0])[c_u4] = kv4;
            }
        }
        __syncthreads();

        // Each Wave64 computes S_w = Q[qi] @ K_tile^T (16x32)
        if (q_valid && kv_base <= qi) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag0, s_frag1;
            wmma::fill_fragment(s_frag0, 0.0f);
            wmma::fill_fragment(s_frag1, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> k_frag0, k_frag1;

            #pragma unroll
            for (int k = 0; k < D_HEAD; k += 16) {
                wmma::load_matrix_sync(q_frag, &smem_Q[wid][0][k], Q_STRIDE);
                wmma::load_matrix_sync(k_frag0, &smem_KV[0][k], KV_STRIDE);
                wmma::mma_sync(s_frag0, q_frag, k_frag0, s_frag0);
                wmma::load_matrix_sync(k_frag1, &smem_KV[16][k], KV_STRIDE);
                wmma::mma_sync(s_frag1, q_frag, k_frag1, s_frag1);
            }
            wmma::store_matrix_sync(&smem_S[wid][0][0], s_frag0, 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&smem_S[wid][0][16], s_frag1, 32, wmma::mem_row_major);
        }
        __syncthreads();

        // Softmax within each Wave64 (4 lanes per head row, 8 cols per lane)
        if (q_valid && kv_base <= qi) {
            float sv[8];
            bool vv[8];
            float local_max = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = col4 * 8 + j;
                int kv_i = kv_base + c;
                bool valid = (kv_i < n_kv) && (kv_i <= qi);
                vv[j] = valid;
                float val = valid ? (smem_S[wid][row][c] * scale) : -INFINITY;
                sv[j] = val;
                local_max = fmaxf(local_max, val);
            }
            float tile_max = reduce_max_4(local_max);
            float m_new = fmaxf(m_val, tile_max);
            float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            float local_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float p = vv[j] ? expf(sv[j] - m_new) : 0.0f;
                local_sum += p;
                smem_P[wid][row][col4 * 8 + j] = __float2half_rn(p);
            }
            float tile_l = reduce_sum_4(local_sum);
            l_val = l_val * alpha + tile_l;
            m_val = m_new;

            #pragma unroll
            for (int i = 0; i < 64; ++i) {
                o_reg[i] *= alpha;
            }
        }
        __syncthreads();

        // Cooperatively load V_tile [32][256] into smem_KV
        {
            const int r_in_group = tid >> 5;
            const int c_u4 = tid & 31;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int r = g * 8 + r_in_group;
                int kv_i = kv_base + r;
                uint4 vv4 = make_uint4(0, 0, 0, 0);
                if (kv_i < n_kv) {
                    vv4 = reinterpret_cast<const uint4*>(v_f16 + (size_t)kv_i * D_HEAD)[c_u4];
                }
                reinterpret_cast<uint4*>(&smem_KV[r][0])[c_u4] = vv4;
            }
        }
        __syncthreads();

        // Each Wave64 computes O += P_w @ V_tile (16x32 @ 32x256 -> 16x256)
        // 8 pairs of 16x16 tiles staged through smem_S[wid][16][32]
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> p_frag0, p_frag1;
        if (q_valid && kv_base <= qi) {
            wmma::load_matrix_sync(p_frag0, &smem_P[wid][0][0], 32);
            wmma::load_matrix_sync(p_frag1, &smem_P[wid][0][16], 32);
        }

        #pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            if (q_valid && kv_base <= qi) {
                int d0 = (pair * 2) * 16;
                int d1 = d0 + 16;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv0, pv1;
                wmma::fill_fragment(pv0, 0.0f);
                wmma::fill_fragment(pv1, 0.0f);
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v0, v1;

                wmma::load_matrix_sync(v0, &smem_KV[0][d0], KV_STRIDE);
                wmma::mma_sync(pv0, p_frag0, v0, pv0);
                wmma::load_matrix_sync(v1, &smem_KV[16][d0], KV_STRIDE);
                wmma::mma_sync(pv0, p_frag1, v1, pv0);

                wmma::load_matrix_sync(v0, &smem_KV[0][d1], KV_STRIDE);
                wmma::mma_sync(pv1, p_frag0, v0, pv1);
                wmma::load_matrix_sync(v1, &smem_KV[16][d1], KV_STRIDE);
                wmma::mma_sync(pv1, p_frag1, v1, pv1);

                wmma::store_matrix_sync(&smem_S[wid][0][0], pv0, 32, wmma::mem_row_major);
                wmma::store_matrix_sync(&smem_S[wid][0][16], pv1, 32, wmma::mem_row_major);
            }
            __syncthreads();

            if (q_valid && kv_base <= qi) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o_reg[pair * 8 + j] += smem_S[wid][row][col4 * 8 + j];
                }
            }
            __syncthreads();
        }
    }

    // Store normalized O to dst_f32
    if (q_valid) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float* out_row = dst_f32 + ((size_t)qi * 16 + row) * D_HEAD;
        #pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            int base_d = pair * 32 + col4 * 8;
            float4 v0 = make_float4(
                o_reg[pair * 8 + 0] * inv_l,
                o_reg[pair * 8 + 1] * inv_l,
                o_reg[pair * 8 + 2] * inv_l,
                o_reg[pair * 8 + 3] * inv_l
            );
            float4 v1 = make_float4(
                o_reg[pair * 8 + 4] * inv_l,
                o_reg[pair * 8 + 5] * inv_l,
                o_reg[pair * 8 + 6] * inv_l,
                o_reg[pair * 8 + 7] * inv_l
            );
            reinterpret_cast<float4*>(out_row + base_d)[0] = v0;
            reinterpret_cast<float4*>(out_row + base_d)[1] = v1;
        }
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
        int num_blocks = (n_q + 3) / 4;
        dsa_mqa256_prefill_causal_wmma_kernel<<<num_blocks, 256, 0, stream>>>(
            q_f32, k_f16, v_f16, dst_f32, n_q, n_kv, scale
        );
        return;
    }

    // Mode A: Split-KV WMMA
    int total_steps = is_sparse ? top_k : n_kv;
    int num_splits = 1;
    if (workspace != nullptr && total_steps >= 64) {
        int target_ctas = 64;
        int desired = (target_ctas + n_q - 1) / n_q;
        int max_by_steps = total_steps / 32;
        if (desired > max_by_steps) desired = max_by_steps;
        if (desired > 64) desired = 64;
        if (desired < 1) desired = 1;

        // Check workspace capacity:
        // part_o: n_q * S * 16 * 256 * 4 B
        // part_m: n_q * S * 16 * 4 B
        // part_l: n_q * S * 16 * 4 B
        size_t bytes_per_split = (size_t)n_q * 16 * (D_HEAD + 2) * sizeof(float);
        while (desired > 1 && (size_t)desired * bytes_per_split > workspace_bytes) {
            desired >>= 1;
        }
        num_splits = desired;
    }

    float* part_o = nullptr;
    float* part_m = nullptr;
    float* part_l = nullptr;
    if (num_splits > 1) {
        size_t n_ml = (size_t)n_q * num_splits * 16;
        part_o = reinterpret_cast<float*>(workspace);
        part_m = part_o + n_ml * D_HEAD;
        part_l = part_m + n_ml;
    }

    dsa_mqa256_splitkv_wmma_kernel<<<dim3(num_splits, n_q), 256, 0, stream>>>(
        q_f32, k_f16, v_f16, topk_idx, dst_f32, part_o, part_m, part_l,
        n_q, n_kv, top_k, is_sparse, scale, num_splits
    );

    if (num_splits > 1) {
        dsa_mqa256_combine_kernel<<<dim3(16, n_q), 64, 0, stream>>>(
            part_o, part_m, part_l, dst_f32, n_q, num_splits
        );
    }
}
