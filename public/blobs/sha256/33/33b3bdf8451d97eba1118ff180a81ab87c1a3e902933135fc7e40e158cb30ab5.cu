#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

struct block_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};

static __device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x == 0) ? 0x00400000u : ((uint32_t)x << 23);
    return __uint_as_float(bits) * 0.5f;
}

static __device__ __forceinline__ float mxfp4_nibble_to_f32(uint8_t nib) {
    uint32_t m = nib & 7u;
    uint32_t mag = (m < 4u) ? m : ((2u + (m & 1u)) << ((m >> 1) - 1u));
    float v = __uint2float_rn(mag);
    uint32_t bits = (mag == 0u) ? 0u : (__float_as_uint(v) ^ ((uint32_t)(nib & 8u) << 28));
    return __uint_as_float(bits);
}

// Zero-workspace fallback kernel (for tiny workspace_bytes or n_experts > 512)
static __global__ __launch_bounds__(256) void direct_mxfp4_fallback_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ expert_ids,
    float* __restrict__ dst_f32,
    int K, int N, int top_k, int n_in_ch, int n_experts
) {
    int s = blockIdx.y;
    int row_base = blockIdx.x * 8;
    int tid = threadIdx.x;
    int row_local = tid >> 5;
    int lane32 = tid & 31;
    int row_global = row_base + row_local;

    int32_t eid = expert_ids[s];
    if (eid < 0 || eid >= n_experts) {
        if (lane32 == 0 && row_global < N) {
            dst_f32[(size_t)s * N + row_global] = 0.0f;
        }
        return;
    }

    int tok = s / top_k;
    int slot = s - tok * top_k;
    int xrow = tok * n_in_ch + (slot % n_in_ch);
    int nb = K >> 5;
    size_t row_bytes = (size_t)nb * 17;
    const uint8_t* w_row = vx_bytes + ((size_t)eid * N + (row_global < N ? row_global : 0)) * row_bytes;
    const float* x_row = x_f32 + (size_t)xrow * K;

    float acc = 0.0f;
    if (row_global < N) {
        int q_idx = lane32 & 15;
        int is_hi = lane32 >> 4;
        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* blk = w_row + (size_t)ib * 17;
            float scale = e8m0_to_fp32_half(blk[0]);
            uint8_t q = blk[1 + q_idx];
            uint8_t nib = is_hi ? (q >> 4) : (q & 0x0fu);
            acc = fmaf(scale * mxfp4_nibble_to_f32(nib), x_row[ib * 32 + lane32], acc);
        }
    }
    acc += __shfl_xor_sync(0xffffffffffffffffULL, acc, 16);
    acc += __shfl_xor_sync(0xffffffffffffffffULL, acc, 8);
    acc += __shfl_xor_sync(0xffffffffffffffffULL, acc, 4);
    acc += __shfl_xor_sync(0xffffffffffffffffULL, acc, 2);
    acc += __shfl_xor_sync(0xffffffffffffffffULL, acc, 1);
    if (lane32 == 0 && row_global < N) {
        dst_f32[(size_t)s * N + row_global] = acc;
    }
}

// Single-CTA GPU counting sort & M-tile worklist builder using SMEM counts/offsets
static __global__ __launch_bounds__(256) void build_moe_worklist_kernel(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_start,
    int32_t* __restrict__ tile_m_count,
    int32_t* __restrict__ num_tiles_out,
    int S, int n_experts, int BM
) {
    __shared__ int32_t s_counts[514];
    __shared__ int32_t s_offsets[514];

    int tid = threadIdx.x;
    int n_buckets = n_experts + 1;

    for (int e = tid; e < n_buckets; e += blockDim.x) {
        s_counts[e] = 0;
    }
    __syncthreads();

    for (int s = tid; s < S; s += blockDim.x) {
        int32_t eid = expert_ids[s];
        int bucket = (eid >= 0 && eid < n_experts) ? eid : n_experts;
        atomicAdd(&s_counts[bucket], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int offset = 0;
        int n_tiles = 0;
        for (int e = 0; e < n_buckets; ++e) {
            int cnt = s_counts[e];
            s_offsets[e] = offset;
            int out_eid = (e < n_experts) ? e : -1;
            for (int m = 0; m < cnt; m += BM) {
                tile_expert[n_tiles] = out_eid;
                tile_m_start[n_tiles] = offset + m;
                tile_m_count[n_tiles] = (cnt - m < BM) ? (cnt - m) : BM;
                ++n_tiles;
            }
            offset += cnt;
            s_counts[e] = 0;
        }
        *num_tiles_out = n_tiles;
    }
    __syncthreads();

    for (int s = tid; s < S; s += blockDim.x) {
        int32_t eid = expert_ids[s];
        int bucket = (eid >= 0 && eid < n_experts) ? eid : n_experts;
        int pos = atomicAdd(&s_counts[bucket], 1);
        sorted_slots[s_offsets[bucket] + pos] = s;
    }
}

// Path A1: 2-row-per-halfwave Single-Shot 128-bit uint4 Coalesced Small-M (nb <= 32, e.g. K=768)
// BN = 16 rows/CTA (16 * 408 = 6528 B = 408 uint4s, 1.6 uint4s/thread, 1 barrier, 2x X reuse in regs!)
static __global__ __launch_bounds__(256) void grouped_mxfp4_u4_shot_2row_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ num_tiles_ptr,
    float* __restrict__ dst_f32,
    int K, int N, int top_k, int n_in_ch
) {
    int tile_id = blockIdx.y;
    if (tile_id >= *num_tiles_ptr) return;

    int eid = tile_expert[tile_id];
    int m_start = tile_m_start[tile_id];
    int m_count = tile_m_count[tile_id]; // 1..8
    int row_base = blockIdx.x * 16;
    int tid = threadIdx.x;
    int hw = tid >> 5;     // 0..7 (each half-wave handles row hw and hw + 8)
    int lane32 = tid & 31; // 0..31
    int rg0 = row_base + hw;
    int rg1 = row_base + hw + 8;

    if (eid < 0) {
        for (int idx = tid; idx < m_count * 16; idx += 256) {
            int m = idx >> 4;
            int r = idx & 15;
            if (row_base + r < N) {
                int s = sorted_slots[m_start + m];
                dst_f32[(size_t)s * N + row_base + r] = 0.0f;
            }
        }
        return;
    }

    __shared__ int32_t s_slots[8];
    __shared__ const float* s_xptr[8];
    __shared__ uint4 s_w_u4[544]; // up to 16 * 32 * 17 = 8704 B (6528 B for K=768)

    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        s_slots[tid] = s;
        int tok = s / top_k;
        int slot = s - tok * top_k;
        int xrow = tok * n_in_ch + (slot % n_in_ch);
        s_xptr[tid] = x_f32 + (size_t)xrow * K;
    }

    int nb = K >> 5;
    size_t row_bytes = (size_t)nb * 17;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * N * row_bytes;
    const uint8_t* base_ptr = w_expert + (size_t)row_base * row_bytes;
    bool aligned_all = (row_base + 16 <= N) &&
                       ((((uintptr_t)base_ptr) & 15u) == 0u) &&
                       (((16 * row_bytes) & 15u) == 0u);

    if (aligned_all) {
        int total_u4 = (int)((16 * row_bytes) >> 4);
        const uint4* src_all = reinterpret_cast<const uint4*>(base_ptr);
        for (int i = tid; i < total_u4; i += 256) s_w_u4[i] = src_all[i];
    } else {
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(s_w_u4);
        if (rg0 < N) {
            uint8_t* d0 = dst_base + (size_t)hw * row_bytes;
            const uint8_t* s0 = w_expert + (size_t)rg0 * row_bytes;
            for (int i = lane32; i < (int)row_bytes; i += 32) d0[i] = s0[i];
        }
        if (rg1 < N) {
            uint8_t* d1 = dst_base + (size_t)(hw + 8) * row_bytes;
            const uint8_t* s1 = w_expert + (size_t)rg1 * row_bytes;
            for (int i = lane32; i < (int)row_bytes; i += 32) d1[i] = s1[i];
        }
    }
    __syncthreads();

    int q_idx = lane32 & 15;
    int is_hi = lane32 >> 4;
    const uint8_t* rsmem0 = reinterpret_cast<const uint8_t*>(s_w_u4) + (size_t)hw * row_bytes;
    const uint8_t* rsmem1 = reinterpret_cast<const uint8_t*>(s_w_u4) + (size_t)(hw + 8) * row_bytes;

    if (m_count == 1) {
        const float* xp0 = s_xptr[0];
        float a0 = 0.0f, b0 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            float xv = xp0[b * 32 + lane32];
            if (rg0 < N) {
                const uint8_t* blk0 = rsmem0 + b * 17;
                float sc0 = e8m0_to_fp32_half(blk0[0]);
                uint8_t q0 = blk0[1 + q_idx];
                a0 = fmaf(sc0 * mxfp4_nibble_to_f32(is_hi ? (q0 >> 4) : (q0 & 0x0fu)), xv, a0);
            }
            if (rg1 < N) {
                const uint8_t* blk1 = rsmem1 + b * 17;
                float sc1 = e8m0_to_fp32_half(blk1[0]);
                uint8_t q1 = blk1[1 + q_idx];
                b0 = fmaf(sc1 * mxfp4_nibble_to_f32(is_hi ? (q1 >> 4) : (q1 & 0x0fu)), xv, b0);
            }
        }
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 16);
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 8);
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 4);
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 2);
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 1);
        b0 += __shfl_xor_sync(0xffffffffffffffffULL, b0, 16);
        b0 += __shfl_xor_sync(0xffffffffffffffffULL, b0, 8);
        b0 += __shfl_xor_sync(0xffffffffffffffffULL, b0, 4);
        b0 += __shfl_xor_sync(0xffffffffffffffffULL, b0, 2);
        b0 += __shfl_xor_sync(0xffffffffffffffffULL, b0, 1);
        if (lane32 == 0) {
            int s0 = s_slots[0];
            if (rg0 < N) dst_f32[(size_t)s0 * N + rg0] = a0;
            if (rg1 < N) dst_f32[(size_t)s0 * N + rg1] = b0;
        }
    } else if (m_count == 2) {
        const float* xp0 = s_xptr[0];
        const float* xp1 = s_xptr[1];
        float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            int k_idx = b * 32 + lane32;
            float x0 = xp0[k_idx];
            float x1 = xp1[k_idx];
            if (rg0 < N) {
                const uint8_t* blk0 = rsmem0 + b * 17;
                float w0 = e8m0_to_fp32_half(blk0[0]) * mxfp4_nibble_to_f32(is_hi ? (blk0[1 + q_idx] >> 4) : (blk0[1 + q_idx] & 0x0fu));
                a0 = fmaf(w0, x0, a0);
                a1 = fmaf(w0, x1, a1);
            }
            if (rg1 < N) {
                const uint8_t* blk1 = rsmem1 + b * 17;
                float w1 = e8m0_to_fp32_half(blk1[0]) * mxfp4_nibble_to_f32(is_hi ? (blk1[1 + q_idx] >> 4) : (blk1[1 + q_idx] & 0x0fu));
                b0 = fmaf(w1, x0, b0);
                b1 = fmaf(w1, x1, b1);
            }
        }
        float outa[2] = {a0, a1};
        float outb[2] = {b0, b1};
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            float va = outa[m], vb = outb[m];
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 16);
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 8);
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 4);
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 2);
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 1);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 16);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 8);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 4);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 2);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 1);
            if (lane32 == 0) {
                int sm = s_slots[m];
                if (rg0 < N) dst_f32[(size_t)sm * N + rg0] = va;
                if (rg1 < N) dst_f32[(size_t)sm * N + rg1] = vb;
            }
        }
    } else if (m_count <= 4) {
        const float* xp0 = s_xptr[0];
        const float* xp1 = s_xptr[1];
        const float* xp2 = s_xptr[2];
        const float* xp3 = (m_count == 4) ? s_xptr[3] : xp2;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            int k_idx = b * 32 + lane32;
            float x0 = xp0[k_idx], x1 = xp1[k_idx], x2 = xp2[k_idx];
            float x3 = (m_count == 4) ? xp3[k_idx] : 0.0f;
            if (rg0 < N) {
                const uint8_t* blk0 = rsmem0 + b * 17;
                float w0 = e8m0_to_fp32_half(blk0[0]) * mxfp4_nibble_to_f32(is_hi ? (blk0[1 + q_idx] >> 4) : (blk0[1 + q_idx] & 0x0fu));
                a0 = fmaf(w0, x0, a0);
                a1 = fmaf(w0, x1, a1);
                a2 = fmaf(w0, x2, a2);
                if (m_count == 4) a3 = fmaf(w0, x3, a3);
            }
            if (rg1 < N) {
                const uint8_t* blk1 = rsmem1 + b * 17;
                float w1 = e8m0_to_fp32_half(blk1[0]) * mxfp4_nibble_to_f32(is_hi ? (blk1[1 + q_idx] >> 4) : (blk1[1 + q_idx] & 0x0fu));
                b0 = fmaf(w1, x0, b0);
                b1 = fmaf(w1, x1, b1);
                b2 = fmaf(w1, x2, b2);
                if (m_count == 4) b3 = fmaf(w1, x3, b3);
            }
        }
        float outa[4] = {a0, a1, a2, a3};
        float outb[4] = {b0, b1, b2, b3};
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float va = outa[m], vb = outb[m];
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 16);
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 8);
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 4);
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 2);
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 1);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 16);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 8);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 4);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 2);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 1);
            if (m < m_count && lane32 == 0) {
                int sm = s_slots[m];
                if (rg0 < N) dst_f32[(size_t)sm * N + rg0] = va;
                if (rg1 < N) dst_f32[(size_t)sm * N + rg1] = vb;
            }
        }
    } else {
        float acc0[8], acc1[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
        for (int b = 0; b < nb; ++b) {
            int k_idx = b * 32 + lane32;
            float w0 = 0.0f, w1 = 0.0f;
            if (rg0 < N) {
                const uint8_t* blk0 = rsmem0 + b * 17;
                w0 = e8m0_to_fp32_half(blk0[0]) * mxfp4_nibble_to_f32(is_hi ? (blk0[1 + q_idx] >> 4) : (blk0[1 + q_idx] & 0x0fu));
            }
            if (rg1 < N) {
                const uint8_t* blk1 = rsmem1 + b * 17;
                w1 = e8m0_to_fp32_half(blk1[0]) * mxfp4_nibble_to_f32(is_hi ? (blk1[1 + q_idx] >> 4) : (blk1[1 + q_idx] & 0x0fu));
            }
            for (int m = 0; m < m_count; ++m) {
                float xm = s_xptr[m][k_idx];
                acc0[m] = fmaf(w0, xm, acc0[m]);
                acc1[m] = fmaf(w1, xm, acc1[m]);
            }
        }
        for (int m = 0; m < m_count; ++m) {
            float va = acc0[m], vb = acc1[m];
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 16);
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 8);
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 4);
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 2);
            va += __shfl_xor_sync(0xffffffffffffffffULL, va, 1);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 16);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 8);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 4);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 2);
            vb += __shfl_xor_sync(0xffffffffffffffffULL, vb, 1);
            if (lane32 == 0) {
                int sm = s_slots[m];
                if (rg0 < N) dst_f32[(size_t)sm * N + rg0] = va;
                if (rg1 < N) dst_f32[(size_t)sm * N + rg1] = vb;
            }
        }
    }
}

// Path A2: 128-bit uint4 Coalesced Deep-K Small-M (nb > 32, e.g. K=4096)
// BK_BLOCKS = 16 (272 B = 17 uint4s per row -> 2.2 KiB SMEM, 128-bit coalesced loads, 2x fewer barriers!)
static __global__ __launch_bounds__(256) void grouped_mxfp4_deepk_u4_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ num_tiles_ptr,
    float* __restrict__ dst_f32,
    int K, int N, int top_k, int n_in_ch
) {
    int tile_id = blockIdx.y;
    if (tile_id >= *num_tiles_ptr) return;

    int eid = tile_expert[tile_id];
    int m_start = tile_m_start[tile_id];
    int m_count = tile_m_count[tile_id]; // 1..8
    int row_base = blockIdx.x * 8;
    int tid = threadIdx.x;
    int row_local = tid >> 5;
    int lane32 = tid & 31;
    int row_global = row_base + row_local;

    if (eid < 0) {
        for (int idx = tid; idx < m_count * 8; idx += 256) {
            int m = idx >> 3;
            int r = idx & 7;
            if (row_base + r < N) {
                int s = sorted_slots[m_start + m];
                dst_f32[(size_t)s * N + row_base + r] = 0.0f;
            }
        }
        return;
    }

    __shared__ int32_t s_slots[8];
    __shared__ const float* s_xptr[8];
    __shared__ uint4 s_w_u4[8][17]; // 16 * 17 = 272 B = 17 uint4s per row (2176 B total!)

    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        s_slots[tid] = s;
        int tok = s / top_k;
        int slot = s - tok * top_k;
        int xrow = tok * n_in_ch + (slot % n_in_ch);
        s_xptr[tid] = x_f32 + (size_t)xrow * K;
    }
    __syncthreads();

    int nb = K >> 5;
    size_t row_bytes = (size_t)nb * 17;
    const uint8_t* w_row = vx_bytes + ((size_t)eid * N + (row_global < N ? row_global : 0)) * row_bytes;
    uint4* my_sw4 = s_w_u4[row_local];
    const uint8_t* my_sw8 = reinterpret_cast<const uint8_t*>(my_sw4);

    int q_idx = lane32 & 15;
    int is_hi = lane32 >> 4;

    if (m_count == 1) {
        const float* xp0 = s_xptr[0];
        float acc0 = 0.0f;
        for (int kb = 0; kb < nb; kb += 16) {
            int cur_blocks = (nb - kb < 16) ? (nb - kb) : 16;
            int slice_bytes = cur_blocks * 17;
            if (row_global < N) {
                const uint8_t* src = w_row + (size_t)kb * 17;
                if ((((uintptr_t)src) & 15u) == 0u && (slice_bytes & 15) == 0) {
                    int n_u4 = slice_bytes >> 4; // 17
                    if (lane32 < n_u4) my_sw4[lane32] = reinterpret_cast<const uint4*>(src)[lane32];
                } else {
                    uint8_t* dst_s = reinterpret_cast<uint8_t*>(my_sw4);
                    for (int i = lane32; i < slice_bytes; i += 32) dst_s[i] = src[i];
                }
            }
            __syncthreads();
            if (row_global < N) {
                for (int b = 0; b < cur_blocks; ++b) {
                    const uint8_t* blk = my_sw8 + b * 17;
                    float w = e8m0_to_fp32_half(blk[0]) * mxfp4_nibble_to_f32(is_hi ? (blk[1 + q_idx] >> 4) : (blk[1 + q_idx] & 0x0fu));
                    acc0 = fmaf(w, xp0[(kb + b) * 32 + lane32], acc0);
                }
            }
            __syncthreads();
        }
        acc0 += __shfl_xor_sync(0xffffffffffffffffULL, acc0, 16);
        acc0 += __shfl_xor_sync(0xffffffffffffffffULL, acc0, 8);
        acc0 += __shfl_xor_sync(0xffffffffffffffffULL, acc0, 4);
        acc0 += __shfl_xor_sync(0xffffffffffffffffULL, acc0, 2);
        acc0 += __shfl_xor_sync(0xffffffffffffffffULL, acc0, 1);
        if (lane32 == 0 && row_global < N) dst_f32[(size_t)s_slots[0] * N + row_global] = acc0;
    } else if (m_count == 2) {
        const float* xp0 = s_xptr[0];
        const float* xp1 = s_xptr[1];
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int kb = 0; kb < nb; kb += 16) {
            int cur_blocks = (nb - kb < 16) ? (nb - kb) : 16;
            int slice_bytes = cur_blocks * 17;
            if (row_global < N) {
                const uint8_t* src = w_row + (size_t)kb * 17;
                if ((((uintptr_t)src) & 15u) == 0u && (slice_bytes & 15) == 0) {
                    int n_u4 = slice_bytes >> 4;
                    if (lane32 < n_u4) my_sw4[lane32] = reinterpret_cast<const uint4*>(src)[lane32];
                } else {
                    uint8_t* dst_s = reinterpret_cast<uint8_t*>(my_sw4);
                    for (int i = lane32; i < slice_bytes; i += 32) dst_s[i] = src[i];
                }
            }
            __syncthreads();
            if (row_global < N) {
                for (int b = 0; b < cur_blocks; ++b) {
                    const uint8_t* blk = my_sw8 + b * 17;
                    float w = e8m0_to_fp32_half(blk[0]) * mxfp4_nibble_to_f32(is_hi ? (blk[1 + q_idx] >> 4) : (blk[1 + q_idx] & 0x0fu));
                    int k_idx = (kb + b) * 32 + lane32;
                    acc0 = fmaf(w, xp0[k_idx], acc0);
                    acc1 = fmaf(w, xp1[k_idx], acc1);
                }
            }
            __syncthreads();
        }
        acc0 += __shfl_xor_sync(0xffffffffffffffffULL, acc0, 16);
        acc0 += __shfl_xor_sync(0xffffffffffffffffULL, acc0, 8);
        acc0 += __shfl_xor_sync(0xffffffffffffffffULL, acc0, 4);
        acc0 += __shfl_xor_sync(0xffffffffffffffffULL, acc0, 2);
        acc0 += __shfl_xor_sync(0xffffffffffffffffULL, acc0, 1);
        acc1 += __shfl_xor_sync(0xffffffffffffffffULL, acc1, 16);
        acc1 += __shfl_xor_sync(0xffffffffffffffffULL, acc1, 8);
        acc1 += __shfl_xor_sync(0xffffffffffffffffULL, acc1, 4);
        acc1 += __shfl_xor_sync(0xffffffffffffffffULL, acc1, 2);
        acc1 += __shfl_xor_sync(0xffffffffffffffffULL, acc1, 1);
        if (lane32 == 0 && row_global < N) {
            dst_f32[(size_t)s_slots[0] * N + row_global] = acc0;
            dst_f32[(size_t)s_slots[1] * N + row_global] = acc1;
        }
    } else if (m_count <= 4) {
        const float* xp0 = s_xptr[0];
        const float* xp1 = s_xptr[1];
        const float* xp2 = s_xptr[2];
        const float* xp3 = (m_count == 4) ? s_xptr[3] : xp2;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int kb = 0; kb < nb; kb += 16) {
            int cur_blocks = (nb - kb < 16) ? (nb - kb) : 16;
            int slice_bytes = cur_blocks * 17;
            if (row_global < N) {
                const uint8_t* src = w_row + (size_t)kb * 17;
                if ((((uintptr_t)src) & 15u) == 0u && (slice_bytes & 15) == 0) {
                    int n_u4 = slice_bytes >> 4;
                    if (lane32 < n_u4) my_sw4[lane32] = reinterpret_cast<const uint4*>(src)[lane32];
                } else {
                    uint8_t* dst_s = reinterpret_cast<uint8_t*>(my_sw4);
                    for (int i = lane32; i < slice_bytes; i += 32) dst_s[i] = src[i];
                }
            }
            __syncthreads();
            if (row_global < N) {
                for (int b = 0; b < cur_blocks; ++b) {
                    const uint8_t* blk = my_sw8 + b * 17;
                    float w = e8m0_to_fp32_half(blk[0]) * mxfp4_nibble_to_f32(is_hi ? (blk[1 + q_idx] >> 4) : (blk[1 + q_idx] & 0x0fu));
                    int k_idx = (kb + b) * 32 + lane32;
                    acc0 = fmaf(w, xp0[k_idx], acc0);
                    acc1 = fmaf(w, xp1[k_idx], acc1);
                    acc2 = fmaf(w, xp2[k_idx], acc2);
                    if (m_count == 4) acc3 = fmaf(w, xp3[k_idx], acc3);
                }
            }
            __syncthreads();
        }
        float outv[4] = {acc0, acc1, acc2, acc3};
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float v = outv[m];
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 16);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
            if (m < m_count && lane32 == 0 && row_global < N) {
                dst_f32[(size_t)s_slots[m] * N + row_global] = v;
            }
        }
    } else {
        float acc[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
        for (int kb = 0; kb < nb; kb += 16) {
            int cur_blocks = (nb - kb < 16) ? (nb - kb) : 16;
            int slice_bytes = cur_blocks * 17;
            if (row_global < N) {
                const uint8_t* src = w_row + (size_t)kb * 17;
                if ((((uintptr_t)src) & 15u) == 0u && (slice_bytes & 15) == 0) {
                    int n_u4 = slice_bytes >> 4;
                    if (lane32 < n_u4) my_sw4[lane32] = reinterpret_cast<const uint4*>(src)[lane32];
                } else {
                    uint8_t* dst_s = reinterpret_cast<uint8_t*>(my_sw4);
                    for (int i = lane32; i < slice_bytes; i += 32) dst_s[i] = src[i];
                }
            }
            __syncthreads();
            if (row_global < N) {
                for (int b = 0; b < cur_blocks; ++b) {
                    const uint8_t* blk = my_sw8 + b * 17;
                    float w = e8m0_to_fp32_half(blk[0]) * mxfp4_nibble_to_f32(is_hi ? (blk[1 + q_idx] >> 4) : (blk[1 + q_idx] & 0x0fu));
                    int k_idx = (kb + b) * 32 + lane32;
                    for (int m = 0; m < m_count; ++m) acc[m] = fmaf(w, s_xptr[m][k_idx], acc[m]);
                }
            }
            __syncthreads();
        }
        for (int m = 0; m < m_count; ++m) {
            float v = acc[m];
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 16);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
            if (lane32 == 0 && row_global < N) dst_f32[(size_t)s_slots[m] * N + row_global] = v;
        }
    }
}

// Path B1: 128-bit float4 LDS Register-Tiled FP32 Grouped GEMM (BM=32, BN=128, BK=32) for Case 5
static __global__ __launch_bounds__(256) void grouped_mxfp4_fp32gemm_32x128_f4_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ num_tiles_ptr,
    float* __restrict__ dst_f32,
    int K, int N, int top_k, int n_in_ch
) {
    int tile_id = blockIdx.y;
    if (tile_id >= *num_tiles_ptr) return;

    int eid = tile_expert[tile_id];
    int m_start = tile_m_start[tile_id];
    int m_count = tile_m_count[tile_id]; // 1..32
    int row_base = blockIdx.x * 128;
    int tid = threadIdx.x;

    if (eid < 0) {
        for (int idx = tid; idx < m_count * 128; idx += 256) {
            int m = idx >> 7;
            int col = idx & 127;
            if (row_base + col < N) {
                int s = sorted_slots[m_start + m];
                dst_f32[(size_t)s * N + row_base + col] = 0.0f;
            }
        }
        return;
    }

    __shared__ int32_t s_slots[32];
    __shared__ int32_t s_xrow[32];
    __shared__ float s_A[32][32];
    __shared__ float s_B[32][128];

    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        s_slots[tid] = s;
        int tok = s / top_k;
        int slot = s - tok * top_k;
        s_xrow[tid] = tok * n_in_ch + (slot % n_in_ch);
    }
    __syncthreads();

    int tm = tid >> 5;
    int tn = tid & 31;

    float acc[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = 0.0f;
    }

    int nb = K >> 5;
    size_t row_bytes = (size_t)nb * 17;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * N * row_bytes;

    int a_m = tid >> 3;
    int a_k4 = (tid & 7) * 4;
    int b_r = tid >> 1;
    int b_half = tid & 1;
    int b_rg = row_base + b_r;
    int b_koff = b_half * 8;

    for (int ib = 0; ib < nb; ++ib) {
        if (a_m < m_count) {
            float4 xv = reinterpret_cast<const float4*>(x_f32 + (size_t)s_xrow[a_m] * K + ib * 32)[a_k4 >> 2];
            s_A[a_k4 + 0][a_m] = xv.x;
            s_A[a_k4 + 1][a_m] = xv.y;
            s_A[a_k4 + 2][a_m] = xv.z;
            s_A[a_k4 + 3][a_m] = xv.w;
        } else {
            s_A[a_k4 + 0][a_m] = 0.0f;
            s_A[a_k4 + 1][a_m] = 0.0f;
            s_A[a_k4 + 2][a_m] = 0.0f;
            s_A[a_k4 + 3][a_m] = 0.0f;
        }

        if (b_rg < N) {
            const uint8_t* bp = w_expert + (size_t)b_rg * row_bytes + (size_t)ib * 17;
            float scale = e8m0_to_fp32_half(bp[0]);
            const uint8_t* qs = bp + 1 + b_koff;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t q = qs[j];
                s_B[b_koff + j][b_r]      = scale * mxfp4_nibble_to_f32(q & 0x0fu);
                s_B[b_koff + j + 16][b_r] = scale * mxfp4_nibble_to_f32(q >> 4);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_B[b_koff + j][b_r]      = 0.0f;
                s_B[b_koff + j + 16][b_r] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll 4
        for (int k = 0; k < 32; ++k) {
            float4 a4 = reinterpret_cast<const float4*>(&s_A[k][tm * 4])[0];
            float4 b4 = reinterpret_cast<const float4*>(&s_B[k][tn * 4])[0];

            acc[0][0] = fmaf(a4.x, b4.x, acc[0][0]);
            acc[0][1] = fmaf(a4.x, b4.y, acc[0][1]);
            acc[0][2] = fmaf(a4.x, b4.z, acc[0][2]);
            acc[0][3] = fmaf(a4.x, b4.w, acc[0][3]);

            acc[1][0] = fmaf(a4.y, b4.x, acc[1][0]);
            acc[1][1] = fmaf(a4.y, b4.y, acc[1][1]);
            acc[1][2] = fmaf(a4.y, b4.z, acc[1][2]);
            acc[1][3] = fmaf(a4.y, b4.w, acc[1][3]);

            acc[2][0] = fmaf(a4.z, b4.x, acc[2][0]);
            acc[2][1] = fmaf(a4.z, b4.y, acc[2][1]);
            acc[2][2] = fmaf(a4.z, b4.z, acc[2][2]);
            acc[2][3] = fmaf(a4.z, b4.w, acc[2][3]);

            acc[3][0] = fmaf(a4.w, b4.x, acc[3][0]);
            acc[3][1] = fmaf(a4.w, b4.y, acc[3][1]);
            acc[3][2] = fmaf(a4.w, b4.z, acc[3][2]);
            acc[3][3] = fmaf(a4.w, b4.w, acc[3][3]);
        }
        __syncthreads();
    }

    int col_base = row_base + tn * 4;
    bool full_vec4 = (col_base + 4 <= N) && (((size_t)N & 3u) == 0u);
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int m = tm * 4 + mi;
        if (m < m_count) {
            float* dst_row = dst_f32 + (size_t)s_slots[m] * N + col_base;
            if (full_vec4) {
                reinterpret_cast<float4*>(dst_row)[0] = make_float4(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3]);
            } else {
                if (col_base + 0 < N) dst_row[0] = acc[mi][0];
                if (col_base + 1 < N) dst_row[1] = acc[mi][1];
                if (col_base + 2 < N) dst_row[2] = acc[mi][2];
                if (col_base + 3 < N) dst_row[3] = acc[mi][3];
            }
        }
    }
}

// Path B2: 128-bit float4 LDS 4x8 Register-Tiled FP32 Grouped GEMM (BM=64, BN=128, BK=32) for Case 6!
// CTA = 256 threads (16 M-threads x 16 N-threads), each thread computes 4x8 tile -> 32 FMAs per 3 float4 SMEM loads!
// SMEM = s_A[32][64] (8 KiB) + s_B[32][128] (16 KiB) = 24 KiB <= 32 KiB
static __global__ __launch_bounds__(256) void grouped_mxfp4_fp32gemm_64x128_f4_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ num_tiles_ptr,
    float* __restrict__ dst_f32,
    int K, int N, int top_k, int n_in_ch
) {
    int tile_id = blockIdx.y;
    if (tile_id >= *num_tiles_ptr) return;

    int eid = tile_expert[tile_id];
    int m_start = tile_m_start[tile_id];
    int m_count = tile_m_count[tile_id]; // 1..64
    int row_base = blockIdx.x * 128;
    int tid = threadIdx.x;

    if (eid < 0) {
        for (int idx = tid; idx < m_count * 128; idx += 256) {
            int m = idx >> 7;
            int col = idx & 127;
            if (row_base + col < N) {
                int s = sorted_slots[m_start + m];
                dst_f32[(size_t)s * N + row_base + col] = 0.0f;
            }
        }
        return;
    }

    __shared__ int32_t s_slots[64];
    __shared__ int32_t s_xrow[64];
    __shared__ float s_A[32][64];  // 8 KiB
    __shared__ float s_B[32][128]; // 16 KiB

    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        s_slots[tid] = s;
        int tok = s / top_k;
        int slot = s - tok * top_k;
        s_xrow[tid] = tok * n_in_ch + (slot % n_in_ch);
    }
    __syncthreads();

    int tm = tid >> 4; // 0..15 -> M rows tm*4 .. tm*4+3
    int tn = tid & 15; // 0..15 -> N cols tn*4..tn*4+3 and tn*4+64..tn*4+67

    float acc0[4][4];
    float acc1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc0[mi][ni] = 0.0f;
            acc1[mi][ni] = 0.0f;
        }
    }

    int nb = K >> 5;
    size_t row_bytes = (size_t)nb * 17;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * N * row_bytes;

    int b_r = tid >> 1;   // 0..127
    int b_half = tid & 1; // 0..1
    int b_rg = row_base + b_r;
    int b_koff = b_half * 8;

    for (int ib = 0; ib < nb; ++ib) {
        // 1. Load A[64][32] transposed into s_A[k][m]
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 256;
            int m = idx >> 3;
            int k4 = (idx & 7) * 4;
            if (m < m_count) {
                float4 xv = reinterpret_cast<const float4*>(x_f32 + (size_t)s_xrow[m] * K + ib * 32)[k4 >> 2];
                s_A[k4 + 0][m] = xv.x;
                s_A[k4 + 1][m] = xv.y;
                s_A[k4 + 2][m] = xv.z;
                s_A[k4 + 3][m] = xv.w;
            } else {
                s_A[k4 + 0][m] = 0.0f;
                s_A[k4 + 1][m] = 0.0f;
                s_A[k4 + 2][m] = 0.0f;
                s_A[k4 + 3][m] = 0.0f;
            }
        }

        // 2. Load & Dequant B[128][32] transposed into s_B[k][r]
        if (b_rg < N) {
            const uint8_t* bp = w_expert + (size_t)b_rg * row_bytes + (size_t)ib * 17;
            float scale = e8m0_to_fp32_half(bp[0]);
            const uint8_t* qs = bp + 1 + b_koff;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t q = qs[j];
                s_B[b_koff + j][b_r]      = scale * mxfp4_nibble_to_f32(q & 0x0fu);
                s_B[b_koff + j + 16][b_r] = scale * mxfp4_nibble_to_f32(q >> 4);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_B[b_koff + j][b_r]      = 0.0f;
                s_B[b_koff + j + 16][b_r] = 0.0f;
            }
        }
        __syncthreads();

        // 3. 32 FMAs per 3 float4 SMEM loads (unroll 2 to keep MTregs spill-free!)
        #pragma unroll 2
        for (int k = 0; k < 32; ++k) {
            float4 a4  = reinterpret_cast<const float4*>(&s_A[k][tm * 4])[0];
            float4 b40 = reinterpret_cast<const float4*>(&s_B[k][tn * 4])[0];
            float4 b41 = reinterpret_cast<const float4*>(&s_B[k][tn * 4 + 64])[0];

            acc0[0][0] = fmaf(a4.x, b40.x, acc0[0][0]);
            acc0[0][1] = fmaf(a4.x, b40.y, acc0[0][1]);
            acc0[0][2] = fmaf(a4.x, b40.z, acc0[0][2]);
            acc0[0][3] = fmaf(a4.x, b40.w, acc0[0][3]);

            acc0[1][0] = fmaf(a4.y, b40.x, acc0[1][0]);
            acc0[1][1] = fmaf(a4.y, b40.y, acc0[1][1]);
            acc0[1][2] = fmaf(a4.y, b40.z, acc0[1][2]);
            acc0[1][3] = fmaf(a4.y, b40.w, acc0[1][3]);

            acc0[2][0] = fmaf(a4.z, b40.x, acc0[2][0]);
            acc0[2][1] = fmaf(a4.z, b40.y, acc0[2][1]);
            acc0[2][2] = fmaf(a4.z, b40.z, acc0[2][2]);
            acc0[2][3] = fmaf(a4.z, b40.w, acc0[2][3]);

            acc0[3][0] = fmaf(a4.w, b40.x, acc0[3][0]);
            acc0[3][1] = fmaf(a4.w, b40.y, acc0[3][1]);
            acc0[3][2] = fmaf(a4.w, b40.z, acc0[3][2]);
            acc0[3][3] = fmaf(a4.w, b40.w, acc0[3][3]);

            acc1[0][0] = fmaf(a4.x, b41.x, acc1[0][0]);
            acc1[0][1] = fmaf(a4.x, b41.y, acc1[0][1]);
            acc1[0][2] = fmaf(a4.x, b41.z, acc1[0][2]);
            acc1[0][3] = fmaf(a4.x, b41.w, acc1[0][3]);

            acc1[1][0] = fmaf(a4.y, b41.x, acc1[1][0]);
            acc1[1][1] = fmaf(a4.y, b41.y, acc1[1][1]);
            acc1[1][2] = fmaf(a4.y, b41.z, acc1[1][2]);
            acc1[1][3] = fmaf(a4.y, b41.w, acc1[1][3]);

            acc1[2][0] = fmaf(a4.z, b41.x, acc1[2][0]);
            acc1[2][1] = fmaf(a4.z, b41.y, acc1[2][1]);
            acc1[2][2] = fmaf(a4.z, b41.z, acc1[2][2]);
            acc1[2][3] = fmaf(a4.z, b41.w, acc1[2][3]);

            acc1[3][0] = fmaf(a4.w, b41.x, acc1[3][0]);
            acc1[3][1] = fmaf(a4.w, b41.y, acc1[3][1]);
            acc1[3][2] = fmaf(a4.w, b41.z, acc1[3][2]);
            acc1[3][3] = fmaf(a4.w, b41.w, acc1[3][3]);
        }
        __syncthreads();
    }

    int col0 = row_base + tn * 4;
    int col1 = col0 + 64;
    bool vec4_0 = (col0 + 4 <= N) && (((size_t)N & 3u) == 0u);
    bool vec4_1 = (col1 + 4 <= N) && (((size_t)N & 3u) == 0u);
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int m = tm * 4 + mi;
        if (m < m_count) {
            float* dst_row = dst_f32 + (size_t)s_slots[m] * N;
            if (vec4_0) {
                reinterpret_cast<float4*>(dst_row + col0)[0] = make_float4(acc0[mi][0], acc0[mi][1], acc0[mi][2], acc0[mi][3]);
            } else {
                if (col0 + 0 < N) dst_row[col0 + 0] = acc0[mi][0];
                if (col0 + 1 < N) dst_row[col0 + 1] = acc0[mi][1];
                if (col0 + 2 < N) dst_row[col0 + 2] = acc0[mi][2];
                if (col0 + 3 < N) dst_row[col0 + 3] = acc0[mi][3];
            }
            if (vec4_1) {
                reinterpret_cast<float4*>(dst_row + col1)[0] = make_float4(acc1[mi][0], acc1[mi][1], acc1[mi][2], acc1[mi][3]);
            } else {
                if (col1 + 0 < N) dst_row[col1 + 0] = acc1[mi][0];
                if (col1 + 1 < N) dst_row[col1 + 1] = acc1[mi][1];
                if (col1 + 2 < N) dst_row[col1 + 2] = acc1[mi][2];
                if (col1 + 3 < N) dst_row[col1 + 3] = acc1[mi][3];
            }
        }
    }
}

void launch_mxfp4_moe_xcore(
    const void* vx_mxfp4,
    const float* x_f32,
    const int32_t* expert_ids,
    float* dst_f32,
    void* workspace,
    size_t workspace_bytes,
    int K, int N, int n_tokens, int top_k, int n_in_ch, int n_experts,
    cudaStream_t stream
) {
    int S = n_tokens * top_k;
    if (S <= 0 || N <= 0 || K <= 0) return;

    const uint8_t* vx_bytes = reinterpret_cast<const uint8_t*>(vx_mxfp4);
    int mode = (n_tokens <= 8) ? 0 : ((n_tokens <= 128) ? 1 : 2);
    int BM = (mode == 0) ? 8 : ((mode == 1) ? 32 : 64);
    int max_tiles = (S / BM) + n_experts + 2;
    if (max_tiles > S) max_tiles = S;
    if (max_tiles < 1) max_tiles = 1;

    size_t need_ws_bytes = ((size_t)S + 3 * (size_t)max_tiles + 4) * sizeof(int32_t);
    if (workspace == nullptr || workspace_bytes < need_ws_bytes || n_experts > 512) {
        dim3 grid((N + 7) / 8, S);
        direct_mxfp4_fallback_kernel<<<grid, 256, 0, stream>>>(
            vx_bytes, x_f32, expert_ids, dst_f32, K, N, top_k, n_in_ch, n_experts
        );
        return;
    }

    int32_t* ws = reinterpret_cast<int32_t*>(workspace);
    int32_t* sorted_slots  = ws;
    int32_t* tile_expert   = sorted_slots + S;
    int32_t* tile_m_start  = tile_expert + max_tiles;
    int32_t* tile_m_count  = tile_m_start + max_tiles;
    int32_t* num_tiles_ptr = tile_m_count + max_tiles;

    build_moe_worklist_kernel<<<1, 256, 0, stream>>>(
        expert_ids, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
        S, n_experts, BM
    );

    if (mode == 0) {
        if ((K >> 5) <= 32) {
            dim3 grid((N + 15) / 16, max_tiles);
            grouped_mxfp4_u4_shot_2row_kernel<<<grid, 256, 0, stream>>>(
                vx_bytes, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
                dst_f32, K, N, top_k, n_in_ch
            );
        } else {
            dim3 grid((N + 7) / 8, max_tiles);
            grouped_mxfp4_deepk_u4_kernel<<<grid, 256, 0, stream>>>(
                vx_bytes, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
                dst_f32, K, N, top_k, n_in_ch
            );
        }
    } else if (mode == 1) {
        dim3 grid((N + 127) / 128, max_tiles);
        grouped_mxfp4_fp32gemm_32x128_f4_kernel<<<grid, 256, 0, stream>>>(
            vx_bytes, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, top_k, n_in_ch
        );
    } else {
        dim3 grid((N + 127) / 128, max_tiles);
        grouped_mxfp4_fp32gemm_64x128_f4_kernel<<<grid, 256, 0, stream>>>(
            vx_bytes, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, top_k, n_in_ch
        );
    }
}
