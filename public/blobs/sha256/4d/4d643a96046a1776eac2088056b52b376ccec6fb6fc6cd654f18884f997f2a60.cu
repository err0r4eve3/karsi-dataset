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

// Path A1: Single-shot 128-bit uint4 Coalesced Small-M for nb <= 32 (K=768 -> 204 uint4s, 1 barrier!)
static __global__ __launch_bounds__(256) void grouped_mxfp4_u4_shot_kernel(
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
    int row_local = tid >> 5;   // 0..7
    int lane32 = tid & 31;      // 0..31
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
    __shared__ uint4 s_w_u4[272]; // up to 8 * 32 * 17 = 4352 B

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
    bool aligned_all = (row_base + 8 <= N) &&
                       ((((uintptr_t)base_ptr) & 15u) == 0u) &&
                       (((8 * row_bytes) & 15u) == 0u);

    if (aligned_all) {
        int total_u4 = (int)((8 * row_bytes) >> 4);
        const uint4* src_all = reinterpret_cast<const uint4*>(base_ptr);
        if (tid < total_u4) s_w_u4[tid] = src_all[tid];
        if (tid + 256 < total_u4) s_w_u4[tid + 256] = src_all[tid + 256];
    } else if (row_global < N) {
        uint8_t* dst_r = reinterpret_cast<uint8_t*>(s_w_u4) + (size_t)row_local * row_bytes;
        const uint8_t* src_r = w_expert + (size_t)row_global * row_bytes;
        for (int i = lane32; i < (int)row_bytes; i += 32) dst_r[i] = src_r[i];
    }
    __syncthreads();

    int q_idx = lane32 & 15;
    int is_hi = lane32 >> 4;
    const uint8_t* row_smem = reinterpret_cast<const uint8_t*>(s_w_u4) + (size_t)row_local * row_bytes;

    if (m_count == 1) {
        const float* xp0 = s_xptr[0];
        float a0 = 0.0f;
        if (row_global < N) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row_smem + b * 17;
                float scale = e8m0_to_fp32_half(blk[0]);
                uint8_t q = blk[1 + q_idx];
                float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
                a0 = fmaf(w, xp0[b * 32 + lane32], a0);
            }
        }
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 16);
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 8);
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 4);
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 2);
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 1);
        if (lane32 == 0 && row_global < N) dst_f32[(size_t)s_slots[0] * N + row_global] = a0;
    } else if (m_count == 2) {
        const float* xp0 = s_xptr[0];
        const float* xp1 = s_xptr[1];
        float a0 = 0.0f, a1 = 0.0f;
        if (row_global < N) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row_smem + b * 17;
                float scale = e8m0_to_fp32_half(blk[0]);
                uint8_t q = blk[1 + q_idx];
                float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
                int k_idx = b * 32 + lane32;
                a0 = fmaf(w, xp0[k_idx], a0);
                a1 = fmaf(w, xp1[k_idx], a1);
            }
        }
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 16);
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 8);
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 4);
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 2);
        a0 += __shfl_xor_sync(0xffffffffffffffffULL, a0, 1);
        a1 += __shfl_xor_sync(0xffffffffffffffffULL, a1, 16);
        a1 += __shfl_xor_sync(0xffffffffffffffffULL, a1, 8);
        a1 += __shfl_xor_sync(0xffffffffffffffffULL, a1, 4);
        a1 += __shfl_xor_sync(0xffffffffffffffffULL, a1, 2);
        a1 += __shfl_xor_sync(0xffffffffffffffffULL, a1, 1);
        if (lane32 == 0 && row_global < N) {
            dst_f32[(size_t)s_slots[0] * N + row_global] = a0;
            dst_f32[(size_t)s_slots[1] * N + row_global] = a1;
        }
    } else if (m_count <= 4) {
        const float* xp0 = s_xptr[0];
        const float* xp1 = s_xptr[1];
        const float* xp2 = s_xptr[2];
        const float* xp3 = (m_count == 4) ? s_xptr[3] : xp2;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (row_global < N) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row_smem + b * 17;
                float scale = e8m0_to_fp32_half(blk[0]);
                uint8_t q = blk[1 + q_idx];
                float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
                int k_idx = b * 32 + lane32;
                a0 = fmaf(w, xp0[k_idx], a0);
                a1 = fmaf(w, xp1[k_idx], a1);
                a2 = fmaf(w, xp2[k_idx], a2);
                if (m_count == 4) a3 = fmaf(w, xp3[k_idx], a3);
            }
        }
        float outv[4] = {a0, a1, a2, a3};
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
        if (row_global < N) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row_smem + b * 17;
                float scale = e8m0_to_fp32_half(blk[0]);
                uint8_t q = blk[1 + q_idx];
                float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
                int k_idx = b * 32 + lane32;
                for (int m = 0; m < m_count; ++m) acc[m] = fmaf(w, s_xptr[m][k_idx], acc[m]);
            }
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

// Path A2: Low-SMEM (1.2 KiB) 32-lane-per-row Grouped MXFP4 GEMV for deep K (nb > 32, e.g. K=4096)
static __global__ __launch_bounds__(256) void grouped_mxfp4_32lane_deepk_kernel(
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
    __shared__ uint32_t s_w_u32[8][36];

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
    uint32_t* my_sw32 = s_w_u32[row_local];
    const uint8_t* my_sw8 = reinterpret_cast<const uint8_t*>(my_sw32);

    int q_idx = lane32 & 15;
    int is_hi = lane32 >> 4;

    if (m_count == 1) {
        const float* xp0 = s_xptr[0];
        float acc0 = 0.0f;
        for (int kb = 0; kb < nb; kb += 8) {
            int cur_blocks = (nb - kb < 8) ? (nb - kb) : 8;
            int slice_bytes = cur_blocks * 17;
            if (row_global < N) {
                const uint8_t* src = w_row + (size_t)kb * 17;
                if ((((uintptr_t)src) & 3u) == 0u && (slice_bytes & 3) == 0) {
                    int n_u32 = slice_bytes >> 2;
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
                    if (lane32 < n_u32) my_sw32[lane32] = src32[lane32];
                    if (lane32 + 32 < n_u32) my_sw32[lane32 + 32] = src32[lane32 + 32];
                } else {
                    uint8_t* dst_s = reinterpret_cast<uint8_t*>(my_sw32);
                    for (int i = lane32; i < slice_bytes; i += 32) dst_s[i] = src[i];
                }
            }
            __syncthreads();
            if (row_global < N) {
                for (int b = 0; b < cur_blocks; ++b) {
                    const uint8_t* blk = my_sw8 + b * 17;
                    float scale = e8m0_to_fp32_half(blk[0]);
                    uint8_t q = blk[1 + q_idx];
                    float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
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
        for (int kb = 0; kb < nb; kb += 8) {
            int cur_blocks = (nb - kb < 8) ? (nb - kb) : 8;
            int slice_bytes = cur_blocks * 17;
            if (row_global < N) {
                const uint8_t* src = w_row + (size_t)kb * 17;
                if ((((uintptr_t)src) & 3u) == 0u && (slice_bytes & 3) == 0) {
                    int n_u32 = slice_bytes >> 2;
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
                    if (lane32 < n_u32) my_sw32[lane32] = src32[lane32];
                    if (lane32 + 32 < n_u32) my_sw32[lane32 + 32] = src32[lane32 + 32];
                } else {
                    uint8_t* dst_s = reinterpret_cast<uint8_t*>(my_sw32);
                    for (int i = lane32; i < slice_bytes; i += 32) dst_s[i] = src[i];
                }
            }
            __syncthreads();
            if (row_global < N) {
                for (int b = 0; b < cur_blocks; ++b) {
                    const uint8_t* blk = my_sw8 + b * 17;
                    float scale = e8m0_to_fp32_half(blk[0]);
                    uint8_t q = blk[1 + q_idx];
                    float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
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
        for (int kb = 0; kb < nb; kb += 8) {
            int cur_blocks = (nb - kb < 8) ? (nb - kb) : 8;
            int slice_bytes = cur_blocks * 17;
            if (row_global < N) {
                const uint8_t* src = w_row + (size_t)kb * 17;
                if ((((uintptr_t)src) & 3u) == 0u && (slice_bytes & 3) == 0) {
                    int n_u32 = slice_bytes >> 2;
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
                    if (lane32 < n_u32) my_sw32[lane32] = src32[lane32];
                    if (lane32 + 32 < n_u32) my_sw32[lane32 + 32] = src32[lane32 + 32];
                } else {
                    uint8_t* dst_s = reinterpret_cast<uint8_t*>(my_sw32);
                    for (int i = lane32; i < slice_bytes; i += 32) dst_s[i] = src[i];
                }
            }
            __syncthreads();
            if (row_global < N) {
                for (int b = 0; b < cur_blocks; ++b) {
                    const uint8_t* blk = my_sw8 + b * 17;
                    float scale = e8m0_to_fp32_half(blk[0]);
                    uint8_t q = blk[1 + q_idx];
                    float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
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
        for (int kb = 0; kb < nb; kb += 8) {
            int cur_blocks = (nb - kb < 8) ? (nb - kb) : 8;
            int slice_bytes = cur_blocks * 17;
            if (row_global < N) {
                const uint8_t* src = w_row + (size_t)kb * 17;
                if ((((uintptr_t)src) & 3u) == 0u && (slice_bytes & 3) == 0) {
                    int n_u32 = slice_bytes >> 2;
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
                    if (lane32 < n_u32) my_sw32[lane32] = src32[lane32];
                    if (lane32 + 32 < n_u32) my_sw32[lane32 + 32] = src32[lane32 + 32];
                } else {
                    uint8_t* dst_s = reinterpret_cast<uint8_t*>(my_sw32);
                    for (int i = lane32; i < slice_bytes; i += 32) dst_s[i] = src[i];
                }
            }
            __syncthreads();
            if (row_global < N) {
                for (int b = 0; b < cur_blocks; ++b) {
                    const uint8_t* blk = my_sw8 + b * 17;
                    float scale = e8m0_to_fp32_half(blk[0]);
                    uint8_t q = blk[1 + q_idx];
                    float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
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

// Path B1: 128-bit float4 LDS Register-Tiled FP32 Grouped GEMM (BM=32, BN=128, BK=32) for medium-batch (Case 5!)
// CTA = 256 threads (8 M-threads x 32 N-threads), each thread computes 4x4 contiguous tile via ONLY 2 float4 SMEM loads!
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
    __shared__ float s_A[32][32];  // [K][M] -> 4 KiB, 16B-aligned rows!
    __shared__ float s_B[32][128]; // [K][N] -> 16 KiB, 16B-aligned rows!

    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        s_slots[tid] = s;
        int tok = s / top_k;
        int slot = s - tok * top_k;
        s_xrow[tid] = tok * n_in_ch + (slot % n_in_ch);
    }
    __syncthreads();

    int tm = tid >> 5; // 0..7 -> M rows tm*4 .. tm*4+3
    int tn = tid & 31; // 0..31 -> N cols tn*4 .. tn*4+3

    float acc[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = 0.0f;
    }

    int nb = K >> 5;
    size_t row_bytes = (size_t)nb * 17;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * N * row_bytes;

    int a_m = tid >> 3;        // 0..31
    int a_k4 = (tid & 7) * 4;  // 0, 4, ..., 28

    int b_r = tid >> 1;        // 0..127
    int b_half = tid & 1;      // 0..1
    int b_rg = row_base + b_r;
    int b_koff = b_half * 8;

    for (int ib = 0; ib < nb; ++ib) {
        // 1. Load A[32][32] transposed into s_A[k][m]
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

        // 3. 128-bit float4 SMEM loads -> 16 FMAs per 2 LDS instructions!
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

    // 4. Coalesced 128-bit float4 store to dst_f32 (with scalar tail guard for non-multiple-of-4 N)
    int col_base = row_base + tn * 4;
    bool full_vec4 = (col_base + 4 <= N) && (((size_t)N & 3u) == 0u);
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int m = tm * 4 + mi;
        if (m < m_count) {
            float* dst_row = dst_f32 + (size_t)s_slots[m] * N + col_base;
            if (full_vec4) {
                float4 out4 = make_float4(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3]);
                reinterpret_cast<float4*>(dst_row)[0] = out4;
            } else {
                if (col_base + 0 < N) dst_row[0] = acc[mi][0];
                if (col_base + 1 < N) dst_row[1] = acc[mi][1];
                if (col_base + 2 < N) dst_row[2] = acc[mi][2];
                if (col_base + 3 < N) dst_row[3] = acc[mi][3];
            }
        }
    }
}

// Path B2: 128-bit float4 LDS Register-Tiled FP32 Grouped GEMM (BM=64, BN=64, BK=32) for large-batch (Case 6!)
// CTA = 256 threads (16 M-threads x 16 N-threads), each thread computes 4x4 contiguous tile via ONLY 2 float4 SMEM loads!
static __global__ __launch_bounds__(256) void grouped_mxfp4_fp32gemm_64x64_f4_kernel(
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
    int row_base = blockIdx.x * 64;
    int tid = threadIdx.x;

    if (eid < 0) {
        for (int idx = tid; idx < m_count * 64; idx += 256) {
            int m = idx >> 6;
            int col = idx & 63;
            if (row_base + col < N) {
                int s = sorted_slots[m_start + m];
                dst_f32[(size_t)s * N + row_base + col] = 0.0f;
            }
        }
        return;
    }

    __shared__ int32_t s_slots[64];
    __shared__ int32_t s_xrow[64];
    __shared__ float s_A[32][64]; // [K][M] -> 8 KiB, 16B-aligned!
    __shared__ float s_B[32][64]; // [K][N] -> 8 KiB, 16B-aligned!

    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        s_slots[tid] = s;
        int tok = s / top_k;
        int slot = s - tok * top_k;
        s_xrow[tid] = tok * n_in_ch + (slot % n_in_ch);
    }
    __syncthreads();

    int tm = tid >> 4; // 0..15 -> M rows tm*4 .. tm*4+3
    int tn = tid & 15; // 0..15 -> N cols tn*4 .. tn*4+3

    float acc[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = 0.0f;
    }

    int nb = K >> 5;
    size_t row_bytes = (size_t)nb * 17;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * N * row_bytes;

    int b_r = tid >> 2;  // 0..63
    int b_q4 = tid & 3;  // 0..3
    int b_rg = row_base + b_r;
    int b_koff = b_q4 * 4;

    for (int ib = 0; ib < nb; ++ib) {
        // 1. Load A[64][32] transposed into s_A[k][m]
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 256;
            int m = idx >> 3;        // 0..63
            int k4 = (idx & 7) * 4;  // 0, 4, ..., 28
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

        // 2. Load & Dequant B[64][32] transposed into s_B[k][r]
        if (b_rg < N) {
            const uint8_t* bp = w_expert + (size_t)b_rg * row_bytes + (size_t)ib * 17;
            float scale = e8m0_to_fp32_half(bp[0]);
            const uint8_t* qs = bp + 1 + b_koff;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t q = qs[j];
                s_B[b_koff + j][b_r]      = scale * mxfp4_nibble_to_f32(q & 0x0fu);
                s_B[b_koff + j + 16][b_r] = scale * mxfp4_nibble_to_f32(q >> 4);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_B[b_koff + j][b_r]      = 0.0f;
                s_B[b_koff + j + 16][b_r] = 0.0f;
            }
        }
        __syncthreads();

        // 3. 128-bit float4 SMEM loads -> 16 FMAs per 2 LDS instructions!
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
                float4 out4 = make_float4(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3]);
                reinterpret_cast<float4*>(dst_row)[0] = out4;
            } else {
                if (col_base + 0 < N) dst_row[0] = acc[mi][0];
                if (col_base + 1 < N) dst_row[1] = acc[mi][1];
                if (col_base + 2 < N) dst_row[2] = acc[mi][2];
                if (col_base + 3 < N) dst_row[3] = acc[mi][3];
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
        dim3 grid((N + 7) / 8, max_tiles);
        if ((K >> 5) <= 32) {
            grouped_mxfp4_u4_shot_kernel<<<grid, 256, 0, stream>>>(
                vx_bytes, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
                dst_f32, K, N, top_k, n_in_ch
            );
        } else {
            grouped_mxfp4_32lane_deepk_kernel<<<grid, 256, 0, stream>>>(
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
        dim3 grid((N + 63) / 64, max_tiles);
        grouped_mxfp4_fp32gemm_64x64_f4_kernel<<<grid, 256, 0, stream>>>(
            vx_bytes, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, top_k, n_in_ch
        );
    }
}
