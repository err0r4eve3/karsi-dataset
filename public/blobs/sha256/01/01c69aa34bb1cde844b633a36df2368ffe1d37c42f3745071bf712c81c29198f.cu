#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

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
    int row_local = tid >> 5;   // 0..7
    int lane32 = tid & 31;      // 0..31 (intra-half of Wave64!)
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
    int32_t* __restrict__ sorted_slots,    // [S]
    int32_t* __restrict__ tile_expert,     // [max_tiles]
    int32_t* __restrict__ tile_m_start,    // [max_tiles]
    int32_t* __restrict__ tile_m_count,    // [max_tiles]
    int32_t* __restrict__ num_tiles_out,   // [1]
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

// Path A: Ultra-fast 32-lane-per-row Grouped Coalesced MXFP4 FP32 GEMV/GEMM
// CTA = 256 threads (4 Wave64s = 8 half-waves), BN = 8 rows, 32 lanes per row (1 elem/lane/block!),
// BM = 8 max slots per tile, BK_BLOCKS = 8 (136 bytes = 34 uint32s per row, 100% coalesced!)
// SMEM = ONLY 1.2 KiB (zero bank conflicts, max CTA occupancy!)
static __global__ __launch_bounds__(256) void grouped_mxfp4_32lane_kernel(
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
    int tid = threadIdx.x; // 0..255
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
    __shared__ uint32_t s_w_u32[8][36]; // 34 uint32s = 136 bytes = 8 blocks per row (1.15 KiB total!)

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
        if (lane32 == 0 && row_global < N) {
            dst_f32[(size_t)s_slots[0] * N + row_global] = acc0;
        }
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
                    for (int m = 0; m < m_count; ++m) {
                        acc[m] = fmaf(w, s_xptr[m][k_idx], acc[m]);
                    }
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
            if (lane32 == 0 && row_global < N) {
                dst_f32[(size_t)s_slots[m] * N + row_global] = v;
            }
        }
    }
}

// Path B: Large-M Fused Grouped MXFP4 -> FP16 WMMA (16x16x16) Matrix Core GEMM
// SA_STRIDE = 64, SB_STRIDE = 64 (exact multiples of 16 for MACA cu-bridge wmma!)
static __global__ __launch_bounds__(256) void grouped_mxfp4_wmma_kernel(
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
    int row_base = blockIdx.x * 64;
    int tid = threadIdx.x; // 0..255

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

    __shared__ int32_t s_slots[32];
    __shared__ int32_t s_xrow[32];
    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        s_slots[tid] = s;
        int tok = s / top_k;
        int slot = s - tok * top_k;
        s_xrow[tid] = tok * n_in_ch + (slot % n_in_ch);
    }

    constexpr int SA_STRIDE = 64;
    constexpr int SB_STRIDE = 64;
    __shared__ union {
        struct {
            half A[32][SA_STRIDE];
            half B[64][SB_STRIDE];
        } ab;
        float C[32][64];
    } smem;

    __syncthreads();

    int warp_id = tid >> 6;    // 0..3 (Wave64!)
    int warp_m = warp_id >> 1; // 0..1 -> M offset 0 or 16
    int warp_n = warp_id & 1;  // 0..1 -> N offset 0 or 32

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag1;
    wmma::fill_fragment(c_frag0, 0.0f);
    wmma::fill_fragment(c_frag1, 0.0f);

    int nb = K >> 5;
    size_t row_bytes = (size_t)nb * 17;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * N * row_bytes;

    for (int kb = 0; kb < nb; kb += 2) {
        int cur_blocks = (nb - kb < 2) ? (nb - kb) : 2;

        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 256;
            int m = idx >> 4;
            int k4 = (idx & 15) * 4;
            if (m < m_count && k4 < cur_blocks * 32) {
                float4 xv = reinterpret_cast<const float4*>(x_f32 + (size_t)s_xrow[m] * K + kb * 32)[k4 >> 2];
                smem.ab.A[m][k4 + 0] = __float2half_rn(xv.x);
                smem.ab.A[m][k4 + 1] = __float2half_rn(xv.y);
                smem.ab.A[m][k4 + 2] = __float2half_rn(xv.z);
                smem.ab.A[m][k4 + 3] = __float2half_rn(xv.w);
            } else {
                half z = __float2half_rn(0.0f);
                smem.ab.A[m][k4 + 0] = z;
                smem.ab.A[m][k4 + 1] = z;
                smem.ab.A[m][k4 + 2] = z;
                smem.ab.A[m][k4 + 3] = z;
            }
        }

        {
            int r = tid >> 2;
            int blk_local = (tid >> 1) & 1;
            int half_blk = tid & 1;
            int rg = row_base + r;
            int k_off = blk_local * 32 + half_blk * 8;
            if (rg < N && blk_local < cur_blocks) {
                const uint8_t* bp = w_expert + (size_t)rg * row_bytes + (size_t)(kb + blk_local) * 17;
                float scale = e8m0_to_fp32_half(bp[0]);
                const uint8_t* qs = bp + 1 + half_blk * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t q = qs[j];
                    smem.ab.B[r][k_off + j]      = __float2half_rn(scale * mxfp4_nibble_to_f32(q & 0x0fu));
                    smem.ab.B[r][k_off + j + 16] = __float2half_rn(scale * mxfp4_nibble_to_f32(q >> 4));
                }
            } else {
                half z = __float2half_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    smem.ab.B[r][k_off + j]      = z;
                    smem.ab.B[r][k_off + j + 16] = z;
                }
            }
        }

        __syncthreads();

        int n_ksteps = cur_blocks * 2;
        for (int kk = 0; kk < n_ksteps; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag0;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag1;
            wmma::load_matrix_sync(a_frag, &smem.ab.A[warp_m * 16][kk * 16], SA_STRIDE);
            wmma::load_matrix_sync(b_frag0, &smem.ab.B[warp_n * 32 + 0][kk * 16], SB_STRIDE);
            wmma::load_matrix_sync(b_frag1, &smem.ab.B[warp_n * 32 + 16][kk * 16], SB_STRIDE);
            wmma::mma_sync(c_frag0, a_frag, b_frag0, c_frag0);
            wmma::mma_sync(c_frag1, a_frag, b_frag1, c_frag1);
        }

        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.C[warp_m * 16][warp_n * 32 + 0], c_frag0, 64, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.C[warp_m * 16][warp_n * 32 + 16], c_frag1, 64, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < m_count * 64; idx += 256) {
        int m = idx >> 6;
        int col = idx & 63;
        if (row_base + col < N) {
            dst_f32[(size_t)s_slots[m] * N + row_base + col] = smem.C[m][col];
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
    bool use_wmma = (n_tokens >= 16);
    int BM = use_wmma ? 32 : 8;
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

    if (use_wmma) {
        dim3 grid((N + 63) / 64, max_tiles);
        grouped_mxfp4_wmma_kernel<<<grid, 256, 0, stream>>>(
            vx_bytes, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, top_k, n_in_ch
        );
    } else {
        dim3 grid((N + 7) / 8, max_tiles);
        grouped_mxfp4_32lane_kernel<<<grid, 256, 0, stream>>>(
            vx_bytes, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, top_k, n_in_ch
        );
    }
}
