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

// Path A: 128-bit uint4 Coalesced 32-lane-per-row Grouped MXFP4 FP32 GEMV/GEMM (n_tokens <= 8)
// BK_BLOCKS = 32 (544 B = 34 uint4s per row; for K=768 nb=24 -> SINGLE 128-bit load & SINGLE barrier!)
// SMEM = 4.5 KiB (max occupancy, 16-32 B in flight per thread -> saturates HBM bandwidth!)
static __global__ __launch_bounds__(256) void grouped_mxfp4_u4_smallm_kernel(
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
    // 8 rows * 34 uint4s = 272 uint4s = 4352 B (16B-aligned!)
    __shared__ uint4 s_w_u4[8][34];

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
    const uint8_t* w_expert = vx_bytes + (size_t)eid * N * row_bytes;
    const uint8_t* w_row = w_expert + (size_t)(row_global < N ? row_global : 0) * row_bytes;
    uint4* my_sw4 = s_w_u4[row_local];
    const uint8_t* my_sw8 = reinterpret_cast<const uint8_t*>(my_sw4);

    int q_idx = lane32 & 15;
    int is_hi = lane32 >> 4;

    // Fast path: full-row single-shot contiguous uint4 load when nb <= 32 (e.g. K=768 -> 8*408 = 3264 B = 204 uint4s!)
    bool single_shot = (nb <= 32) && (row_base + 8 <= N) &&
                       ((((uintptr_t)(w_expert + (size_t)row_base * row_bytes)) & 15u) == 0u) &&
                       (((8 * row_bytes) & 15u) == 0u);

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    if (single_shot) {
        int total_u4 = (int)((8 * row_bytes) >> 4);
        const uint4* src_all = reinterpret_cast<const uint4*>(w_expert + (size_t)row_base * row_bytes);
        uint4* dst_all = &s_w_u4[0][0];
        if (tid < total_u4) dst_all[tid] = src_all[tid];
        if (tid + 256 < total_u4) dst_all[tid + 256] = src_all[tid + 256];
        __syncthreads();

        const uint8_t* row_smem = reinterpret_cast<const uint8_t*>(dst_all) + (size_t)row_local * row_bytes;
        if (m_count == 1) {
            const float* xp0 = s_xptr[0];
            float a0 = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row_smem + b * 17;
                float scale = e8m0_to_fp32_half(blk[0]);
                uint8_t q = blk[1 + q_idx];
                float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
                a0 = fmaf(w, xp0[b * 32 + lane32], a0);
            }
            acc[0] = a0;
        } else if (m_count == 2) {
            const float* xp0 = s_xptr[0];
            const float* xp1 = s_xptr[1];
            float a0 = 0.0f, a1 = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row_smem + b * 17;
                float scale = e8m0_to_fp32_half(blk[0]);
                uint8_t q = blk[1 + q_idx];
                float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
                int k_idx = b * 32 + lane32;
                a0 = fmaf(w, xp0[k_idx], a0);
                a1 = fmaf(w, xp1[k_idx], a1);
            }
            acc[0] = a0; acc[1] = a1;
        } else if (m_count <= 4) {
            const float* xp0 = s_xptr[0];
            const float* xp1 = s_xptr[1];
            const float* xp2 = s_xptr[2];
            const float* xp3 = (m_count == 4) ? s_xptr[3] : xp2;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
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
            acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3;
        } else {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row_smem + b * 17;
                float scale = e8m0_to_fp32_half(blk[0]);
                uint8_t q = blk[1 + q_idx];
                float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
                int k_idx = b * 32 + lane32;
                for (int m = 0; m < m_count; ++m) {
                    acc[m] = fmaf(w, s_xptr[m][k_idx], acc[m]);
                }
            }
        }
    } else {
        for (int kb = 0; kb < nb; kb += 32) {
            int cur_blocks = (nb - kb < 32) ? (nb - kb) : 32;
            int slice_bytes = cur_blocks * 17;
            if (row_global < N) {
                const uint8_t* src = w_row + (size_t)kb * 17;
                if ((((uintptr_t)src) & 15u) == 0u && (slice_bytes & 15) == 0) {
                    int n_u4 = slice_bytes >> 4; // 34 for 32 blocks
                    const uint4* src4 = reinterpret_cast<const uint4*>(src);
                    if (lane32 < n_u4) my_sw4[lane32] = src4[lane32];
                    if (lane32 + 32 < n_u4) my_sw4[lane32 + 32] = src4[lane32 + 32];
                } else if ((((uintptr_t)src) & 3u) == 0u && (slice_bytes & 3) == 0) {
                    int n_u32 = slice_bytes >> 2;
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
                    uint32_t* dst32 = reinterpret_cast<uint32_t*>(my_sw4);
                    for (int i = lane32; i < n_u32; i += 32) dst32[i] = src32[i];
                } else {
                    uint8_t* dst_s = reinterpret_cast<uint8_t*>(my_sw4);
                    for (int i = lane32; i < slice_bytes; i += 32) dst_s[i] = src[i];
                }
            }
            __syncthreads();
            if (row_global < N) {
                if (m_count == 1) {
                    const float* xp0 = s_xptr[0];
                    float a0 = acc[0];
                    for (int b = 0; b < cur_blocks; ++b) {
                        const uint8_t* blk = my_sw8 + b * 17;
                        float scale = e8m0_to_fp32_half(blk[0]);
                        uint8_t q = blk[1 + q_idx];
                        float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
                        a0 = fmaf(w, xp0[(kb + b) * 32 + lane32], a0);
                    }
                    acc[0] = a0;
                } else if (m_count == 2) {
                    const float* xp0 = s_xptr[0];
                    const float* xp1 = s_xptr[1];
                    float a0 = acc[0], a1 = acc[1];
                    for (int b = 0; b < cur_blocks; ++b) {
                        const uint8_t* blk = my_sw8 + b * 17;
                        float scale = e8m0_to_fp32_half(blk[0]);
                        uint8_t q = blk[1 + q_idx];
                        float w = scale * mxfp4_nibble_to_f32(is_hi ? (q >> 4) : (q & 0x0fu));
                        int k_idx = (kb + b) * 32 + lane32;
                        a0 = fmaf(w, xp0[k_idx], a0);
                        a1 = fmaf(w, xp1[k_idx], a1);
                    }
                    acc[0] = a0; acc[1] = a1;
                } else {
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
            }
            __syncthreads();
        }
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

// Path B: Large-M Fused Grouped MXFP4 -> FP16 WMMA (16x16x16) Matrix Core GEMM
// Both matrix_a and matrix_b use wmma::row_major (s_B stored transposed [BK][BN]), separate SMEM (no union!)
static __global__ __launch_bounds__(256) void grouped_mxfp4_wmma_rowmajor_kernel(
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
    __shared__ half s_A[32][64];
    __shared__ half s_B[64][64]; // [K][N] row-major!
    __shared__ float s_C[32][64];

    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        s_slots[tid] = s;
        int tok = s / top_k;
        int slot = s - tok * top_k;
        s_xrow[tid] = tok * n_in_ch + (slot % n_in_ch);
    }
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

        // 1. Load A[32][64]
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 256;
            int m = idx >> 4;
            int k4 = (idx & 15) * 4;
            if (m < m_count && k4 < cur_blocks * 32) {
                float4 xv = reinterpret_cast<const float4*>(x_f32 + (size_t)s_xrow[m] * K + kb * 32)[k4 >> 2];
                s_A[m][k4 + 0] = __float2half_rn(xv.x);
                s_A[m][k4 + 1] = __float2half_rn(xv.y);
                s_A[m][k4 + 2] = __float2half_rn(xv.z);
                s_A[m][k4 + 3] = __float2half_rn(xv.w);
            } else {
                half z = __float2half_rn(0.0f);
                s_A[m][k4 + 0] = z;
                s_A[m][k4 + 1] = z;
                s_A[m][k4 + 2] = z;
                s_A[m][k4 + 3] = z;
            }
        }

        // 2. Load & Dequant B transposed into s_B[k][r] (row-major [64][64])
        {
            int r = tid >> 2;               // 0..63
            int blk_local = (tid >> 1) & 1; // 0..1
            int half_blk = tid & 1;         // 0..1
            int rg = row_base + r;
            int k_off = blk_local * 32 + half_blk * 8;
            if (rg < N && blk_local < cur_blocks) {
                const uint8_t* bp = w_expert + (size_t)rg * row_bytes + (size_t)(kb + blk_local) * 17;
                float scale = e8m0_to_fp32_half(bp[0]);
                const uint8_t* qs = bp + 1 + half_blk * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t q = qs[j];
                    s_B[k_off + j][r]      = __float2half_rn(scale * mxfp4_nibble_to_f32(q & 0x0fu));
                    s_B[k_off + j + 16][r] = __float2half_rn(scale * mxfp4_nibble_to_f32(q >> 4));
                }
            } else {
                half z = __float2half_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_B[k_off + j][r]      = z;
                    s_B[k_off + j + 16][r] = z;
                }
            }
        }

        __syncthreads();

        // 3. WMMA 16x16x16 (row_major A * row_major B -> float C)
        int n_ksteps = cur_blocks * 2;
        for (int kk = 0; kk < n_ksteps; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag0;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag1;
            wmma::load_matrix_sync(a_frag, &s_A[warp_m * 16][kk * 16], 64);
            wmma::load_matrix_sync(b_frag0, &s_B[kk * 16][warp_n * 32 + 0], 64);
            wmma::load_matrix_sync(b_frag1, &s_B[kk * 16][warp_n * 32 + 16], 64);
            wmma::mma_sync(c_frag0, a_frag, b_frag0, c_frag0);
            wmma::mma_sync(c_frag1, a_frag, b_frag1, c_frag1);
        }

        __syncthreads();
    }

    wmma::store_matrix_sync(&s_C[warp_m * 16][warp_n * 32 + 0], c_frag0, 64, wmma::mem_row_major);
    wmma::store_matrix_sync(&s_C[warp_m * 16][warp_n * 32 + 16], c_frag1, 64, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < m_count * 64; idx += 256) {
        int m = idx >> 6;
        int col = idx & 63;
        if (row_base + col < N) {
            dst_f32[(size_t)s_slots[m] * N + row_base + col] = s_C[m][col];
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
        grouped_mxfp4_wmma_rowmajor_kernel<<<grid, 256, 0, stream>>>(
            vx_bytes, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, top_k, n_in_ch
        );
    } else {
        dim3 grid((N + 7) / 8, max_tiles);
        grouped_mxfp4_u4_smallm_kernel<<<grid, 256, 0, stream>>>(
            vx_bytes, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, top_k, n_in_ch
        );
    }
}
