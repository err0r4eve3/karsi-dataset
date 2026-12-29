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
    uint32_t bits = __float_as_uint(v) ^ ((uint32_t)(nib & 8u) << 28);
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
    int row_base = blockIdx.x * 16;
    int tid = threadIdx.x;
    int row_local = tid >> 4;
    int lane_in_row = tid & 15;
    int row_global = row_base + row_local;

    int32_t eid = expert_ids[s];
    if (eid < 0 || eid >= n_experts) {
        if (lane_in_row == 0 && row_global < N) {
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
        for (int ib = lane_in_row; ib < nb; ib += 16) {
            const uint8_t* blk = w_row + (size_t)ib * 17;
            float scale = e8m0_to_fp32_half(blk[0]);
            const uint8_t* qs = blk + 1;
            const float* xp = x_row + ib * 32;
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint8_t q = qs[j];
                dot = fmaf(mxfp4_nibble_to_f32(q & 0x0fu), xp[j], dot);
                dot = fmaf(mxfp4_nibble_to_f32(q >> 4), xp[j + 16], dot);
            }
            acc = fmaf(scale, dot, acc);
        }
    }
    acc += __shfl_xor_sync(0xffffffffffffffffULL, acc, 8);
    acc += __shfl_xor_sync(0xffffffffffffffffULL, acc, 4);
    acc += __shfl_xor_sync(0xffffffffffffffffULL, acc, 2);
    acc += __shfl_xor_sync(0xffffffffffffffffULL, acc, 1);
    if (lane_in_row == 0 && row_global < N) {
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
    int n_buckets = n_experts + 1; // bucket n_experts holds invalid expert_ids (<0 or >=n_experts)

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
            s_counts[e] = 0; // reset as scatter cursor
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

// Path A: Small-M Grouped Coalesced MXFP4 FP32 GEMV/GEMM
// CTA = 256 threads (4 Wave64s), BN = 16 rows, 16 lanes per row (intra-half shuffle, 0 SMEM reduce!),
// BM = 8 max slots per tile, BK_BLOCKS = 16 (BK = 512)
static __global__ __launch_bounds__(256) void grouped_mxfp4_smallm_kernel(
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
    int tid = threadIdx.x; // 0..255

    // Handle invalid expert_id (<0 or >=n_experts): zero output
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
    __shared__ int32_t s_xrow[8];
    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        s_slots[tid] = s;
        int tok = s / top_k;
        int slot = s - tok * top_k;
        s_xrow[tid] = tok * n_in_ch + (slot % n_in_ch);
    }

    // SMEM: s_w_u32 [16][69] (4416 B, 4B-aligned!) + s_x [8][512] (16384 B) = 20.8 KiB <= 32 KiB
    __shared__ uint32_t s_w_u32[16][69];
    __shared__ float s_x[8][512];
    __syncthreads();

    int nb = K >> 5; // K / 32
    size_t row_bytes = (size_t)nb * 17;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * N * row_bytes;

    int row_local = tid >> 4;   // 0..15
    int lane_in_row = tid & 15; // 0..15
    int row_global = row_base + row_local;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int kb = 0; kb < nb; kb += 16) {
        int cur_blocks = (nb - kb < 16) ? (nb - kb) : 16;
        int slice_bytes = cur_blocks * 17;

        // 1. Coalesced load of W[eid, row_base..row_base+15, kb..kb+cur_blocks-1] into s_w_u32
        if (row_global < N) {
            const uint8_t* src = w_expert + (size_t)row_global * row_bytes + (size_t)kb * 17;
            uint32_t* dst32 = s_w_u32[row_local];
            if ((((uintptr_t)src) & 3u) == 0u && (slice_bytes & 3) == 0) {
                int n_u32 = slice_bytes >> 2;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
                for (int i = lane_in_row; i < n_u32; i += 16) {
                    dst32[i] = src32[i];
                }
            } else {
                uint8_t* dst_s = reinterpret_cast<uint8_t*>(dst32);
                for (int i = lane_in_row; i < slice_bytes; i += 16) {
                    dst_s[i] = src[i];
                }
            }
        }

        // 2. Coalesced float4 load of X[s_xrow[0..m_count-1], kb*32 .. kb*32 + cur_blocks*32 - 1]
        int k_elems = cur_blocks * 32;
        int k_vec4 = k_elems >> 2; // cur_blocks * 8 <= 128
        int total_vec4 = m_count * k_vec4;
        for (int idx = tid; idx < total_vec4; idx += 256) {
            int m = idx / k_vec4;
            int v = idx - m * k_vec4;
            const float4* x_ptr = reinterpret_cast<const float4*>(x_f32 + (size_t)s_xrow[m] * K + kb * 32);
            reinterpret_cast<float4*>(s_x[m])[v] = x_ptr[v];
        }
        __syncthreads();

        // 3. Compute: lane_in_row handles block lane_in_row of row_local
        if (row_global < N && lane_in_row < cur_blocks) {
            const uint8_t* blk = reinterpret_cast<const uint8_t*>(s_w_u32[row_local]) + lane_in_row * 17;
            float scale = e8m0_to_fp32_half(blk[0]);
            const uint8_t* qs = blk + 1;
            int x_off = lane_in_row * 32;

            float dot[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) dot[m] = 0.0f;

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint8_t q = qs[j];
                float w_lo = mxfp4_nibble_to_f32(q & 0x0fu);
                float w_hi = mxfp4_nibble_to_f32(q >> 4);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < m_count) {
                        dot[m] = fmaf(w_lo, s_x[m][x_off + j], dot[m]);
                        dot[m] = fmaf(w_hi, s_x[m][x_off + j + 16], dot[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < m_count) {
                    acc[m] = fmaf(scale, dot[m], acc[m]);
                }
            }
        }
        __syncthreads();
    }

    // 4. Uniform 16-lane intra-half butterfly reduction across all 64 lanes
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < m_count) {
            float v = acc[m];
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
            if (lane_in_row == 0 && row_global < N) {
                dst_f32[(size_t)s_slots[m] * N + row_global] = v;
            }
        }
    }
}

// Path B: Large-M Fused Grouped MXFP4 -> FP16 WMMA (16x16x16) Matrix Core GEMM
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

    constexpr int SA_STRIDE = 72; // 64 + 8 padding
    constexpr int SB_STRIDE = 72; // 64 + 8 padding
    __shared__ union {
        struct {
            half A[32][SA_STRIDE];
            half B[64][SB_STRIDE];
        } ab;
        float C[32][64];
    } smem;

    __syncthreads();

    int warp_id = tid >> 6; // 0..3 (Wave64!)
    int warp_m = warp_id >> 1; // 0..1 -> M offset 0 or 16
    int warp_n = warp_id & 1;  // 0..1 -> N offset 0 or 32

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag1;
    wmma::fill_fragment(c_frag0, 0.0f);
    wmma::fill_fragment(c_frag1, 0.0f);

    int nb = K >> 5; // K / 32
    size_t row_bytes = (size_t)nb * 17;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * N * row_bytes;

    for (int kb = 0; kb < nb; kb += 2) {
        int cur_blocks = (nb - kb < 2) ? (nb - kb) : 2; // 1 or 2

        // 1. Load A: 32 rows x 64 floats = 512 float4s -> 2 float4s per thread
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 256; // 0..511
            int m = idx >> 4;           // 0..31
            int k4 = (idx & 15) * 4;    // 0, 4, ..., 60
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

        // 2. Load & Dequant B: 64 rows x 2 blocks = 128 blocks -> 2 threads per block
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

        // 3. WMMA 16x16x16 across cur_blocks * 2 steps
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

    // 4. Epilogue: store WMMA fragments to SMEM C, then coalesced write to dst_f32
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
        dim3 grid((N + 15) / 16, S);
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
        dim3 grid((N + 15) / 16, max_tiles);
        grouped_mxfp4_smallm_kernel<<<grid, 256, 0, stream>>>(
            vx_bytes, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, top_k, n_in_ch
        );
    }
}
