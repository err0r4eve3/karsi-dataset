// op5_moe_mxfp4_grouped candidate 1:
// - Graph-safe GPU slot grouping by expert_id (when slots > 16 or collisions likely)
// - Coalesced 128-bit uint4 W loads + float4 X loads into LDS/SMEM (<= 25 KiB for 2+ CTAs/CU)
// - 16-lane sub-warps (4 per wave64, 16 per 256-thread CTA) processing R_TILE=32 rows (2 rows/sub-warp)
// - Branchless bit-exact fast_e8m0_scale & register bit-packed MXFP4 LUT decode
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

struct block_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};

static constexpr int R_TILE = 32;
static constexpr int M_TILE = 8;
static constexpr int CHUNK_NB = 24;   // 768 K per outer chunk
static constexpr int X_CHUNK_NB = 12; // 384 K per x-SMEM chunk (12 KiB for M=8)
static constexpr int MAX_E_BANK = 1024;
static constexpr int MAX_SLOTS = 65536;

__device__ int32_t g_sorted_slots[MAX_SLOTS];
__device__ int32_t g_tile_eid[MAX_SLOTS];
__device__ int32_t g_tile_start[MAX_SLOTS];
__device__ int32_t g_tile_len[MAX_SLOTS];
__device__ int32_t g_num_tiles;

static __device__ __forceinline__ float fast_e8m0_scale(uint8_t e) {
    uint32_t bits = (e != 0) ? ((uint32_t)e << 23) : 0x00400000u;
    return __uint_as_float(bits) * 0.5f;
}

static __device__ __forceinline__ float fast_mxfp4_decode(uint32_t nib) {
    int mag = (int)((0xC8643210u >> ((nib & 7u) << 2)) & 0xFu);
    int neg = -((int)(nib >> 3) & 1);
    int val = (mag ^ neg) - neg;
    return (float)val;
}

static __device__ __forceinline__ float subwarp_sum16(float x) {
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 8, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 4, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 2, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 1, 64);
    return x;
}

__global__ __launch_bounds__(256) void op5_group_slots_kernel(
    const int32_t* __restrict__ expert_ids,
    int total_slots,
    int e_bank
) {
    __shared__ int32_t s_counts[MAX_E_BANK];
    __shared__ int32_t s_offsets[MAX_E_BANK];
    __shared__ int32_t s_tile_off[MAX_E_BANK];

    int tid = threadIdx.x;
    for (int e = tid; e < e_bank; e += 256) {
        s_counts[e] = 0;
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += 256) {
        int eid = expert_ids[s] % e_bank;
        if (eid < 0) eid += e_bank;
        atomicAdd(&s_counts[eid], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int slot_acc = 0;
        int tile_acc = 0;
        for (int e = 0; e < e_bank; ++e) {
            int c = s_counts[e];
            s_offsets[e] = slot_acc;
            s_tile_off[e] = tile_acc;
            slot_acc += c;
            tile_acc += (c + M_TILE - 1) / M_TILE;
        }
        g_num_tiles = tile_acc;
    }
    __syncthreads();

    for (int e = tid; e < e_bank; e += 256) {
        int c = s_counts[e];
        if (c > 0) {
            int off = s_offsets[e];
            int toff = s_tile_off[e];
            int nt = (c + M_TILE - 1) / M_TILE;
            for (int k = 0; k < nt; ++k) {
                int t = toff + k;
                int rem = c - k * M_TILE;
                g_tile_eid[t] = e;
                g_tile_start[t] = off + k * M_TILE;
                g_tile_len[t] = (rem < M_TILE) ? rem : M_TILE;
            }
        }
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += 256) {
        int eid = expert_ids[s] % e_bank;
        if (eid < 0) eid += e_bank;
        int pos = atomicAdd(&s_offsets[eid], 1);
        g_sorted_slots[pos] = s;
    }
}

static __device__ __forceinline__ void load_contiguous_bytes_to_smem(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    size_t nbytes,
    int tid
) {
    if ((((uintptr_t)src) & 15u) == 0 && (((uintptr_t)dst) & 15u) == 0) {
        size_t n_vec4 = nbytes >> 4;
        const uint4* src_v = (const uint4*)src;
        uint4* dst_v = (uint4*)dst;
        for (size_t i = tid; i < n_vec4; i += 256) {
            dst_v[i] = src_v[i];
        }
        size_t tail_off = n_vec4 << 4;
        for (size_t i = tail_off + tid; i < nbytes; i += 256) {
            dst[i] = src[i];
        }
        return;
    }
    size_t misalign = ((uintptr_t)src) & 15u;
    size_t prefix = (misalign == 0) ? 0 : (16u - misalign);
    if (prefix > nbytes) prefix = nbytes;
    for (size_t i = tid; i < prefix; i += 256) {
        dst[i] = src[i];
    }
    size_t rem = nbytes - prefix;
    size_t n_vec4 = rem >> 4;
    const uint4* src_v = (const uint4*)(src + prefix);
    for (size_t i = tid; i < n_vec4; i += 256) {
        uint4 v = src_v[i];
        size_t dst_off = prefix + (i << 4);
        if ((((uintptr_t)(dst + dst_off)) & 15u) == 0) {
            *(uint4*)(dst + dst_off) = v;
        } else {
            uint8_t* p = dst + dst_off;
            memcpy(p, &v, 16);
        }
    }
    size_t tail_off = prefix + (n_vec4 << 4);
    for (size_t i = tail_off + tid; i < nbytes; i += 256) {
        dst[i] = src[i];
    }
}

template <int M_FIXED>
static __device__ __forceinline__ void run_gemm_tile(
    const block_mxfp4* __restrict__ w_experts,
    const float* __restrict__ x,
    float* __restrict__ y,
    int eid,
    int n_base,
    int R_cur,
    int M_cur,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ bids,
    int K,
    int N,
    int nb,
    uint8_t* __restrict__ w_smem,
    float* __restrict__ x_smem
) {
    int tid = threadIdx.x;
    int sw = tid >> 4;      // 0..15
    int lane16 = tid & 15;  // 0..15
    int r0 = sw;
    int r1 = sw + 16;

    float acc0[M_FIXED];
    float acc1[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    bool x_aligned16 = ((K & 3) == 0) && ((((uintptr_t)x) & 15u) == 0);

    for (int ib_base = 0; ib_base < nb; ib_base += CHUNK_NB) {
        int cur_nb = nb - ib_base;
        if (cur_nb > CHUNK_NB) cur_nb = CHUNK_NB;

        if (cur_nb == nb) {
            const uint8_t* w_base = (const uint8_t*)(w_experts + ((size_t)eid * N + n_base) * nb);
            load_contiguous_bytes_to_smem(w_smem, w_base, (size_t)R_cur * (size_t)nb * 17u, tid);
        } else {
            size_t chunk_row_bytes = (size_t)cur_nb * 17u;
            for (int r = 0; r < R_cur; ++r) {
                const uint8_t* w_row = (const uint8_t*)(w_experts + ((size_t)eid * N + (n_base + r)) * nb + ib_base);
                load_contiguous_bytes_to_smem(w_smem + (size_t)r * chunk_row_bytes, w_row, chunk_row_bytes, tid);
            }
        }
        __syncthreads();

        for (int x_sub = 0; x_sub < cur_nb; x_sub += X_CHUNK_NB) {
            int x_nb = cur_nb - x_sub;
            if (x_nb > X_CHUNK_NB) x_nb = X_CHUNK_NB;
            int x_k = x_nb * 32;
            int k_off = (ib_base + x_sub) * 32;

            if (x_aligned16) {
                int stride_f4 = x_k >> 2;
                int total_f4 = M_cur * stride_f4;
                for (int idx = tid; idx < total_f4; idx += 256) {
                    int m = idx / stride_f4;
                    int c4 = idx - m * stride_f4;
                    const float4* x_ptr = (const float4*)(x + (size_t)bids[m] * K + k_off);
                    *(float4*)(&x_smem[m * x_k + (c4 << 2)]) = x_ptr[c4];
                }
            } else {
                int total_f = M_cur * x_k;
                for (int idx = tid; idx < total_f; idx += 256) {
                    int m = idx / x_k;
                    int c = idx - m * x_k;
                    x_smem[m * x_k + c] = x[(size_t)bids[m] * K + k_off + c];
                }
            }
            __syncthreads();

            for (int ib = 0; ib < x_nb; ++ib) {
                float x0[M_FIXED];
                float x1[M_FIXED];
                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    if (m < M_cur) {
                        x0[m] = x_smem[m * x_k + ib * 32 + lane16];
                        x1[m] = x_smem[m * x_k + ib * 32 + lane16 + 16];
                    } else {
                        x0[m] = 0.0f;
                        x1[m] = 0.0f;
                    }
                }

                if (r0 < R_cur) {
                    const uint8_t* bp0 = w_smem + ((size_t)r0 * cur_nb + x_sub + ib) * 17u;
                    float d0 = fast_e8m0_scale(bp0[0]);
                    uint8_t q0 = bp0[1 + lane16];
                    float w00 = d0 * fast_mxfp4_decode(q0 & 0x0Fu);
                    float w01 = d0 * fast_mxfp4_decode(q0 >> 4);
                    #pragma unroll
                    for (int m = 0; m < M_FIXED; ++m) {
                        acc0[m] = fmaf(w00, x0[m], acc0[m]);
                        acc0[m] = fmaf(w01, x1[m], acc0[m]);
                    }
                }

                if (r1 < R_cur) {
                    const uint8_t* bp1 = w_smem + ((size_t)r1 * cur_nb + x_sub + ib) * 17u;
                    float d1 = fast_e8m0_scale(bp1[0]);
                    uint8_t q1 = bp1[1 + lane16];
                    float w10 = d1 * fast_mxfp4_decode(q1 & 0x0Fu);
                    float w11 = d1 * fast_mxfp4_decode(q1 >> 4);
                    #pragma unroll
                    for (int m = 0; m < M_FIXED; ++m) {
                        acc1[m] = fmaf(w10, x0[m], acc1[m]);
                        acc1[m] = fmaf(w11, x1[m], acc1[m]);
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        if (m < M_cur) {
            float s0 = subwarp_sum16(acc0[m]);
            float s1 = subwarp_sum16(acc1[m]);
            if (lane16 == 0) {
                if (r0 < R_cur) y[(size_t)slots[m] * N + (n_base + r0)] = s0;
                if (r1 < R_cur) y[(size_t)slots[m] * N + (n_base + r1)] = s1;
            }
        }
    }
}

__global__ __launch_bounds__(256) void op5_moe_gemm_grouped_kernel(
    const block_mxfp4* __restrict__ w_experts,
    const float* __restrict__ x,
    float* __restrict__ y,
    int top_k, int K, int N
) {
    int tile_idx = blockIdx.y;
    if (tile_idx >= g_num_tiles) return;
    int n_base = blockIdx.x * R_TILE;
    if (n_base >= N) return;
    int R_cur = N - n_base;
    if (R_cur > R_TILE) R_cur = R_TILE;

    int eid = g_tile_eid[tile_idx];
    int t_start = g_tile_start[tile_idx];
    int M_cur = g_tile_len[tile_idx];
    int nb = K / 32;

    __shared__ uint4 w_smem_u4[(R_TILE * CHUNK_NB * 17 + 15) / 16];
    __shared__ float4 x_smem_f4[M_TILE * X_CHUNK_NB * 8];
    uint8_t* w_smem = (uint8_t*)w_smem_u4;
    float* x_smem = (float*)x_smem_f4;
    __shared__ int32_t s_slots[M_TILE];
    __shared__ int32_t s_bids[M_TILE];

    int tid = threadIdx.x;
    if (tid < M_cur) {
        int s = g_sorted_slots[t_start + tid];
        s_slots[tid] = s;
        s_bids[tid] = s / top_k;
    }
    __syncthreads();

    if (M_cur == 1) {
        run_gemm_tile<1>(w_experts, x, y, eid, n_base, R_cur, 1, s_slots, s_bids, K, N, nb, w_smem, x_smem);
    } else if (M_cur == 2) {
        run_gemm_tile<2>(w_experts, x, y, eid, n_base, R_cur, 2, s_slots, s_bids, K, N, nb, w_smem, x_smem);
    } else if (M_cur <= 4) {
        run_gemm_tile<4>(w_experts, x, y, eid, n_base, R_cur, M_cur, s_slots, s_bids, K, N, nb, w_smem, x_smem);
    } else {
        run_gemm_tile<8>(w_experts, x, y, eid, n_base, R_cur, M_cur, s_slots, s_bids, K, N, nb, w_smem, x_smem);
    }
}

__global__ __launch_bounds__(256) void op5_moe_gemm_direct_kernel(
    const block_mxfp4* __restrict__ w_experts,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    float* __restrict__ y,
    int total_slots, int top_k, int K, int N, int e_bank
) {
    int slot = blockIdx.y;
    if (slot >= total_slots) return;
    int n_base = blockIdx.x * R_TILE;
    if (n_base >= N) return;
    int R_cur = N - n_base;
    if (R_cur > R_TILE) R_cur = R_TILE;

    int eid = expert_ids[slot] % e_bank;
    if (eid < 0) eid += e_bank;
    int b = slot / top_k;
    int nb = K / 32;

    __shared__ uint4 w_smem_u4[(R_TILE * CHUNK_NB * 17 + 15) / 16];
    __shared__ float4 x_smem_f4[X_CHUNK_NB * 8];
    uint8_t* w_smem = (uint8_t*)w_smem_u4;
    float* x_smem = (float*)x_smem_f4;

    int32_t slot_arr[1] = {slot};
    int32_t bid_arr[1] = {b};
    run_gemm_tile<1>(w_experts, x, y, eid, n_base, R_cur, 1, slot_arr, bid_arr, K, N, nb, w_smem, x_smem);
}

void launch_op5_moe_mxfp4(
    const void* w_experts, const float* x, const int32_t* expert_ids, float* y,
    int B, int top_k, int K, int N, int e_bank, cudaStream_t stream
) {
    int total_slots = B * top_k;
    if (total_slots <= 0 || N <= 0 || K <= 0 || e_bank <= 0) return;
    int n_blocks = (N + R_TILE - 1) / R_TILE;

    if (total_slots <= MAX_SLOTS && e_bank <= MAX_E_BANK && (total_slots > 16 || total_slots > e_bank)) {
        op5_group_slots_kernel<<<1, 256, 0, stream>>>(expert_ids, total_slots, e_bank);
        int max_m = (total_slots < e_bank) ? total_slots : e_bank;
        int max_tiles = (total_slots + max_m * (M_TILE - 1)) / M_TILE;
        if (max_tiles > total_slots) max_tiles = total_slots;
        dim3 grid(n_blocks, max_tiles);
        op5_moe_gemm_grouped_kernel<<<grid, 256, 0, stream>>>(
            (const block_mxfp4*)w_experts, x, y, top_k, K, N
        );
    } else {
        dim3 grid(n_blocks, total_slots);
        op5_moe_gemm_direct_kernel<<<grid, 256, 0, stream>>>(
            (const block_mxfp4*)w_experts, x, expert_ids, y, total_slots, top_k, K, N, e_bank
        );
    }
}
