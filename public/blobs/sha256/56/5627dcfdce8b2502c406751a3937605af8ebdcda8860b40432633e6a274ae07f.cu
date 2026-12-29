#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

// v5:
// 1) Route ALL n_tokens >= 1 through fused MXFP4 -> FP16 Matrix Core (__builtin_mxc_mma_16x16x16f16):
//    - Replaces slow scalar-FMA small_tok kernel on Cases 1 & 2 (which regressed in v4)
//    - Smart m_count-bounded sm_x loader (zeros m >= m_count once before K-loop; loads only m < m_count)
// 2) Add BM=64, BN=64 fused MXFP4 -> FP16 Matrix Core kernel for large n_tokens (S >= n_experts * 24):
//    - 4x MXFP4 weight HBM & unpack reuse on Case 5 (avg 32 tok/expert) & Case 6 (avg 64 tok/expert)
//    - Guarded has_m1/has_m2/has_m3 to skip empty M-subtiles on partial tiles
// 3) 5-inst byte_perm MXFP4 -> FP16 unpack + bank-conflict-free padded sm_x[4][BM][17]

static __device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x == 0) ? 0x00400000u : ((uint32_t)x << 23);
    return __uint_as_float(bits) * 0.5f;
}

static __device__ __forceinline__ uint32_t read_u32_unaligned_lds(const uint32_t* w32, int byte_off) {
    int widx = byte_off >> 2;
    uint32_t sh = (uint32_t)(byte_off & 3);
    uint32_t lo = w32[widx];
    uint32_t hi = w32[widx + 1];
    return __builtin_mxc_byte_perm(hi, lo, 0x03020100u + sh * 0x01010101u);
}

static __device__ __forceinline__ void unpack_mxfp4_to_f16x8(
    uint32_t q4, uint32_t& lo0, uint32_t& lo1, uint32_t& hi0, uint32_t& hi1
) {
    constexpr uint32_t LUT_LO = 0x42403C00u;
    constexpr uint32_t LUT_HI = 0x4A484644u;
    uint32_t q_even = q4;
    uint32_t q_odd  = q4 >> 4;
    uint32_t hb_e = __builtin_mxc_byte_perm(LUT_HI, LUT_LO, q_even & 0x07070707u);
    hb_e |= (q_even & 0x08080808u) << 4;
    lo0 = __builtin_mxc_byte_perm(hb_e, 0u, 0x05000400u);
    lo1 = __builtin_mxc_byte_perm(hb_e, 0u, 0x07000600u);

    uint32_t hb_o = __builtin_mxc_byte_perm(LUT_HI, LUT_LO, q_odd & 0x07070707u);
    hb_o |= (q_odd & 0x08080808u) << 4;
    hi0 = __builtin_mxc_byte_perm(hb_o, 0u, 0x05000400u);
    hi1 = __builtin_mxc_byte_perm(hb_o, 0u, 0x07000600u);
}

// GPU counting-sort worklist builder
static __global__ __launch_bounds__(256) void build_moe_worklist_kernel(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_start,
    int32_t* __restrict__ tile_m_count,
    int32_t* __restrict__ num_tiles_out,
    int n_tokens, int top_k, int n_experts, int BM
) {
    __shared__ int32_t s_counts[514];
    __shared__ int32_t s_offsets[514];
    const int tid = threadIdx.x;
    const int S = n_tokens * top_k;
    const int n_buckets = n_experts + 1;
    for (int e = tid; e < n_buckets; e += 256) s_counts[e] = 0;
    __syncthreads();
    for (int s = tid; s < S; s += 256) {
        int32_t eid = expert_ids[s];
        int bucket = (eid >= 0 && eid < n_experts) ? eid : n_experts;
        atomicAdd(&s_counts[bucket], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int offset = 0, n_tiles = 0;
        for (int e = 0; e < n_buckets; ++e) {
            int cnt = s_counts[e];
            s_offsets[e] = offset;
            int out_eid = (e < n_experts) ? e : -1;
            for (int m = 0; m < cnt; m += BM) {
                tile_expert[n_tiles]  = out_eid;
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
    for (int s = tid; s < S; s += 256) {
        int32_t eid = expert_ids[s];
        int bucket = (eid >= 0 && eid < n_experts) ? eid : n_experts;
        int pos = atomicAdd(&s_counts[bucket], 1);
        sorted_slots[s_offsets[bucket] + pos] = s;
    }
}

// Fused MXFP4 -> FP16 Matrix Core kernel: BM=16, BN=64
static __global__ __launch_bounds__(256) void grouped_mxfp4_f16mma_bm16_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ num_tiles_ptr,
    float* __restrict__ dst_f32,
    int K, int N, int n_experts, int top_k, int n_in_ch
) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);
    constexpr int BM = 16;
    constexpr int BN = 64;

    const int tile_id = blockIdx.y;
    if (tile_id >= *num_tiles_ptr) return;

    const int eid      = tile_expert[tile_id];
    const int m_start  = tile_m_start[tile_id];
    const int m_count  = tile_m_count[tile_id];
    const int row_base = blockIdx.x * BN;
    const int tid      = threadIdx.x;
    const int nb       = K >> 5;
    const size_t nb01  = (size_t)nb * 17;
    const size_t nb02  = (size_t)N * nb01;

    if (eid < 0) {
        for (int idx = tid; idx < m_count * BN; idx += 256) {
            int m = idx >> 6, col = idx & 63;
            if (row_base + col < N) {
                int s = sorted_slots[m_start + m];
                dst_f32[(size_t)s * N + row_base + col] = 0.0f;
            }
        }
        return;
    }

    __shared__ const float* s_xptr[BM];
    __shared__ float*       s_dptr[BM];
    __shared__ uint4        sm_w_u4[BN][6];
    __shared__ uint8_t      sm_w_mis[BN];
    __shared__ uint32_t     sm_x[4][BM][17];

    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        int tok = s / top_k, slot = s - tok * top_k;
        s_xptr[tid] = x_f32 + ((size_t)tok * n_in_ch + (slot % n_in_ch)) * K;
        s_dptr[tid] = dst_f32 + (size_t)s * N;
    }
    if (m_count < BM) {
        int total_pad = 4 * (BM - m_count) * 16;
        for (int idx = tid; idx < total_pad; idx += 256) {
            int col = idx & 15;
            int bm = idx >> 4;
            int b_loc = bm & 3;
            int m_loc = m_count + (bm >> 2);
            sm_x[b_loc][m_loc][col] = 0u;
        }
    }
    __syncthreads();

    const int wave = tid >> 6, lane = tid & 63;
    const int m_sub = lane & 15, i32 = lane >> 4;
    v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const v4f z0 = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint8_t* w_end    = vx_bytes + (size_t)n_experts * nb02;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * nb02;
    const int w_r = tid >> 2, w_t = tid & 3;
    const int row_ld = row_base + w_r;
    const int total_f4 = m_count * 32;

    for (int kb = 0; kb < nb; kb += 4) {
        int cur_b = (nb - kb < 4) ? (nb - kb) : 4;
        if (row_ld < N) {
            const uint8_t* rp = w_expert + (size_t)row_ld * nb01 + (size_t)kb * 17;
            uintptr_t addr = (uintptr_t)rp;
            uint8_t mis = (uint8_t)(addr & 15u);
            if (w_t == 0) sm_w_mis[w_r] = mis;
            uintptr_t aligned_addr = addr & ~15ULL;
            if (aligned_addr + 96 <= (uintptr_t)w_end) {
                const uint4* src4 = reinterpret_cast<const uint4*>(aligned_addr);
                sm_w_u4[w_r][w_t] = src4[w_t];
                if (w_t < 2) sm_w_u4[w_r][4 + w_t] = src4[4 + w_t];
            } else {
                uint8_t* dst8 = reinterpret_cast<uint8_t*>(sm_w_u4[w_r]) + mis;
                int nbytes = cur_b * 17;
                for (int i = w_t; i < nbytes; i += 4) dst8[i] = rp[i];
            }
        }
        for (int idx = tid; idx < total_f4; idx += 256) {
            int f4_in_blk = idx & 7;
            int bm = idx >> 3;
            int b_loc = bm & 3;
            int m_loc = bm >> 2;
            if (b_loc < cur_b) {
                float4 xv = reinterpret_cast<const float4*>(s_xptr[m_loc] + (size_t)(kb + b_loc) * 32)[f4_in_blk];
                half2 h0 = __floats2half2_rn(xv.x, xv.y);
                half2 h1 = __floats2half2_rn(xv.z, xv.w);
                sm_x[b_loc][m_loc][f4_in_blk * 2]     = *reinterpret_cast<const uint32_t*>(&h0);
                sm_x[b_loc][m_loc][f4_in_blk * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            }
        }
        __syncthreads();

        int my_r = wave * 16 + m_sub;
        bool r_ok = (row_base + my_r < N);
        const uint8_t* r_sm_b = reinterpret_cast<const uint8_t*>(sm_w_u4[my_r]);
        const uint32_t* r_sm_32 = reinterpret_cast<const uint32_t*>(sm_w_u4[my_r]);
        int mis = r_ok ? (int)sm_w_mis[my_r] : 0;

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < cur_b) {
                uint32_t aux_q4 = 0u;
                float dw = 0.0f;
                if (r_ok) {
                    int blk_off = mis + b * 17;
                    dw = e8m0_to_fp32_half(r_sm_b[blk_off]);
                    aux_q4 = read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                }
                uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                v2u w_lo = {w_lo0, w_lo1};
                v2u w_hi = {w_hi0, w_hi1};

                const uint32_t* xp = &sm_x[b][m_sub][0];
                v2u x_lo = {xp[i32 * 2],     xp[i32 * 2 + 1]};
                v2u x_hi = {xp[8 + i32 * 2], xp[8 + i32 * 2 + 1]};
                v4f s = __builtin_mxc_mma_16x16x16f16(x_lo, w_lo, z0);
                s     = __builtin_mxc_mma_16x16x16f16(x_hi, w_hi, s);
                acc[0] = fmaf(dw, s[0], acc[0]);
                acc[1] = fmaf(dw, s[1], acc[1]);
                acc[2] = fmaf(dw, s[2], acc[2]);
                acc[3] = fmaf(dw, s[3], acc[3]);
            }
        }
        __syncthreads();
    }

    int out_row = row_base + wave * 16 + m_sub;
    if (out_row < N) {
        int m0 = i32 * 4;
        if (m0 + 0 < m_count) s_dptr[m0 + 0][out_row] = acc[0];
        if (m0 + 1 < m_count) s_dptr[m0 + 1][out_row] = acc[1];
        if (m0 + 2 < m_count) s_dptr[m0 + 2][out_row] = acc[2];
        if (m0 + 3 < m_count) s_dptr[m0 + 3][out_row] = acc[3];
    }
}

// Fused MXFP4 -> FP16 Matrix Core kernel: BM=32, BN=64
static __global__ __launch_bounds__(256) void grouped_mxfp4_f16mma_bm32_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ num_tiles_ptr,
    float* __restrict__ dst_f32,
    int K, int N, int n_experts, int top_k, int n_in_ch
) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);
    constexpr int BM = 32;
    constexpr int BN = 64;

    const int tile_id = blockIdx.y;
    if (tile_id >= *num_tiles_ptr) return;

    const int eid      = tile_expert[tile_id];
    const int m_start  = tile_m_start[tile_id];
    const int m_count  = tile_m_count[tile_id];
    const int row_base = blockIdx.x * BN;
    const int tid      = threadIdx.x;
    const int nb       = K >> 5;
    const size_t nb01  = (size_t)nb * 17;
    const size_t nb02  = (size_t)N * nb01;

    if (eid < 0) {
        for (int idx = tid; idx < m_count * BN; idx += 256) {
            int m = idx >> 6, col = idx & 63;
            if (row_base + col < N) {
                int s = sorted_slots[m_start + m];
                dst_f32[(size_t)s * N + row_base + col] = 0.0f;
            }
        }
        return;
    }

    __shared__ const float* s_xptr[BM];
    __shared__ float*       s_dptr[BM];
    __shared__ uint4        sm_w_u4[BN][6];
    __shared__ uint8_t      sm_w_mis[BN];
    __shared__ uint32_t     sm_x[4][BM][17];

    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        int tok = s / top_k, slot = s - tok * top_k;
        s_xptr[tid] = x_f32 + ((size_t)tok * n_in_ch + (slot % n_in_ch)) * K;
        s_dptr[tid] = dst_f32 + (size_t)s * N;
    }
    if (m_count < BM) {
        int total_pad = 4 * (BM - m_count) * 16;
        for (int idx = tid; idx < total_pad; idx += 256) {
            int col = idx & 15;
            int bm = idx >> 4;
            int b_loc = bm & 3;
            int m_loc = m_count + (bm >> 2);
            sm_x[b_loc][m_loc][col] = 0u;
        }
    }
    __syncthreads();

    const int wave = tid >> 6, lane = tid & 63;
    const int m_sub = lane & 15, i32 = lane >> 4;
    v4f acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
    const v4f z0 = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool has_m1 = (m_count > 16);

    const uint8_t* w_end    = vx_bytes + (size_t)n_experts * nb02;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * nb02;
    const int w_r = tid >> 2, w_t = tid & 3;
    const int row_ld = row_base + w_r;
    const int total_f4 = m_count * 32;

    for (int kb = 0; kb < nb; kb += 4) {
        int cur_b = (nb - kb < 4) ? (nb - kb) : 4;
        if (row_ld < N) {
            const uint8_t* rp = w_expert + (size_t)row_ld * nb01 + (size_t)kb * 17;
            uintptr_t addr = (uintptr_t)rp;
            uint8_t mis = (uint8_t)(addr & 15u);
            if (w_t == 0) sm_w_mis[w_r] = mis;
            uintptr_t aligned_addr = addr & ~15ULL;
            if (aligned_addr + 96 <= (uintptr_t)w_end) {
                const uint4* src4 = reinterpret_cast<const uint4*>(aligned_addr);
                sm_w_u4[w_r][w_t] = src4[w_t];
                if (w_t < 2) sm_w_u4[w_r][4 + w_t] = src4[4 + w_t];
            } else {
                uint8_t* dst8 = reinterpret_cast<uint8_t*>(sm_w_u4[w_r]) + mis;
                int nbytes = cur_b * 17;
                for (int i = w_t; i < nbytes; i += 4) dst8[i] = rp[i];
            }
        }
        for (int idx = tid; idx < total_f4; idx += 256) {
            int f4_in_blk = idx & 7;
            int bm = idx >> 3;
            int b_loc = bm & 3;
            int m_loc = bm >> 2;
            if (b_loc < cur_b) {
                float4 xv = reinterpret_cast<const float4*>(s_xptr[m_loc] + (size_t)(kb + b_loc) * 32)[f4_in_blk];
                half2 h0 = __floats2half2_rn(xv.x, xv.y);
                half2 h1 = __floats2half2_rn(xv.z, xv.w);
                sm_x[b_loc][m_loc][f4_in_blk * 2]     = *reinterpret_cast<const uint32_t*>(&h0);
                sm_x[b_loc][m_loc][f4_in_blk * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            }
        }
        __syncthreads();

        int my_r = wave * 16 + m_sub;
        bool r_ok = (row_base + my_r < N);
        const uint8_t* r_sm_b = reinterpret_cast<const uint8_t*>(sm_w_u4[my_r]);
        const uint32_t* r_sm_32 = reinterpret_cast<const uint32_t*>(sm_w_u4[my_r]);
        int mis = r_ok ? (int)sm_w_mis[my_r] : 0;

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < cur_b) {
                uint32_t aux_q4 = 0u;
                float dw = 0.0f;
                if (r_ok) {
                    int blk_off = mis + b * 17;
                    dw = e8m0_to_fp32_half(r_sm_b[blk_off]);
                    aux_q4 = read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                }
                uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                v2u w_lo = {w_lo0, w_lo1};
                v2u w_hi = {w_hi0, w_hi1};

                const uint32_t* xp0 = &sm_x[b][m_sub][0];
                v2u x0_lo = {xp0[i32 * 2],     xp0[i32 * 2 + 1]};
                v2u x0_hi = {xp0[8 + i32 * 2], xp0[8 + i32 * 2 + 1]};
                v4f s0 = __builtin_mxc_mma_16x16x16f16(x0_lo, w_lo, z0);
                s0     = __builtin_mxc_mma_16x16x16f16(x0_hi, w_hi, s0);
                acc0[0] = fmaf(dw, s0[0], acc0[0]);
                acc0[1] = fmaf(dw, s0[1], acc0[1]);
                acc0[2] = fmaf(dw, s0[2], acc0[2]);
                acc0[3] = fmaf(dw, s0[3], acc0[3]);

                if (has_m1) {
                    const uint32_t* xp1 = &sm_x[b][16 + m_sub][0];
                    v2u x1_lo = {xp1[i32 * 2],     xp1[i32 * 2 + 1]};
                    v2u x1_hi = {xp1[8 + i32 * 2], xp1[8 + i32 * 2 + 1]};
                    v4f s1 = __builtin_mxc_mma_16x16x16f16(x1_lo, w_lo, z0);
                    s1     = __builtin_mxc_mma_16x16x16f16(x1_hi, w_hi, s1);
                    acc1[0] = fmaf(dw, s1[0], acc1[0]);
                    acc1[1] = fmaf(dw, s1[1], acc1[1]);
                    acc1[2] = fmaf(dw, s1[2], acc1[2]);
                    acc1[3] = fmaf(dw, s1[3], acc1[3]);
                }
            }
        }
        __syncthreads();
    }

    int out_row = row_base + wave * 16 + m_sub;
    if (out_row < N) {
        int m0 = i32 * 4;
        if (m0 + 0 < m_count) s_dptr[m0 + 0][out_row] = acc0[0];
        if (m0 + 1 < m_count) s_dptr[m0 + 1][out_row] = acc0[1];
        if (m0 + 2 < m_count) s_dptr[m0 + 2][out_row] = acc0[2];
        if (m0 + 3 < m_count) s_dptr[m0 + 3][out_row] = acc0[3];
        if (has_m1) {
            int m1 = 16 + m0;
            if (m1 + 0 < m_count) s_dptr[m1 + 0][out_row] = acc1[0];
            if (m1 + 1 < m_count) s_dptr[m1 + 1][out_row] = acc1[1];
            if (m1 + 2 < m_count) s_dptr[m1 + 2][out_row] = acc1[2];
            if (m1 + 3 < m_count) s_dptr[m1 + 3][out_row] = acc1[3];
        }
    }
}

// Fused MXFP4 -> FP16 Matrix Core kernel: BM=64, BN=64 (4x weight & unpack reuse!)
static __global__ __launch_bounds__(256) void grouped_mxfp4_f16mma_bm64_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ num_tiles_ptr,
    float* __restrict__ dst_f32,
    int K, int N, int n_experts, int top_k, int n_in_ch
) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);
    constexpr int BM = 64;
    constexpr int BN = 64;

    const int tile_id = blockIdx.y;
    if (tile_id >= *num_tiles_ptr) return;

    const int eid      = tile_expert[tile_id];
    const int m_start  = tile_m_start[tile_id];
    const int m_count  = tile_m_count[tile_id];
    const int row_base = blockIdx.x * BN;
    const int tid      = threadIdx.x;
    const int nb       = K >> 5;
    const size_t nb01  = (size_t)nb * 17;
    const size_t nb02  = (size_t)N * nb01;

    if (eid < 0) {
        for (int idx = tid; idx < m_count * BN; idx += 256) {
            int m = idx >> 6, col = idx & 63;
            if (row_base + col < N) {
                int s = sorted_slots[m_start + m];
                dst_f32[(size_t)s * N + row_base + col] = 0.0f;
            }
        }
        return;
    }

    __shared__ const float* s_xptr[BM];
    __shared__ float*       s_dptr[BM];
    __shared__ uint4        sm_w_u4[BN][6];
    __shared__ uint8_t      sm_w_mis[BN];
    __shared__ uint32_t     sm_x[4][BM][17];

    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        int tok = s / top_k, slot = s - tok * top_k;
        s_xptr[tid] = x_f32 + ((size_t)tok * n_in_ch + (slot % n_in_ch)) * K;
        s_dptr[tid] = dst_f32 + (size_t)s * N;
    }
    if (m_count < BM) {
        int total_pad = 4 * (BM - m_count) * 16;
        for (int idx = tid; idx < total_pad; idx += 256) {
            int col = idx & 15;
            int bm = idx >> 4;
            int b_loc = bm & 3;
            int m_loc = m_count + (bm >> 2);
            sm_x[b_loc][m_loc][col] = 0u;
        }
    }
    __syncthreads();

    const int wave = tid >> 6, lane = tid & 63;
    const int m_sub = lane & 15, i32 = lane >> 4;
    v4f acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f acc2 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f acc3 = {0.0f, 0.0f, 0.0f, 0.0f};
    const v4f z0 = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool has_m1 = (m_count > 16);
    const bool has_m2 = (m_count > 32);
    const bool has_m3 = (m_count > 48);

    const uint8_t* w_end    = vx_bytes + (size_t)n_experts * nb02;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * nb02;
    const int w_r = tid >> 2, w_t = tid & 3;
    const int row_ld = row_base + w_r;
    const int total_f4 = m_count * 32;

    for (int kb = 0; kb < nb; kb += 4) {
        int cur_b = (nb - kb < 4) ? (nb - kb) : 4;
        if (row_ld < N) {
            const uint8_t* rp = w_expert + (size_t)row_ld * nb01 + (size_t)kb * 17;
            uintptr_t addr = (uintptr_t)rp;
            uint8_t mis = (uint8_t)(addr & 15u);
            if (w_t == 0) sm_w_mis[w_r] = mis;
            uintptr_t aligned_addr = addr & ~15ULL;
            if (aligned_addr + 96 <= (uintptr_t)w_end) {
                const uint4* src4 = reinterpret_cast<const uint4*>(aligned_addr);
                sm_w_u4[w_r][w_t] = src4[w_t];
                if (w_t < 2) sm_w_u4[w_r][4 + w_t] = src4[4 + w_t];
            } else {
                uint8_t* dst8 = reinterpret_cast<uint8_t*>(sm_w_u4[w_r]) + mis;
                int nbytes = cur_b * 17;
                for (int i = w_t; i < nbytes; i += 4) dst8[i] = rp[i];
            }
        }
        for (int idx = tid; idx < total_f4; idx += 256) {
            int f4_in_blk = idx & 7;
            int bm = idx >> 3;
            int b_loc = bm & 3;
            int m_loc = bm >> 2;
            if (b_loc < cur_b) {
                float4 xv = reinterpret_cast<const float4*>(s_xptr[m_loc] + (size_t)(kb + b_loc) * 32)[f4_in_blk];
                half2 h0 = __floats2half2_rn(xv.x, xv.y);
                half2 h1 = __floats2half2_rn(xv.z, xv.w);
                sm_x[b_loc][m_loc][f4_in_blk * 2]     = *reinterpret_cast<const uint32_t*>(&h0);
                sm_x[b_loc][m_loc][f4_in_blk * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            }
        }
        __syncthreads();

        int my_r = wave * 16 + m_sub;
        bool r_ok = (row_base + my_r < N);
        const uint8_t* r_sm_b = reinterpret_cast<const uint8_t*>(sm_w_u4[my_r]);
        const uint32_t* r_sm_32 = reinterpret_cast<const uint32_t*>(sm_w_u4[my_r]);
        int mis = r_ok ? (int)sm_w_mis[my_r] : 0;

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < cur_b) {
                uint32_t aux_q4 = 0u;
                float dw = 0.0f;
                if (r_ok) {
                    int blk_off = mis + b * 17;
                    dw = e8m0_to_fp32_half(r_sm_b[blk_off]);
                    aux_q4 = read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                }
                uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                v2u w_lo = {w_lo0, w_lo1};
                v2u w_hi = {w_hi0, w_hi1};

                const uint32_t* xp0 = &sm_x[b][m_sub][0];
                v2u x0_lo = {xp0[i32 * 2],     xp0[i32 * 2 + 1]};
                v2u x0_hi = {xp0[8 + i32 * 2], xp0[8 + i32 * 2 + 1]};
                v4f s0 = __builtin_mxc_mma_16x16x16f16(x0_lo, w_lo, z0);
                s0     = __builtin_mxc_mma_16x16x16f16(x0_hi, w_hi, s0);
                acc0[0] = fmaf(dw, s0[0], acc0[0]);
                acc0[1] = fmaf(dw, s0[1], acc0[1]);
                acc0[2] = fmaf(dw, s0[2], acc0[2]);
                acc0[3] = fmaf(dw, s0[3], acc0[3]);

                if (has_m1) {
                    const uint32_t* xp1 = &sm_x[b][16 + m_sub][0];
                    v2u x1_lo = {xp1[i32 * 2],     xp1[i32 * 2 + 1]};
                    v2u x1_hi = {xp1[8 + i32 * 2], xp1[8 + i32 * 2 + 1]};
                    v4f s1 = __builtin_mxc_mma_16x16x16f16(x1_lo, w_lo, z0);
                    s1     = __builtin_mxc_mma_16x16x16f16(x1_hi, w_hi, s1);
                    acc1[0] = fmaf(dw, s1[0], acc1[0]);
                    acc1[1] = fmaf(dw, s1[1], acc1[1]);
                    acc1[2] = fmaf(dw, s1[2], acc1[2]);
                    acc1[3] = fmaf(dw, s1[3], acc1[3]);
                }
                if (has_m2) {
                    const uint32_t* xp2 = &sm_x[b][32 + m_sub][0];
                    v2u x2_lo = {xp2[i32 * 2],     xp2[i32 * 2 + 1]};
                    v2u x2_hi = {xp2[8 + i32 * 2], xp2[8 + i32 * 2 + 1]};
                    v4f s2 = __builtin_mxc_mma_16x16x16f16(x2_lo, w_lo, z0);
                    s2     = __builtin_mxc_mma_16x16x16f16(x2_hi, w_hi, s2);
                    acc2[0] = fmaf(dw, s2[0], acc2[0]);
                    acc2[1] = fmaf(dw, s2[1], acc2[1]);
                    acc2[2] = fmaf(dw, s2[2], acc2[2]);
                    acc2[3] = fmaf(dw, s2[3], acc2[3]);
                }
                if (has_m3) {
                    const uint32_t* xp3 = &sm_x[b][48 + m_sub][0];
                    v2u x3_lo = {xp3[i32 * 2],     xp3[i32 * 2 + 1]};
                    v2u x3_hi = {xp3[8 + i32 * 2], xp3[8 + i32 * 2 + 1]};
                    v4f s3 = __builtin_mxc_mma_16x16x16f16(x3_lo, w_lo, z0);
                    s3     = __builtin_mxc_mma_16x16x16f16(x3_hi, w_hi, s3);
                    acc3[0] = fmaf(dw, s3[0], acc3[0]);
                    acc3[1] = fmaf(dw, s3[1], acc3[1]);
                    acc3[2] = fmaf(dw, s3[2], acc3[2]);
                    acc3[3] = fmaf(dw, s3[3], acc3[3]);
                }
            }
        }
        __syncthreads();
    }

    int out_row = row_base + wave * 16 + m_sub;
    if (out_row < N) {
        int m0 = i32 * 4;
        if (m0 + 0 < m_count) s_dptr[m0 + 0][out_row] = acc0[0];
        if (m0 + 1 < m_count) s_dptr[m0 + 1][out_row] = acc0[1];
        if (m0 + 2 < m_count) s_dptr[m0 + 2][out_row] = acc0[2];
        if (m0 + 3 < m_count) s_dptr[m0 + 3][out_row] = acc0[3];
        if (has_m1) {
            int m1 = 16 + m0;
            if (m1 + 0 < m_count) s_dptr[m1 + 0][out_row] = acc1[0];
            if (m1 + 1 < m_count) s_dptr[m1 + 1][out_row] = acc1[1];
            if (m1 + 2 < m_count) s_dptr[m1 + 2][out_row] = acc1[2];
            if (m1 + 3 < m_count) s_dptr[m1 + 3][out_row] = acc1[3];
        }
        if (has_m2) {
            int m2 = 32 + m0;
            if (m2 + 0 < m_count) s_dptr[m2 + 0][out_row] = acc2[0];
            if (m2 + 1 < m_count) s_dptr[m2 + 1][out_row] = acc2[1];
            if (m2 + 2 < m_count) s_dptr[m2 + 2][out_row] = acc2[2];
            if (m2 + 3 < m_count) s_dptr[m2 + 3][out_row] = acc2[3];
        }
        if (has_m3) {
            int m3 = 48 + m0;
            if (m3 + 0 < m_count) s_dptr[m3 + 0][out_row] = acc3[0];
            if (m3 + 1 < m_count) s_dptr[m3 + 1][out_row] = acc3[1];
            if (m3 + 2 < m_count) s_dptr[m3 + 2][out_row] = acc3[2];
            if (m3 + 3 < m_count) s_dptr[m3 + 3][out_row] = acc3[3];
        }
    }
}

void launch_mxfp4_moe_xcore(
    const void* vx_mxfp4, const float* x_f32, const int32_t* expert_ids, float* dst_f32,
    void* workspace, size_t workspace_bytes,
    int K, int N, int n_tokens, int top_k, int n_in_ch, int n_experts, cudaStream_t stream
) {
    if (n_tokens <= 0 || K <= 0 || N <= 0 || top_k <= 0) return;

    const int S = n_tokens * top_k;
    int BM = 16;
    if (S >= n_experts * 24) {
        BM = 64;
    } else if (S >= n_experts * 12) {
        BM = 32;
    }

    int max_tiles = (S / BM) + n_experts + 2;
    if (max_tiles > S) max_tiles = S;
    if (max_tiles < 1) max_tiles = 1;

    int32_t* ws_i = reinterpret_cast<int32_t*>(workspace);
    int32_t* sorted_slots  = ws_i;
    int32_t* tile_expert   = sorted_slots + S;
    int32_t* tile_m_start  = tile_expert + max_tiles;
    int32_t* tile_m_count  = tile_m_start + max_tiles;
    int32_t* num_tiles_ptr = tile_m_count + max_tiles;

    build_moe_worklist_kernel<<<1, 256, 0, stream>>>(
        expert_ids, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
        n_tokens, top_k, n_experts, BM
    );

    if (BM == 64) {
        grouped_mxfp4_f16mma_bm64_kernel<<<dim3((N + 63) / 64, max_tiles, 1), 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(vx_mxfp4), x_f32,
            sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, n_experts, top_k, n_in_ch
        );
    } else if (BM == 32) {
        grouped_mxfp4_f16mma_bm32_kernel<<<dim3((N + 63) / 64, max_tiles, 1), 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(vx_mxfp4), x_f32,
            sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, n_experts, top_k, n_in_ch
        );
    } else {
        grouped_mxfp4_f16mma_bm16_kernel<<<dim3((N + 63) / 64, max_tiles, 1), 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(vx_mxfp4), x_f32,
            sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, n_experts, top_k, n_in_ch
        );
    }
}
