#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include <type_traits>

#define QK_MXFP4 32
struct block_mxfp4_t { uint8_t e; uint8_t qs[16]; };
using block_mxfp4 = block_mxfp4_t;
struct block_q8_1_t { half2 ds; int8_t qs[32]; };
using block_q8_1 = block_q8_1_t;

static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32(uint8_t x) {
    uint32_t bits = (x == 0) ? 0x00400000u : ((uint32_t)x << 23);
    return __uint_as_float(bits);
}
static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    return __uint_as_float(bits);
}
static __device__ __forceinline__ int mxfp4_dp4a(int a, int b, int c) {
    return __mckl_sdot4(*reinterpret_cast<const char4*>(&a),
                        *reinterpret_cast<const char4*>(&b), c, false);
}
static __device__ __constant__ int8_t kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};
static __device__ __forceinline__ float xcore_w64_reduce_half(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
static __device__ __forceinline__ int2 get_int_from_table_16(const int & q4, const int8_t * table) {
    const uint32_t *values = (const uint32_t *)table;
    const uint32_t q_even = (uint32_t)q4;
    const uint32_t q_odd  = ((uint32_t)q4 >> 4);
    uint32_t v_even_low  = __builtin_mxc_byte_perm(values[1], values[0], q_even & 0x07070707u);
    uint32_t v_odd_low   = __builtin_mxc_byte_perm(values[1], values[0], q_odd  & 0x07070707u);
    uint32_t v_even_high = __builtin_mxc_byte_perm(values[3], values[2], q_even & 0x07070707u);
    uint32_t v_odd_high  = __builtin_mxc_byte_perm(values[3], values[2], q_odd  & 0x07070707u);
    uint32_t mask_even = 0x03020100u | ((q_even & 0x08080808u) >> 1);
    uint32_t res_x     = __builtin_mxc_byte_perm(v_even_high, v_even_low, mask_even);
    uint32_t mask_odd  = 0x03020100u | ((q_odd  & 0x08080808u) >> 1);
    uint32_t res_y     = __builtin_mxc_byte_perm(v_odd_high,  v_odd_low,  mask_odd);
    return make_int2((int)res_x, (int)res_y);
}

// Exact production quantize_q8_1 used before largek_ids in v4.2
static __global__ __launch_bounds__(256) void mxfp4_quantize_q8_1_kernel(
        const float* __restrict__ x, block_q8_1* __restrict__ vy, int K, int n_rows) {
    const int row = blockIdx.y;
    const int ib = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    if (row >= n_rows || ib >= nb) return;
    const float v = x[(size_t)row * K + ib * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);
    int8_t qi = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
    float s = (float)qi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    block_q8_1* out = vy + (size_t)row * nb + ib;
    out->qs[lane] = qi;
    if (lane == 0) out->ds = __floats2half2_rn(d, d * s);
}

static __global__ __launch_bounds__(256) void xcore_build_moe_worklist_kernel(
        const int32_t * __restrict__ expert_ids,
        int32_t * __restrict__ sorted_slots,
        int32_t * __restrict__ tile_expert,
        int32_t * __restrict__ tile_m_start,
        int32_t * __restrict__ tile_m_count,
        int32_t * __restrict__ num_tiles_out,
        int n_tokens, int top_k, int64_t ids_s1, int n_experts, int BM) {
    __shared__ int32_t s_counts[514];
    __shared__ int32_t s_offsets[514];
    __shared__ int32_t s_wave_cnt[4];
    __shared__ int32_t s_wave_tiles[4];

    const int tid = threadIdx.x;
    const int S   = n_tokens * top_k;
    const int n_buckets = n_experts + 1;

    for (int e = tid; e < n_buckets; e += 256) {
        s_counts[e] = 0;
    }
    __syncthreads();

    for (int s = tid; s < S; s += 256) {
        const int tok  = s / top_k;
        const int slot = s - tok * top_k;
        const int32_t eid = expert_ids[(int64_t) tok * ids_s1 + slot];
        const int bucket = (eid >= 0 && eid < n_experts) ? eid : n_experts;
        atomicAdd(&s_counts[bucket], 1);
    }
    __syncthreads();

    if (n_buckets <= 514) {
        const int e_start = tid * 2;
        const int e_end = (tid == 255) ? n_buckets : ((e_start + 2 < n_buckets) ? (e_start + 2) : n_buckets);
        int my_cnt = 0;
        int my_tiles = 0;
        for (int e = e_start; e < e_end; ++e) {
            const int cnt = s_counts[e];
            my_cnt += cnt;
            if (cnt > 0) my_tiles += (cnt + BM - 1) / BM;
        }

        const int lane = tid & 63;
        const int wave = tid >> 6;
        int scan_c = my_cnt;
        int scan_t = my_tiles;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            const int nc = __shfl_up_sync(0xffffffffffffffffULL, scan_c, d);
            const int nt = __shfl_up_sync(0xffffffffffffffffULL, scan_t, d);
            if (lane >= d) {
                scan_c += nc;
                scan_t += nt;
            }
        }
        if (lane == 63) {
            s_wave_cnt[wave]   = scan_c;
            s_wave_tiles[wave] = scan_t;
        }
        __syncthreads();

        int wave_c_off = 0, wave_t_off = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wave) {
                wave_c_off += s_wave_cnt[w];
                wave_t_off += s_wave_tiles[w];
            }
        }

        int base_c = wave_c_off + (scan_c - my_cnt);
        int base_t = wave_t_off + (scan_t - my_tiles);
        for (int e = e_start; e < e_end; ++e) {
            const int cnt = s_counts[e];
            s_offsets[e] = base_c;
            s_counts[e]  = 0;
            const int out_eid = (e < n_experts) ? e : -1;
            for (int m = 0; m < cnt; m += BM) {
                tile_expert[base_t]  = out_eid;
                tile_m_start[base_t] = base_c + m;
                tile_m_count[base_t] = (cnt - m < BM) ? (cnt - m) : BM;
                ++base_t;
            }
            base_c += cnt;
        }
        if (tid == 255) {
            *num_tiles_out = wave_t_off + scan_t;
        }
    } else {
        if (tid == 0) {
            int offset = 0;
            int n_tiles = 0;
            for (int e = 0; e < n_buckets; ++e) {
                const int cnt = s_counts[e];
                s_offsets[e] = offset;
                const int out_eid = (e < n_experts) ? e : -1;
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
    }
    __syncthreads();

    for (int s = tid; s < S; s += 256) {
        const int tok  = s / top_k;
        const int slot = s - tok * top_k;
        const int32_t eid = expert_ids[(int64_t) tok * ids_s1 + slot];
        const int bucket = (eid >= 0 && eid < n_experts) ? eid : n_experts;
        const int pos = atomicAdd(&s_counts[bucket], 1);
        sorted_slots[s_offsets[bucket] + pos] = s;
    }
}

static __device__ __forceinline__ uint32_t xcore_read_u32_unaligned_lds(const uint32_t * w32, int byte_off) {
    const int      widx = byte_off >> 2;
    const uint32_t sh   = (uint32_t) (byte_off & 3);
    const uint32_t lo   = w32[widx];
    const uint32_t hi   = w32[widx + 1];
    return __builtin_mxc_byte_perm(hi, lo, 0x03020100u + sh * 0x01010101u);
}

static __device__ __forceinline__ void xcore_unpack_mxfp4_to_f16x8(
        uint32_t q4, uint32_t & lo0, uint32_t & lo1, uint32_t & hi0, uint32_t & hi1) {
    constexpr uint32_t LUT_LO = 0x42403C00u;
    constexpr uint32_t LUT_HI = 0x4A484644u;
    const uint32_t q_even = q4;
    const uint32_t q_odd  = q4 >> 4;
    uint32_t hb_e = __builtin_mxc_byte_perm(LUT_HI, LUT_LO, q_even & 0x07070707u);
    hb_e |= (q_even & 0x08080808u) << 4;
    lo0 = __builtin_mxc_byte_perm(hb_e, 0u, 0x05000400u);
    lo1 = __builtin_mxc_byte_perm(hb_e, 0u, 0x07000600u);

    uint32_t hb_o = __builtin_mxc_byte_perm(LUT_HI, LUT_LO, q_odd & 0x07070707u);
    hb_o |= (q_odd & 0x08080808u) << 4;
    hi0 = __builtin_mxc_byte_perm(hb_o, 0u, 0x05000400u);
    hi1 = __builtin_mxc_byte_perm(hb_o, 0u, 0x07000600u);
}

template <typename src1_t>
static __device__ __forceinline__ void xcore_load_x4_to_h2x2(
        const src1_t * ptr, uint32_t & out_h0, uint32_t & out_h1) {
    float x0, x1, x2, x3;
    if constexpr (std::is_same_v<src1_t, float>) {
        if ((((uintptr_t) ptr) & 15u) == 0u) {
            const float4 xv = *reinterpret_cast<const float4 *>(ptr);
            x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
        } else {
            x0 = ptr[0]; x1 = ptr[1]; x2 = ptr[2]; x3 = ptr[3];
        }
    } else {
        x0 = float(ptr[0]);
        x1 = float(ptr[1]);
        x2 = float(ptr[2]);
        x3 = float(ptr[3]);
    }
    const half2 h0 = __floats2half2_rn(x0, x1);
    const half2 h1 = __floats2half2_rn(x2, x3);
    out_h0 = *reinterpret_cast<const uint32_t *>(&h0);
    out_h1 = *reinterpret_cast<const uint32_t *>(&h1);
}

// Zero-worklist CUDA-Graph-safe fused MXFP4 -> FP16 Matrix Core kernel for n_tokens = 1..8
template <typename src1_t>
static __global__ __launch_bounds__(256) void xcore_mxfp4_f16mma_direct_kernel(
        const uint8_t * __restrict__ vx_bytes,
        const src1_t * __restrict__ x_src1,
        const int32_t * __restrict__ expert_ids,
        float * __restrict__ dst_f32,
        int K, int N, int n_experts, int top_k, int n_in_ch,
        int64_t ids_s1, size_t nb01, size_t nb02,
        int64_t s11, int64_t s12, int64_t sd1, int64_t sd2) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);
    constexpr int BN = 64;

    const int slot     = blockIdx.y;
    const int tok      = blockIdx.z;
    const int eid      = expert_ids[(int64_t) tok * ids_s1 + slot];
    const int row_base = blockIdx.x * BN;
    const int tid      = threadIdx.x;

    if (eid < 0 || eid >= n_experts) {
        if (tid < BN && row_base + tid < N) {
            dst_f32[(int64_t) tok * sd2 + (int64_t) slot * sd1 + row_base + tid] = 0.0f;
        }
        return;
    }

    __shared__ uint4    sm_w_u4[BN][6];
    __shared__ uint8_t  sm_w_mis[BN];
    __shared__ uint32_t sm_x[4][16];

    const int nb             = K >> 5;
    const uint8_t * w_end    = vx_bytes + (size_t) n_experts * nb02;
    const uint8_t * w_expert = vx_bytes + (size_t) eid * nb02;
    const src1_t *  x_ptr    = x_src1 + (int64_t) tok * s12 + (int64_t) (slot % n_in_ch) * s11;

    const int w_r = tid >> 2, w_t = tid & 3;
    const int row_ld = row_base + w_r;
    const int wave = tid >> 6, lane = tid & 63;
    const int m_sub = lane & 15, i32 = lane >> 4;
    const int my_r = wave * 16 + m_sub;
    const bool r_ok = (row_base + my_r < N);

    {
        const int cur_b = (nb < 4) ? nb : 4;
        if (row_ld < N) {
            const uint8_t * rp = w_expert + (size_t) row_ld * nb01;
            const uintptr_t addr = (uintptr_t) rp;
            const uint8_t mis = (uint8_t) (addr & 15u);
            if (w_t == 0) sm_w_mis[w_r] = mis;
            const uintptr_t aligned_addr = addr & ~15ULL;
            if (aligned_addr + 96 <= (uintptr_t) w_end) {
                const uint4 * src4 = reinterpret_cast<const uint4 *>(aligned_addr);
                sm_w_u4[w_r][w_t] = src4[w_t];
                if (w_t < 2) sm_w_u4[w_r][4 + w_t] = src4[4 + w_t];
            } else {
                uint8_t * dst8 = reinterpret_cast<uint8_t *>(sm_w_u4[w_r]) + mis;
                const int nbytes = cur_b * 17;
                for (int i = w_t; i < nbytes; i += 4) dst8[i] = rp[i];
            }
        }
        if (tid < 32) {
            const int b_loc = tid >> 3;
            const int f4_in_blk = tid & 7;
            if (b_loc < cur_b) {
                uint32_t h0, h1;
                xcore_load_x4_to_h2x2(x_ptr + (size_t) b_loc * 32 + f4_in_blk * 4, h0, h1);
                sm_x[b_loc][f4_in_blk * 2]     = h0;
                sm_x[b_loc][f4_in_blk * 2 + 1] = h1;
            }
        }
        __syncthreads();
    }

    float acc0 = 0.0f;
    const v4f z0 = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t *  r_sm_b  = reinterpret_cast<const uint8_t *>(sm_w_u4[my_r]);
    const uint32_t * r_sm_32 = reinterpret_cast<const uint32_t *>(sm_w_u4[my_r]);

    for (int kb = 0; kb < nb; kb += 4) {
        const int cur_b = (nb - kb < 4) ? (nb - kb) : 4;
        const int next_kb = kb + 4;
        const bool has_next = (next_kb < nb);

        uint4 pw0 = make_uint4(0, 0, 0, 0);
        uint4 pw1 = make_uint4(0, 0, 0, 0);
        uint8_t next_mis = 0;
        bool next_u4_ok = false;

        if (has_next && row_ld < N) {
            const uint8_t * nrp = w_expert + (size_t) row_ld * nb01 + (size_t) next_kb * 17;
            const uintptr_t naddr = (uintptr_t) nrp;
            next_mis = (uint8_t) (naddr & 15u);
            const uintptr_t naligned = naddr & ~15ULL;
            if (naligned + 96 <= (uintptr_t) w_end) {
                next_u4_ok = true;
                const uint4 * nsrc4 = reinterpret_cast<const uint4 *>(naligned);
                pw0 = nsrc4[w_t];
                if (w_t < 2) pw1 = nsrc4[4 + w_t];
            }
        }
        asm volatile("" ::: "memory");

        const int mis = r_ok ? (int) sm_w_mis[my_r] : 0;
        if (cur_b == 4) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t aux_q4 = 0u;
                float dw = 0.0f;
                if (r_ok) {
                    const int blk_off = mis + b * 17;
                    dw = ggml_cuda_e8m0_to_fp32(r_sm_b[blk_off]) * 0.5f;
                    aux_q4 = xcore_read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                }
                uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                xcore_unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                v2u w_lo = {w_lo0, w_lo1};
                v2u w_hi = {w_hi0, w_hi1};
                v2u x_lo = {0u, 0u};
                v2u x_hi = {0u, 0u};
                if (m_sub == 0) {
                    x_lo = {sm_x[b][i32 * 2],     sm_x[b][i32 * 2 + 1]};
                    x_hi = {sm_x[b][8 + i32 * 2], sm_x[b][8 + i32 * 2 + 1]};
                }
                v4f s = __builtin_mxc_mma_16x16x16f16(x_lo, w_lo, z0);
                s     = __builtin_mxc_mma_16x16x16f16(x_hi, w_hi, s);
                acc0  = fmaf(dw, s[0], acc0);
            }
        } else {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < cur_b) {
                    uint32_t aux_q4 = 0u;
                    float dw = 0.0f;
                    if (r_ok) {
                        const int blk_off = mis + b * 17;
                        dw = ggml_cuda_e8m0_to_fp32(r_sm_b[blk_off]) * 0.5f;
                        aux_q4 = xcore_read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                    }
                    uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                    xcore_unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                    v2u w_lo = {w_lo0, w_lo1};
                    v2u w_hi = {w_hi0, w_hi1};
                    v2u x_lo = {0u, 0u};
                    v2u x_hi = {0u, 0u};
                    if (m_sub == 0) {
                        x_lo = {sm_x[b][i32 * 2],     sm_x[b][i32 * 2 + 1]};
                        x_hi = {sm_x[b][8 + i32 * 2], sm_x[b][8 + i32 * 2 + 1]};
                    }
                    v4f s = __builtin_mxc_mma_16x16x16f16(x_lo, w_lo, z0);
                    s     = __builtin_mxc_mma_16x16x16f16(x_hi, w_hi, s);
                    acc0  = fmaf(dw, s[0], acc0);
                }
            }
        }

        if (has_next) {
            __syncthreads();
            const int next_b = (nb - next_kb < 4) ? (nb - next_kb) : 4;
            if (row_ld < N) {
                if (w_t == 0) sm_w_mis[w_r] = next_mis;
                if (next_u4_ok) {
                    sm_w_u4[w_r][w_t] = pw0;
                    if (w_t < 2) sm_w_u4[w_r][4 + w_t] = pw1;
                } else {
                    const uint8_t * nrp = w_expert + (size_t) row_ld * nb01 + (size_t) next_kb * 17;
                    uint8_t * dst8 = reinterpret_cast<uint8_t *>(sm_w_u4[w_r]) + next_mis;
                    const int nbytes = next_b * 17;
                    for (int i = w_t; i < nbytes; i += 4) dst8[i] = nrp[i];
                }
            }
            if (tid < 32) {
                const int b_loc = tid >> 3;
                const int f4_in_blk = tid & 7;
                if (b_loc < next_b) {
                    uint32_t h0, h1;
                    xcore_load_x4_to_h2x2(x_ptr + (size_t) (next_kb + b_loc) * 32 + f4_in_blk * 4, h0, h1);
                    sm_x[b_loc][f4_in_blk * 2]     = h0;
                    sm_x[b_loc][f4_in_blk * 2 + 1] = h1;
                }
            }
            __syncthreads();
        }
    }

    const int out_row = row_base + my_r;
    if (i32 == 0 && out_row < N) {
        dst_f32[(int64_t) tok * sd2 + (int64_t) slot * sd1 + out_row] = acc0;
    }
}

// v4 tok1_preloadx for n_tokens == 1, K <= 768 (full sm_x preload, 8 warps/PEU)
template <typename src1_t>
static __global__ __launch_bounds__(256) void xcore_mxfp4_f16mma_tok1_preloadx_kernel(
        const uint8_t * __restrict__ vx_bytes,
        const src1_t * __restrict__ x_src1,
        const int32_t * __restrict__ expert_ids,
        float * __restrict__ dst_f32,
        int K, int N, int n_experts, int top_k, int n_in_ch,
        int64_t ids_s1, size_t nb01, size_t nb02,
        int64_t s11, int64_t sd1) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);
    constexpr int BN = 64;

    const int slot     = blockIdx.y;
    const int eid      = expert_ids[slot];
    const int row_base = blockIdx.x * BN;
    const int tid      = threadIdx.x;
    (void) ids_s1;
    (void) top_k;

    if (eid < 0 || eid >= n_experts) {
        if (tid < BN && row_base + tid < N) {
            dst_f32[(int64_t) slot * sd1 + row_base + tid] = 0.0f;
        }
        return;
    }

    __shared__ uint2    sm_w_u2[BN][13];
    __shared__ uint8_t  sm_w_mis[BN];
    __shared__ uint32_t sm_x[24][16];

    const int nb             = K >> 5;
    const uint8_t * w_end    = vx_bytes + (size_t) n_experts * nb02;
    const uint8_t * w_expert = vx_bytes + (size_t) eid * nb02;
    const src1_t *  x_ptr    = x_src1 + (int64_t) (slot % n_in_ch) * s11;

    if (tid < nb * 8) {
        const int b_loc     = tid >> 3;
        const int f4_in_blk = tid & 7;
        uint32_t h0, h1;
        xcore_load_x4_to_h2x2(x_ptr + (size_t) b_loc * 32 + f4_in_blk * 4, h0, h1);
        sm_x[b_loc][f4_in_blk * 2]     = h0;
        sm_x[b_loc][f4_in_blk * 2 + 1] = h1;
    }

    const int w_r = tid >> 2, w_t = tid & 3;
    const int row_ld = row_base + w_r;
    const int wave = tid >> 6, lane = tid & 63;
    const int m_sub = lane & 15, i32 = lane >> 4;
    const int my_r = wave * 16 + m_sub;
    const bool r_ok = (row_base + my_r < N);

    {
        const int cur_b = (nb < 4) ? nb : 4;
        if (row_ld < N) {
            const uint8_t * rp = w_expert + (size_t) row_ld * nb01;
            const uintptr_t addr = (uintptr_t) rp;
            const uint8_t mis = (uint8_t) (addr & 15u);
            if (w_t == 0) sm_w_mis[w_r] = mis;
            const uintptr_t aligned_addr = addr & ~15ULL;
            if (aligned_addr + 96 <= (uintptr_t) w_end) {
                const uint4 * src4 = reinterpret_cast<const uint4 *>(aligned_addr);
                const uint4 v0 = src4[w_t];
                sm_w_u2[w_r][w_t * 2]     = make_uint2(v0.x, v0.y);
                sm_w_u2[w_r][w_t * 2 + 1] = make_uint2(v0.z, v0.w);
                if (w_t < 2) {
                    const uint4 v1 = src4[4 + w_t];
                    sm_w_u2[w_r][8 + w_t * 2]     = make_uint2(v1.x, v1.y);
                    sm_w_u2[w_r][8 + w_t * 2 + 1] = make_uint2(v1.z, v1.w);
                }
            } else {
                uint8_t * dst8 = reinterpret_cast<uint8_t *>(sm_w_u2[w_r]) + mis;
                const int nbytes = cur_b * 17;
                for (int i = w_t; i < nbytes; i += 4) dst8[i] = rp[i];
            }
        }
        __syncthreads();
    }

    float acc0 = 0.0f;
    const v4f z0 = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t *  r_sm_b  = reinterpret_cast<const uint8_t *>(sm_w_u2[my_r]);
    const uint32_t * r_sm_32 = reinterpret_cast<const uint32_t *>(sm_w_u2[my_r]);

    for (int kb = 0; kb < nb; kb += 4) {
        const int cur_b = (nb - kb < 4) ? (nb - kb) : 4;
        const int next_kb = kb + 4;
        const bool has_next = (next_kb < nb);

        uint4 pw0 = make_uint4(0, 0, 0, 0);
        uint4 pw1 = make_uint4(0, 0, 0, 0);
        uint8_t next_mis = 0;
        bool next_u4_ok = false;

        if (has_next && row_ld < N) {
            const uint8_t * nrp = w_expert + (size_t) row_ld * nb01 + (size_t) next_kb * 17;
            const uintptr_t naddr = (uintptr_t) nrp;
            next_mis = (uint8_t) (naddr & 15u);
            const uintptr_t naligned = naddr & ~15ULL;
            if (naligned + 96 <= (uintptr_t) w_end) {
                next_u4_ok = true;
                const uint4 * nsrc4 = reinterpret_cast<const uint4 *>(naligned);
                pw0 = nsrc4[w_t];
                if (w_t < 2) pw1 = nsrc4[4 + w_t];
            }
        }
        asm volatile("" ::: "memory");

        const int mis = r_ok ? (int) sm_w_mis[my_r] : 0;
        if (cur_b == 4) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t aux_q4 = 0u;
                float dw = 0.0f;
                if (r_ok) {
                    const int blk_off = mis + b * 17;
                    dw = ggml_cuda_e8m0_to_fp32(r_sm_b[blk_off]) * 0.5f;
                    aux_q4 = xcore_read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                }
                uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                xcore_unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                v2u w_lo = {w_lo0, w_lo1};
                v2u w_hi = {w_hi0, w_hi1};
                v2u x_lo = {0u, 0u};
                v2u x_hi = {0u, 0u};
                if (m_sub == 0) {
                    x_lo = {sm_x[kb + b][i32 * 2],     sm_x[kb + b][i32 * 2 + 1]};
                    x_hi = {sm_x[kb + b][8 + i32 * 2], sm_x[kb + b][8 + i32 * 2 + 1]};
                }
                v4f s = __builtin_mxc_mma_16x16x16f16(x_lo, w_lo, z0);
                s     = __builtin_mxc_mma_16x16x16f16(x_hi, w_hi, s);
                acc0  = fmaf(dw, s[0], acc0);
            }
        } else {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < cur_b) {
                    uint32_t aux_q4 = 0u;
                    float dw = 0.0f;
                    if (r_ok) {
                        const int blk_off = mis + b * 17;
                        dw = ggml_cuda_e8m0_to_fp32(r_sm_b[blk_off]) * 0.5f;
                        aux_q4 = xcore_read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                    }
                    uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                    xcore_unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                    v2u w_lo = {w_lo0, w_lo1};
                    v2u w_hi = {w_hi0, w_hi1};
                    v2u x_lo = {0u, 0u};
                    v2u x_hi = {0u, 0u};
                    if (m_sub == 0) {
                        x_lo = {sm_x[kb + b][i32 * 2],     sm_x[kb + b][i32 * 2 + 1]};
                        x_hi = {sm_x[kb + b][8 + i32 * 2], sm_x[kb + b][8 + i32 * 2 + 1]};
                    }
                    v4f s = __builtin_mxc_mma_16x16x16f16(x_lo, w_lo, z0);
                    s     = __builtin_mxc_mma_16x16x16f16(x_hi, w_hi, s);
                    acc0  = fmaf(dw, s[0], acc0);
                }
            }
        }

        if (has_next) {
            __syncthreads();
            const int next_b = (nb - next_kb < 4) ? (nb - next_kb) : 4;
            if (row_ld < N) {
                if (w_t == 0) sm_w_mis[w_r] = next_mis;
                if (next_u4_ok) {
                    sm_w_u2[w_r][w_t * 2]     = make_uint2(pw0.x, pw0.y);
                    sm_w_u2[w_r][w_t * 2 + 1] = make_uint2(pw0.z, pw0.w);
                    if (w_t < 2) {
                        sm_w_u2[w_r][8 + w_t * 2]     = make_uint2(pw1.x, pw1.y);
                        sm_w_u2[w_r][8 + w_t * 2 + 1] = make_uint2(pw1.z, pw1.w);
                    }
                } else {
                    const uint8_t * nrp = w_expert + (size_t) row_ld * nb01 + (size_t) next_kb * 17;
                    uint8_t * dst8 = reinterpret_cast<uint8_t *>(sm_w_u2[w_r]) + next_mis;
                    const int nbytes = next_b * 17;
                    for (int i = w_t; i < nbytes; i += 4) dst8[i] = nrp[i];
                }
            }
            __syncthreads();
        }
    }

    const int out_row = row_base + my_r;
    if (i32 == 0 && out_row < N) {
        dst_f32[(int64_t) slot * sd1 + out_row] = acc0;
    }
}

// Sparse MoE (S <= n_experts): BM=4, BN=64 FP16 MMA (< 8 KiB WSM -> 8 warps/PEU)
template <typename src1_t>
static __global__ __launch_bounds__(256) void xcore_grouped_mxfp4_f16mma_bm4_kernel(
        const uint8_t * __restrict__ vx_bytes,
        const src1_t * __restrict__ x_src1,
        const int32_t * __restrict__ sorted_slots,
        const int32_t * __restrict__ tile_expert,
        const int32_t * __restrict__ tile_m_start,
        const int32_t * __restrict__ tile_m_count,
        const int32_t * __restrict__ num_tiles_ptr,
        float * __restrict__ dst_f32,
        int K, int N, int n_experts, int top_k, int n_in_ch,
        size_t nb01, size_t nb02, int64_t s11, int64_t s12, int64_t sd1, int64_t sd2) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);
    constexpr int BM = 4;
    constexpr int BN = 64;

    const int tile_id = blockIdx.y;
    if (tile_id >= *num_tiles_ptr) return;

    const int eid      = tile_expert[tile_id];
    const int m_start  = tile_m_start[tile_id];
    const int m_count  = tile_m_count[tile_id];
    const int row_base = blockIdx.x * BN;
    const int tid      = threadIdx.x;
    const int nb       = K >> 5;

    if (eid < 0) {
        for (int idx = tid; idx < m_count * BN; idx += 256) {
            const int m = idx >> 6, col = idx & 63;
            if (row_base + col < N) {
                const int s    = sorted_slots[m_start + m];
                const int tok  = s / top_k;
                const int slot = s - tok * top_k;
                dst_f32[(int64_t) tok * sd2 + (int64_t) slot * sd1 + row_base + col] = 0.0f;
            }
        }
        return;
    }

    __shared__ const src1_t * s_xptr[BM];
    __shared__ float *        s_dptr[BM];
    __shared__ uint2          sm_w_u2[BN][13];
    __shared__ uint8_t        sm_w_mis[BN];
    __shared__ uint32_t       sm_x[4][BM][17];

    if (tid < m_count) {
        const int s    = sorted_slots[m_start + tid];
        const int tok  = s / top_k;
        const int slot = s - tok * top_k;
        s_xptr[tid] = x_src1  + (int64_t) tok * s12 + (int64_t) (slot % n_in_ch) * s11;
        s_dptr[tid] = dst_f32 + (int64_t) tok * sd2 + (int64_t) slot * sd1;
    }
    __syncthreads();

    const int wave = tid >> 6, lane = tid & 63;
    const int m_sub = lane & 15, i32 = lane >> 4;
    const int my_r = wave * 16 + m_sub;
    const bool r_ok = (row_base + my_r < N);
    const bool m_ok = (m_sub < m_count);

    const uint8_t * w_end    = vx_bytes + (size_t) n_experts * nb02;
    const uint8_t * w_expert = vx_bytes + (size_t) eid * nb02;
    const int w_r = tid >> 2, w_t = tid & 3;
    const int row_ld = row_base + w_r;
    const int total_f4 = m_count * 32;

    {
        const int cur_b = (nb < 4) ? nb : 4;
        if (row_ld < N) {
            const uint8_t * rp = w_expert + (size_t) row_ld * nb01;
            const uintptr_t addr = (uintptr_t) rp;
            const uint8_t mis = (uint8_t) (addr & 15u);
            if (w_t == 0) sm_w_mis[w_r] = mis;
            const uintptr_t aligned_addr = addr & ~15ULL;
            if (aligned_addr + 96 <= (uintptr_t) w_end) {
                const uint4 * src4 = reinterpret_cast<const uint4 *>(aligned_addr);
                const uint4 v0 = src4[w_t];
                sm_w_u2[w_r][w_t * 2]     = make_uint2(v0.x, v0.y);
                sm_w_u2[w_r][w_t * 2 + 1] = make_uint2(v0.z, v0.w);
                if (w_t < 2) {
                    const uint4 v1 = src4[4 + w_t];
                    sm_w_u2[w_r][8 + w_t * 2]     = make_uint2(v1.x, v1.y);
                    sm_w_u2[w_r][8 + w_t * 2 + 1] = make_uint2(v1.z, v1.w);
                }
            } else {
                uint8_t * dst8 = reinterpret_cast<uint8_t *>(sm_w_u2[w_r]) + mis;
                const int nbytes = cur_b * 17;
                for (int i = w_t; i < nbytes; i += 4) dst8[i] = rp[i];
            }
        }
        if (tid < total_f4) {
            const int f4_in_blk = tid & 7;
            const int bm        = tid >> 3;
            const int b_loc     = bm & 3;
            const int m_loc     = bm >> 2;
            if (b_loc < cur_b) {
                uint32_t h0, h1;
                xcore_load_x4_to_h2x2(s_xptr[m_loc] + (size_t) b_loc * 32 + f4_in_blk * 4, h0, h1);
                sm_x[b_loc][m_loc][f4_in_blk * 2]     = h0;
                sm_x[b_loc][m_loc][f4_in_blk * 2 + 1] = h1;
            }
        }
        __syncthreads();
    }

    v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const v4f z0 = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t *  r_sm_b  = reinterpret_cast<const uint8_t *>(sm_w_u2[my_r]);
    const uint32_t * r_sm_32 = reinterpret_cast<const uint32_t *>(sm_w_u2[my_r]);

    for (int kb = 0; kb < nb; kb += 4) {
        const int cur_b = (nb - kb < 4) ? (nb - kb) : 4;
        const int next_kb = kb + 4;
        const bool has_next = (next_kb < nb);

        uint4 pw0 = make_uint4(0, 0, 0, 0);
        uint4 pw1 = make_uint4(0, 0, 0, 0);
        uint8_t next_mis = 0;
        bool next_u4_ok = false;

        if (has_next && row_ld < N) {
            const uint8_t * nrp = w_expert + (size_t) row_ld * nb01 + (size_t) next_kb * 17;
            const uintptr_t naddr = (uintptr_t) nrp;
            next_mis = (uint8_t) (naddr & 15u);
            const uintptr_t naligned = naddr & ~15ULL;
            if (naligned + 96 <= (uintptr_t) w_end) {
                next_u4_ok = true;
                const uint4 * nsrc4 = reinterpret_cast<const uint4 *>(naligned);
                pw0 = nsrc4[w_t];
                if (w_t < 2) pw1 = nsrc4[4 + w_t];
            }
        }
        asm volatile("" ::: "memory");

        const int mis = r_ok ? (int) sm_w_mis[my_r] : 0;
        if (cur_b == 4) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t aux_q4 = 0u;
                float dw = 0.0f;
                if (r_ok) {
                    const int blk_off = mis + b * 17;
                    dw = ggml_cuda_e8m0_to_fp32(r_sm_b[blk_off]) * 0.5f;
                    aux_q4 = xcore_read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                }
                uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                xcore_unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                v2u w_lo = {w_lo0, w_lo1};
                v2u w_hi = {w_hi0, w_hi1};

                v2u x_lo = {0u, 0u};
                v2u x_hi = {0u, 0u};
                if (m_ok) {
                    const uint32_t * xp = &sm_x[b][m_sub][0];
                    x_lo = {xp[i32 * 2],     xp[i32 * 2 + 1]};
                    x_hi = {xp[8 + i32 * 2], xp[8 + i32 * 2 + 1]};
                }
                v4f s = __builtin_mxc_mma_16x16x16f16(x_lo, w_lo, z0);
                s     = __builtin_mxc_mma_16x16x16f16(x_hi, w_hi, s);
                acc[0] = fmaf(dw, s[0], acc[0]);
                acc[1] = fmaf(dw, s[1], acc[1]);
                acc[2] = fmaf(dw, s[2], acc[2]);
                acc[3] = fmaf(dw, s[3], acc[3]);
            }
        } else {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < cur_b) {
                    uint32_t aux_q4 = 0u;
                    float dw = 0.0f;
                    if (r_ok) {
                        const int blk_off = mis + b * 17;
                        dw = ggml_cuda_e8m0_to_fp32(r_sm_b[blk_off]) * 0.5f;
                        aux_q4 = xcore_read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                    }
                    uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                    xcore_unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                    v2u w_lo = {w_lo0, w_lo1};
                    v2u w_hi = {w_hi0, w_hi1};

                    v2u x_lo = {0u, 0u};
                    v2u x_hi = {0u, 0u};
                    if (m_ok) {
                        const uint32_t * xp = &sm_x[b][m_sub][0];
                        x_lo = {xp[i32 * 2],     xp[i32 * 2 + 1]};
                        x_hi = {xp[8 + i32 * 2], xp[8 + i32 * 2 + 1]};
                    }
                    v4f s = __builtin_mxc_mma_16x16x16f16(x_lo, w_lo, z0);
                    s     = __builtin_mxc_mma_16x16x16f16(x_hi, w_hi, s);
                    acc[0] = fmaf(dw, s[0], acc[0]);
                    acc[1] = fmaf(dw, s[1], acc[1]);
                    acc[2] = fmaf(dw, s[2], acc[2]);
                    acc[3] = fmaf(dw, s[3], acc[3]);
                }
            }
        }

        if (has_next) {
            __syncthreads();
            const int next_b = (nb - next_kb < 4) ? (nb - next_kb) : 4;
            if (row_ld < N) {
                if (w_t == 0) sm_w_mis[w_r] = next_mis;
                if (next_u4_ok) {
                    sm_w_u2[w_r][w_t * 2]     = make_uint2(pw0.x, pw0.y);
                    sm_w_u2[w_r][w_t * 2 + 1] = make_uint2(pw0.z, pw0.w);
                    if (w_t < 2) {
                        sm_w_u2[w_r][8 + w_t * 2]     = make_uint2(pw1.x, pw1.y);
                        sm_w_u2[w_r][8 + w_t * 2 + 1] = make_uint2(pw1.z, pw1.w);
                    }
                } else {
                    const uint8_t * nrp = w_expert + (size_t) row_ld * nb01 + (size_t) next_kb * 17;
                    uint8_t * dst8 = reinterpret_cast<uint8_t *>(sm_w_u2[w_r]) + next_mis;
                    const int nbytes = next_b * 17;
                    for (int i = w_t; i < nbytes; i += 4) dst8[i] = nrp[i];
                }
            }
            if (tid < total_f4) {
                const int f4_in_blk = tid & 7;
                const int bm        = tid >> 3;
                const int b_loc     = bm & 3;
                const int m_loc     = bm >> 2;
                if (b_loc < next_b) {
                    uint32_t h0, h1;
                    xcore_load_x4_to_h2x2(s_xptr[m_loc] + (size_t) (next_kb + b_loc) * 32 + f4_in_blk * 4, h0, h1);
                    sm_x[b_loc][m_loc][f4_in_blk * 2]     = h0;
                    sm_x[b_loc][m_loc][f4_in_blk * 2 + 1] = h1;
                }
            }
            __syncthreads();
        }
    }

    const int out_row = row_base + my_r;
    if (i32 == 0 && out_row < N) {
        if (0 < m_count) s_dptr[0][out_row] = acc[0];
        if (1 < m_count) s_dptr[1][out_row] = acc[1];
        if (2 < m_count) s_dptr[2][out_row] = acc[2];
        if (3 < m_count) s_dptr[3][out_row] = acc[3];
    }
}

// Reg-trimmed (s0003 bm16_kb4) Fused MXFP4 -> FP16 Matrix Core Grouped MoE kernel: BM=16, BN=64
template <typename src1_t>
static __global__ __launch_bounds__(256) void xcore_grouped_mxfp4_f16mma_bm16_kernel(
        const uint8_t * __restrict__ vx_bytes,
        const src1_t * __restrict__ x_src1,
        const int32_t * __restrict__ sorted_slots,
        const int32_t * __restrict__ tile_expert,
        const int32_t * __restrict__ tile_m_start,
        const int32_t * __restrict__ tile_m_count,
        const int32_t * __restrict__ num_tiles_ptr,
        float * __restrict__ dst_f32,
        int K, int N, int n_experts, int top_k, int n_in_ch,
        size_t nb01, size_t nb02, int64_t s11, int64_t s12, int64_t sd1, int64_t sd2) {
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

    if (eid < 0) {
        for (int idx = tid; idx < m_count * BN; idx += 256) {
            const int m = idx >> 6, col = idx & 63;
            if (row_base + col < N) {
                const int s    = sorted_slots[m_start + m];
                const int tok  = s / top_k;
                const int slot = s - tok * top_k;
                dst_f32[(int64_t) tok * sd2 + (int64_t) slot * sd1 + row_base + col] = 0.0f;
            }
        }
        return;
    }

    __shared__ const src1_t * s_xptr[BM];
    __shared__ float *        s_dptr[BM];
    __shared__ uint4          sm_w_u4[BN][6];
    __shared__ uint8_t        sm_w_mis[BN];
    __shared__ uint32_t       sm_x[4][BM][17];

    if (tid < m_count) {
        const int s    = sorted_slots[m_start + tid];
        const int tok  = s / top_k;
        const int slot = s - tok * top_k;
        s_xptr[tid] = x_src1  + (int64_t) tok * s12 + (int64_t) (slot % n_in_ch) * s11;
        s_dptr[tid] = dst_f32 + (int64_t) tok * sd2 + (int64_t) slot * sd1;
    }
    __syncthreads();

    const int wave = tid >> 6, lane = tid & 63;
    const int m_sub = lane & 15, i32 = lane >> 4;
    const int my_r = wave * 16 + m_sub;
    const bool r_ok = (row_base + my_r < N);
    const bool m_ok = (m_sub < m_count);

    const uint8_t * w_end    = vx_bytes + (size_t) n_experts * nb02;
    const uint8_t * w_expert = vx_bytes + (size_t) eid * nb02;
    const int w_r = tid >> 2, w_t = tid & 3;
    const int row_ld = row_base + w_r;
    const int total_f4 = m_count * 32;

    v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const v4f z0 = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb = 0; kb < nb; kb += 4) {
        const int cur_b = (nb - kb < 4) ? (nb - kb) : 4;
        if (row_ld < N) {
            const uint8_t * rp = w_expert + (size_t) row_ld * nb01 + (size_t) kb * 17;
            const uintptr_t addr = (uintptr_t) rp;
            const uint8_t mis = (uint8_t) (addr & 15u);
            if (w_t == 0) sm_w_mis[w_r] = mis;
            const uintptr_t aligned_addr = addr & ~15ULL;
            if (aligned_addr + 96 <= (uintptr_t) w_end) {
                const uint4 * src4 = reinterpret_cast<const uint4 *>(aligned_addr);
                sm_w_u4[w_r][w_t] = src4[w_t];
                if (w_t < 2) sm_w_u4[w_r][4 + w_t] = src4[4 + w_t];
            } else {
                uint8_t * dst8 = reinterpret_cast<uint8_t *>(sm_w_u4[w_r]) + mis;
                const int nbytes = cur_b * 17;
                for (int i = w_t; i < nbytes; i += 4) dst8[i] = rp[i];
            }
        }
        for (int idx = tid; idx < total_f4; idx += 256) {
            const int f4_in_blk = idx & 7;
            const int bm        = idx >> 3;
            const int b_loc     = bm & 3;
            const int m_loc     = bm >> 2;
            if (b_loc < cur_b) {
                uint32_t h0, h1;
                xcore_load_x4_to_h2x2(s_xptr[m_loc] + (size_t) (kb + b_loc) * 32 + f4_in_blk * 4, h0, h1);
                sm_x[b_loc][m_loc][f4_in_blk * 2]     = h0;
                sm_x[b_loc][m_loc][f4_in_blk * 2 + 1] = h1;
            }
        }
        __syncthreads();

        const int mis = r_ok ? (int) sm_w_mis[my_r] : 0;
        const uint8_t *  r_sm_b  = reinterpret_cast<const uint8_t *>(sm_w_u4[my_r]);
        const uint32_t * r_sm_32 = reinterpret_cast<const uint32_t *>(sm_w_u4[my_r]);

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < cur_b) {
                uint32_t aux_q4 = 0u;
                float dw = 0.0f;
                if (r_ok) {
                    const int blk_off = mis + b * 17;
                    dw = ggml_cuda_e8m0_to_fp32(r_sm_b[blk_off]) * 0.5f;
                    aux_q4 = xcore_read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                }
                uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                xcore_unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                v2u w_lo = {w_lo0, w_lo1};
                v2u w_hi = {w_hi0, w_hi1};

                v2u x_lo = {0u, 0u};
                v2u x_hi = {0u, 0u};
                if (m_ok) {
                    const uint32_t * xp = &sm_x[b][m_sub][0];
                    x_lo = {xp[i32 * 2],     xp[i32 * 2 + 1]};
                    x_hi = {xp[8 + i32 * 2], xp[8 + i32 * 2 + 1]};
                }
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

    const int out_row = row_base + my_r;
    if (out_row < N) {
        const int m0 = i32 * 4;
        if (m0 + 0 < m_count) s_dptr[m0 + 0][out_row] = acc[0];
        if (m0 + 1 < m_count) s_dptr[m0 + 1][out_row] = acc[1];
        if (m0 + 2 < m_count) s_dptr[m0 + 2][out_row] = acc[2];
        if (m0 + 3 < m_count) s_dptr[m0 + 3][out_row] = acc[3];
    }
}

// Software-pipelined (v5) Fused MXFP4 -> FP16 Matrix Core Grouped MoE kernel: BM=64, BN=64, bank-free sm_w_u2[64][13]
template <typename src1_t>
static __global__ __launch_bounds__(256) void xcore_grouped_mxfp4_f16mma_bm64_kernel(
        const uint8_t * __restrict__ vx_bytes,
        const src1_t * __restrict__ x_src1,
        const int32_t * __restrict__ sorted_slots,
        const int32_t * __restrict__ tile_expert,
        const int32_t * __restrict__ tile_m_start,
        const int32_t * __restrict__ tile_m_count,
        const int32_t * __restrict__ num_tiles_ptr,
        float * __restrict__ dst_f32,
        int K, int N, int n_experts, int top_k, int n_in_ch,
        size_t nb01, size_t nb02, int64_t s11, int64_t s12, int64_t sd1, int64_t sd2) {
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

    if (eid < 0) {
        for (int idx = tid; idx < m_count * BN; idx += 256) {
            const int m = idx >> 6, col = idx & 63;
            if (row_base + col < N) {
                const int s    = sorted_slots[m_start + m];
                const int tok  = s / top_k;
                const int slot = s - tok * top_k;
                dst_f32[(int64_t) tok * sd2 + (int64_t) slot * sd1 + row_base + col] = 0.0f;
            }
        }
        return;
    }

    __shared__ const src1_t * s_xptr[BM];
    __shared__ float *        s_dptr[BM];
    __shared__ uint2          sm_w_u2[BN][13];
    __shared__ uint8_t        sm_w_mis[BN];
    __shared__ uint32_t       sm_x[4][BM][17];

    if (tid < m_count) {
        const int s    = sorted_slots[m_start + tid];
        const int tok  = s / top_k;
        const int slot = s - tok * top_k;
        s_xptr[tid] = x_src1  + (int64_t) tok * s12 + (int64_t) (slot % n_in_ch) * s11;
        s_dptr[tid] = dst_f32 + (int64_t) tok * sd2 + (int64_t) slot * sd1;
    }
    const int m_pad_end = (m_count + 15) & ~15;
    if (m_count < m_pad_end) {
        const int total_pad = 4 * (m_pad_end - m_count) * 16;
        for (int idx = tid; idx < total_pad; idx += 256) {
            const int col   = idx & 15;
            const int bm    = idx >> 4;
            const int b_loc = bm & 3;
            const int m_loc = m_count + (bm >> 2);
            sm_x[b_loc][m_loc][col] = 0u;
        }
    }
    __syncthreads();

    const int wave = tid >> 6, lane = tid & 63;
    const int m_sub = lane & 15, i32 = lane >> 4;
    const int my_r = wave * 16 + m_sub;
    const bool r_ok = (row_base + my_r < N);
    const bool has_m1 = (m_count > 16);
    const bool has_m2 = (m_count > 32);
    const bool has_m3 = (m_count > 48);

    const uint8_t * w_end    = vx_bytes + (size_t) n_experts * nb02;
    const uint8_t * w_expert = vx_bytes + (size_t) eid * nb02;
    const int w_r = tid >> 2, w_t = tid & 3;
    const int row_ld = row_base + w_r;
    const int total_f4 = m_count * 32;

    {
        const int cur_b = (nb < 4) ? nb : 4;
        if (row_ld < N) {
            const uint8_t * rp = w_expert + (size_t) row_ld * nb01;
            const uintptr_t addr = (uintptr_t) rp;
            const uint8_t mis = (uint8_t) (addr & 15u);
            if (w_t == 0) sm_w_mis[w_r] = mis;
            const uintptr_t aligned_addr = addr & ~15ULL;
            if (aligned_addr + 96 <= (uintptr_t) w_end) {
                const uint4 * src4 = reinterpret_cast<const uint4 *>(aligned_addr);
                const uint4 v0 = src4[w_t];
                sm_w_u2[w_r][w_t * 2]     = make_uint2(v0.x, v0.y);
                sm_w_u2[w_r][w_t * 2 + 1] = make_uint2(v0.z, v0.w);
                if (w_t < 2) {
                    const uint4 v1 = src4[4 + w_t];
                    sm_w_u2[w_r][8 + w_t * 2]     = make_uint2(v1.x, v1.y);
                    sm_w_u2[w_r][8 + w_t * 2 + 1] = make_uint2(v1.z, v1.w);
                }
            } else {
                uint8_t * dst8 = reinterpret_cast<uint8_t *>(sm_w_u2[w_r]) + mis;
                const int nbytes = cur_b * 17;
                for (int i = w_t; i < nbytes; i += 4) dst8[i] = rp[i];
            }
        }
        for (int idx = tid; idx < total_f4; idx += 256) {
            const int f4_in_blk = idx & 7;
            const int bm        = idx >> 3;
            const int b_loc     = bm & 3;
            const int m_loc     = bm >> 2;
            if (b_loc < cur_b) {
                uint32_t h0, h1;
                xcore_load_x4_to_h2x2(s_xptr[m_loc] + (size_t) b_loc * 32 + f4_in_blk * 4, h0, h1);
                sm_x[b_loc][m_loc][f4_in_blk * 2]     = h0;
                sm_x[b_loc][m_loc][f4_in_blk * 2 + 1] = h1;
            }
        }
        __syncthreads();
    }

    v4f acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f acc2 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f acc3 = {0.0f, 0.0f, 0.0f, 0.0f};
    const v4f z0 = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t *  r_sm_b  = reinterpret_cast<const uint8_t *>(sm_w_u2[my_r]);
    const uint32_t * r_sm_32 = reinterpret_cast<const uint32_t *>(sm_w_u2[my_r]);

    for (int kb = 0; kb < nb; kb += 4) {
        const int cur_b = (nb - kb < 4) ? (nb - kb) : 4;
        const int next_kb = kb + 4;
        const bool has_next = (next_kb < nb);

        uint4 pw0 = make_uint4(0, 0, 0, 0);
        uint4 pw1 = make_uint4(0, 0, 0, 0);
        uint8_t next_mis = 0;
        bool next_u4_ok = false;

        if (has_next && row_ld < N) {
            const uint8_t * nrp = w_expert + (size_t) row_ld * nb01 + (size_t) next_kb * 17;
            const uintptr_t naddr = (uintptr_t) nrp;
            next_mis = (uint8_t) (naddr & 15u);
            const uintptr_t naligned = naddr & ~15ULL;
            if (naligned + 96 <= (uintptr_t) w_end) {
                next_u4_ok = true;
                const uint4 * nsrc4 = reinterpret_cast<const uint4 *>(naligned);
                pw0 = nsrc4[w_t];
                if (w_t < 2) pw1 = nsrc4[4 + w_t];
            }
        }
        asm volatile("" ::: "memory");

        const int mis = r_ok ? (int) sm_w_mis[my_r] : 0;
        if (cur_b == 4) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t aux_q4 = 0u;
                float dw = 0.0f;
                if (r_ok) {
                    const int blk_off = mis + b * 17;
                    dw = ggml_cuda_e8m0_to_fp32(r_sm_b[blk_off]) * 0.5f;
                    aux_q4 = xcore_read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                }
                uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                xcore_unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                v2u w_lo = {w_lo0, w_lo1};
                v2u w_hi = {w_hi0, w_hi1};

                const uint32_t * xp0 = &sm_x[b][m_sub][0];
                v2u x0_lo = {xp0[i32 * 2],     xp0[i32 * 2 + 1]};
                v2u x0_hi = {xp0[8 + i32 * 2], xp0[8 + i32 * 2 + 1]};
                v4f s0 = __builtin_mxc_mma_16x16x16f16(x0_lo, w_lo, z0);
                s0     = __builtin_mxc_mma_16x16x16f16(x0_hi, w_hi, s0);
                acc0[0] = fmaf(dw, s0[0], acc0[0]);
                acc0[1] = fmaf(dw, s0[1], acc0[1]);
                acc0[2] = fmaf(dw, s0[2], acc0[2]);
                acc0[3] = fmaf(dw, s0[3], acc0[3]);

                if (has_m1) {
                    const uint32_t * xp1 = &sm_x[b][16 + m_sub][0];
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
                    const uint32_t * xp2 = &sm_x[b][32 + m_sub][0];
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
                    const uint32_t * xp3 = &sm_x[b][48 + m_sub][0];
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
        } else {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < cur_b) {
                    uint32_t aux_q4 = 0u;
                    float dw = 0.0f;
                    if (r_ok) {
                        const int blk_off = mis + b * 17;
                        dw = ggml_cuda_e8m0_to_fp32(r_sm_b[blk_off]) * 0.5f;
                        aux_q4 = xcore_read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                    }
                    uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                    xcore_unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                    v2u w_lo = {w_lo0, w_lo1};
                    v2u w_hi = {w_hi0, w_hi1};

                    const uint32_t * xp0 = &sm_x[b][m_sub][0];
                    v2u x0_lo = {xp0[i32 * 2],     xp0[i32 * 2 + 1]};
                    v2u x0_hi = {xp0[8 + i32 * 2], xp0[8 + i32 * 2 + 1]};
                    v4f s0 = __builtin_mxc_mma_16x16x16f16(x0_lo, w_lo, z0);
                    s0     = __builtin_mxc_mma_16x16x16f16(x0_hi, w_hi, s0);
                    acc0[0] = fmaf(dw, s0[0], acc0[0]);
                    acc0[1] = fmaf(dw, s0[1], acc0[1]);
                    acc0[2] = fmaf(dw, s0[2], acc0[2]);
                    acc0[3] = fmaf(dw, s0[3], acc0[3]);

                    if (has_m1) {
                        const uint32_t * xp1 = &sm_x[b][16 + m_sub][0];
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
                        const uint32_t * xp2 = &sm_x[b][32 + m_sub][0];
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
                        const uint32_t * xp3 = &sm_x[b][48 + m_sub][0];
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
        }

        if (has_next) {
            __syncthreads();
            const int next_b = (nb - next_kb < 4) ? (nb - next_kb) : 4;
            if (row_ld < N) {
                if (w_t == 0) sm_w_mis[w_r] = next_mis;
                if (next_u4_ok) {
                    sm_w_u2[w_r][w_t * 2]     = make_uint2(pw0.x, pw0.y);
                    sm_w_u2[w_r][w_t * 2 + 1] = make_uint2(pw0.z, pw0.w);
                    if (w_t < 2) {
                        sm_w_u2[w_r][8 + w_t * 2]     = make_uint2(pw1.x, pw1.y);
                        sm_w_u2[w_r][8 + w_t * 2 + 1] = make_uint2(pw1.z, pw1.w);
                    }
                } else {
                    const uint8_t * nrp = w_expert + (size_t) row_ld * nb01 + (size_t) next_kb * 17;
                    uint8_t * dst8 = reinterpret_cast<uint8_t *>(sm_w_u2[w_r]) + next_mis;
                    const int nbytes = next_b * 17;
                    for (int i = w_t; i < nbytes; i += 4) dst8[i] = nrp[i];
                }
            }
            for (int idx = tid; idx < total_f4; idx += 256) {
                const int f4_in_blk = idx & 7;
                const int bm        = idx >> 3;
                const int b_loc     = bm & 3;
                const int m_loc     = bm >> 2;
                if (b_loc < next_b) {
                    uint32_t h0, h1;
                    xcore_load_x4_to_h2x2(s_xptr[m_loc] + (size_t) (next_kb + b_loc) * 32 + f4_in_blk * 4, h0, h1);
                    sm_x[b_loc][m_loc][f4_in_blk * 2]     = h0;
                    sm_x[b_loc][m_loc][f4_in_blk * 2 + 1] = h1;
                }
            }
            __syncthreads();
        }
    }

    const int out_row = row_base + my_r;
    if (out_row < N) {
        const int m0 = i32 * 4;
        if (m0 + 0 < m_count) s_dptr[m0 + 0][out_row] = acc0[0];
        if (m0 + 1 < m_count) s_dptr[m0 + 1][out_row] = acc0[1];
        if (m0 + 2 < m_count) s_dptr[m0 + 2][out_row] = acc0[2];
        if (m0 + 3 < m_count) s_dptr[m0 + 3][out_row] = acc0[3];
        if (has_m1) {
            const int m1 = 16 + m0;
            if (m1 + 0 < m_count) s_dptr[m1 + 0][out_row] = acc1[0];
            if (m1 + 1 < m_count) s_dptr[m1 + 1][out_row] = acc1[1];
            if (m1 + 2 < m_count) s_dptr[m1 + 2][out_row] = acc1[2];
            if (m1 + 3 < m_count) s_dptr[m1 + 3][out_row] = acc1[3];
        }
        if (has_m2) {
            const int m2 = 32 + m0;
            if (m2 + 0 < m_count) s_dptr[m2 + 0][out_row] = acc2[0];
            if (m2 + 1 < m_count) s_dptr[m2 + 1][out_row] = acc2[1];
            if (m2 + 2 < m_count) s_dptr[m2 + 2][out_row] = acc2[2];
            if (m2 + 3 < m_count) s_dptr[m2 + 3][out_row] = acc2[3];
        }
        if (has_m3) {
            const int m3 = 48 + m0;
            if (m3 + 0 < m_count) s_dptr[m3 + 0][out_row] = acc3[0];
            if (m3 + 1 < m_count) s_dptr[m3 + 1][out_row] = acc3[1];
            if (m3 + 2 < m_count) s_dptr[m3 + 2][out_row] = acc3[2];
            if (m3 + 3 < m_count) s_dptr[m3 + 3][out_row] = acc3[3];
        }
    }
}


// 1-wave/CTA (BN=16, 64 threads) zero-quant FP16 MMA kernel for nt=1, K>=1024 (c2)
template <typename src1_t>
static __global__ __launch_bounds__(64) void xcore_mxfp4_f16mma_tok1_w1_kernel(
        const uint8_t * __restrict__ vx_bytes,
        const src1_t * __restrict__ x_src1,
        const int32_t * __restrict__ expert_ids,
        float * __restrict__ dst_f32,
        int K, int N, int n_experts, int top_k, int n_in_ch,
        int64_t ids_s1, size_t nb01, size_t nb02,
        int64_t s11, int64_t sd1) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);
    constexpr int BN = 16;

    const int slot     = blockIdx.y;
    const int eid      = expert_ids[slot];
    const int row_base = blockIdx.x * BN;
    const int lane     = threadIdx.x;
    (void) ids_s1;
    (void) top_k;

    if (eid < 0 || eid >= n_experts) {
        if (lane < BN && row_base + lane < N) {
            dst_f32[(int64_t) slot * sd1 + row_base + lane] = 0.0f;
        }
        return;
    }

    __shared__ uint2    sm_w_u2[BN][13];
    __shared__ uint8_t  sm_w_mis[BN];
    __shared__ uint32_t sm_x[4][16];

    const int nb             = K >> 5;
    const uint8_t * w_end    = vx_bytes + (size_t) n_experts * nb02;
    const uint8_t * w_expert = vx_bytes + (size_t) eid * nb02;
    const src1_t *  x_ptr    = x_src1 + (int64_t) (slot % n_in_ch) * s11;

    const int w_r = lane >> 2, w_t = lane & 3;
    const int row_ld = row_base + w_r;
    const int m_sub = lane & 15, i32 = lane >> 4;
    const int my_r = m_sub;
    const bool r_ok = (row_base + my_r < N);

    {
        const int cur_b = (nb < 4) ? nb : 4;
        if (row_ld < N) {
            const uint8_t * rp = w_expert + (size_t) row_ld * nb01;
            const uintptr_t addr = (uintptr_t) rp;
            const uint8_t mis = (uint8_t) (addr & 15u);
            if (w_t == 0) sm_w_mis[w_r] = mis;
            const uintptr_t aligned_addr = addr & ~15ULL;
            if (aligned_addr + 96 <= (uintptr_t) w_end) {
                const uint4 * src4 = reinterpret_cast<const uint4 *>(aligned_addr);
                const uint4 v0 = src4[w_t];
                sm_w_u2[w_r][w_t * 2]     = make_uint2(v0.x, v0.y);
                sm_w_u2[w_r][w_t * 2 + 1] = make_uint2(v0.z, v0.w);
                if (w_t < 2) {
                    const uint4 v1 = src4[4 + w_t];
                    sm_w_u2[w_r][8 + w_t * 2]     = make_uint2(v1.x, v1.y);
                    sm_w_u2[w_r][8 + w_t * 2 + 1] = make_uint2(v1.z, v1.w);
                }
            } else {
                uint8_t * dst8 = reinterpret_cast<uint8_t *>(sm_w_u2[w_r]) + mis;
                const int nbytes = cur_b * 17;
                for (int i = w_t; i < nbytes; i += 4) dst8[i] = rp[i];
            }
        }
        if (lane < 32) {
            const int b_loc     = lane >> 3;
            const int f4_in_blk = lane & 7;
            if (b_loc < cur_b) {
                uint32_t h0, h1;
                xcore_load_x4_to_h2x2(x_ptr + (size_t) b_loc * 32 + f4_in_blk * 4, h0, h1);
                sm_x[b_loc][f4_in_blk * 2]     = h0;
                sm_x[b_loc][f4_in_blk * 2 + 1] = h1;
            }
        }
        __syncthreads();
    }

    float acc0 = 0.0f;
    const v4f z0 = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t *  r_sm_b  = reinterpret_cast<const uint8_t *>(sm_w_u2[my_r]);
    const uint32_t * r_sm_32 = reinterpret_cast<const uint32_t *>(sm_w_u2[my_r]);

    for (int kb = 0; kb < nb; kb += 4) {
        const int cur_b = (nb - kb < 4) ? (nb - kb) : 4;
        const int next_kb = kb + 4;
        const bool has_next = (next_kb < nb);

        uint4 pw0 = make_uint4(0, 0, 0, 0);
        uint4 pw1 = make_uint4(0, 0, 0, 0);
        uint8_t next_mis = 0;
        bool next_u4_ok = false;
        uint32_t px_h0 = 0u, px_h1 = 0u;

        if (has_next) {
            const int next_b = (nb - next_kb < 4) ? (nb - next_kb) : 4;
            if (row_ld < N) {
                const uint8_t * nrp = w_expert + (size_t) row_ld * nb01 + (size_t) next_kb * 17;
                const uintptr_t naddr = (uintptr_t) nrp;
                next_mis = (uint8_t) (naddr & 15u);
                const uintptr_t naligned = naddr & ~15ULL;
                if (naligned + 96 <= (uintptr_t) w_end) {
                    next_u4_ok = true;
                    const uint4 * nsrc4 = reinterpret_cast<const uint4 *>(naligned);
                    pw0 = nsrc4[w_t];
                    if (w_t < 2) pw1 = nsrc4[4 + w_t];
                }
            }
            if (lane < 32) {
                const int b_loc     = lane >> 3;
                const int f4_in_blk = lane & 7;
                if (b_loc < next_b) {
                    xcore_load_x4_to_h2x2(x_ptr + (size_t) (next_kb + b_loc) * 32 + f4_in_blk * 4, px_h0, px_h1);
                }
            }
        }
        asm volatile("" ::: "memory");

        const int mis = r_ok ? (int) sm_w_mis[my_r] : 0;
        if (cur_b == 4) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t aux_q4 = 0u;
                float dw = 0.0f;
                if (r_ok) {
                    const int blk_off = mis + b * 17;
                    dw = ggml_cuda_e8m0_to_fp32(r_sm_b[blk_off]) * 0.5f;
                    aux_q4 = xcore_read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                }
                uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                xcore_unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                v2u w_lo = {w_lo0, w_lo1};
                v2u w_hi = {w_hi0, w_hi1};
                v2u x_lo = {0u, 0u};
                v2u x_hi = {0u, 0u};
                if (m_sub == 0) {
                    x_lo = {sm_x[b][i32 * 2],     sm_x[b][i32 * 2 + 1]};
                    x_hi = {sm_x[b][8 + i32 * 2], sm_x[b][8 + i32 * 2 + 1]};
                }
                v4f s = __builtin_mxc_mma_16x16x16f16(x_lo, w_lo, z0);
                s     = __builtin_mxc_mma_16x16x16f16(x_hi, w_hi, s);
                acc0  = fmaf(dw, s[0], acc0);
            }
        } else {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < cur_b) {
                    uint32_t aux_q4 = 0u;
                    float dw = 0.0f;
                    if (r_ok) {
                        const int blk_off = mis + b * 17;
                        dw = ggml_cuda_e8m0_to_fp32(r_sm_b[blk_off]) * 0.5f;
                        aux_q4 = xcore_read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                    }
                    uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
                    xcore_unpack_mxfp4_to_f16x8(aux_q4, w_lo0, w_lo1, w_hi0, w_hi1);
                    v2u w_lo = {w_lo0, w_lo1};
                    v2u w_hi = {w_hi0, w_hi1};
                    v2u x_lo = {0u, 0u};
                    v2u x_hi = {0u, 0u};
                    if (m_sub == 0) {
                        x_lo = {sm_x[b][i32 * 2],     sm_x[b][i32 * 2 + 1]};
                        x_hi = {sm_x[b][8 + i32 * 2], sm_x[b][8 + i32 * 2 + 1]};
                    }
                    v4f s = __builtin_mxc_mma_16x16x16f16(x_lo, w_lo, z0);
                    s     = __builtin_mxc_mma_16x16x16f16(x_hi, w_hi, s);
                    acc0  = fmaf(dw, s[0], acc0);
                }
            }
        }

        if (has_next) {
            __syncthreads();
            const int next_b = (nb - next_kb < 4) ? (nb - next_kb) : 4;
            if (row_ld < N) {
                if (w_t == 0) sm_w_mis[w_r] = next_mis;
                if (next_u4_ok) {
                    sm_w_u2[w_r][w_t * 2]     = make_uint2(pw0.x, pw0.y);
                    sm_w_u2[w_r][w_t * 2 + 1] = make_uint2(pw0.z, pw0.w);
                    if (w_t < 2) {
                        sm_w_u2[w_r][8 + w_t * 2]     = make_uint2(pw1.x, pw1.y);
                        sm_w_u2[w_r][8 + w_t * 2 + 1] = make_uint2(pw1.z, pw1.w);
                    }
                } else {
                    const uint8_t * nrp = w_expert + (size_t) row_ld * nb01 + (size_t) next_kb * 17;
                    uint8_t * dst8 = reinterpret_cast<uint8_t *>(sm_w_u2[w_r]) + next_mis;
                    const int nbytes = next_b * 17;
                    for (int i = w_t; i < nbytes; i += 4) dst8[i] = nrp[i];
                }
            }
            if (lane < 32) {
                const int b_loc     = lane >> 3;
                const int f4_in_blk = lane & 7;
                if (b_loc < next_b) {
                    sm_x[b_loc][f4_in_blk * 2]     = px_h0;
                    sm_x[b_loc][f4_in_blk * 2 + 1] = px_h1;
                }
            }
            __syncthreads();
        }
    }

    const int out_row = row_base + my_r;
    if (i32 == 0 && out_row < N) {
        dst_f32[(int64_t) slot * sd1 + out_row] = acc0;
    }
}




// Production v4.2 dispatcher for NemoChonk-Nano-95B-A7B MXFP4 MoE
// Key v4.2 hotspots measured by mcTracer + mcProfiler:
// - bm32 (pp2048_d0: 54.9%, 476 ms/pass): mcProfiler reports 51.1% bsm_bank_conflict stall
//   (sm_w_u4[64][6] stride=24 words -> 4-way bank conflict!) + 1154 tiles = 2.25x weight reread!
// - bm4  (pp32_d0: 49.3%, 87.8 ms): ~35% effective HBM BW.
// - tok1_preloadx (tg64 up: 115.6 ms) & quantize_q8_1+largek_ids (tg64 down: 111.3 ms).
void launch_mxfp4_moe_xcore(
    const void* vx_mxfp4, const float* x_f32, const int32_t* expert_ids, float* dst_f32,
    void* workspace, size_t workspace_bytes,
    int K, int N, int n_tokens, int top_k, int n_in_ch, int n_experts, cudaStream_t stream
) {
    (void)workspace_bytes;
    const size_t nb01 = (size_t)(K / 32) * 17u;
    const size_t nb02 = (size_t)N * nb01;
    const int64_t s11 = K;
    const int64_t s12 = (int64_t)n_in_ch * K;
    const int64_t sd1 = N;
    const int64_t sd2 = (int64_t)top_k * N;
    const int64_t ids_s1 = top_k;
    const int S = n_tokens * top_k;

    if (n_tokens == 1 && K == 768) {
        const dim3 grid((unsigned)((N + 63) / 64), (unsigned)top_k, 1);
        xcore_mxfp4_f16mma_tok1_preloadx_kernel<float><<<grid, 256, 0, stream>>>(
            (const uint8_t*)vx_mxfp4, x_f32, expert_ids, dst_f32,
            K, N, n_experts, top_k, n_in_ch, ids_s1, nb01, nb02, s11, sd1);
        return;
    }
    if (n_tokens == 1 && K >= 1024 && (K % 1024) == 0 && ((((uintptr_t)vx_mxfp4) & 15u) == 0u) && ((nb02 & 15u) == 0u)) {
        const dim3 grid((unsigned)((N + 15) / 16), (unsigned)top_k, 1);
        xcore_mxfp4_f16mma_tok1_w1_kernel<float><<<grid, 64, 0, stream>>>(
            (const uint8_t*)vx_mxfp4, x_f32, expert_ids, dst_f32,
            K, N, n_experts, top_k, n_in_ch, ids_s1, nb01, nb02, s11, sd1);
        return;
    }
    if (n_tokens <= 4) {
        const dim3 grid((unsigned)((N + 63) / 64), (unsigned)top_k, (unsigned)n_tokens);
        xcore_mxfp4_f16mma_direct_kernel<float><<<grid, 256, 0, stream>>>(
            (const uint8_t*)vx_mxfp4, x_f32, expert_ids, dst_f32,
            K, N, n_experts, top_k, n_in_ch, ids_s1, nb01, nb02, s11, s12, sd1, sd2);
        return;
    }

    const bool use_bm4  = (S <= n_experts);
    const bool use_bm64 = (!use_bm4 && S >= n_experts * 16);
    const int  BM       = use_bm4 ? 4 : (use_bm64 ? 64 : 16);
    int max_tiles       = (S / BM) + n_experts + 2;
    if (max_tiles > S) max_tiles = S;
    if (max_tiles < 1) max_tiles = 1;

    int32_t* sorted_slots  = reinterpret_cast<int32_t*>(workspace);
    int32_t* tile_expert   = sorted_slots + S;
    int32_t* tile_m_start  = tile_expert + max_tiles;
    int32_t* tile_m_count  = tile_m_start + max_tiles;
    int32_t* num_tiles_ptr = tile_m_count + max_tiles;

    xcore_build_moe_worklist_kernel<<<1, 256, 0, stream>>>(
        expert_ids, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
        n_tokens, top_k, ids_s1, n_experts, BM);

    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)max_tiles, 1);
    if (use_bm4) {
        xcore_grouped_mxfp4_f16mma_bm4_kernel<float><<<grid, 256, 0, stream>>>(
            (const uint8_t*)vx_mxfp4, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, n_experts, top_k, n_in_ch, nb01, nb02, s11, s12, sd1, sd2);
    } else if (use_bm64) {
        xcore_grouped_mxfp4_f16mma_bm64_kernel<float><<<grid, 256, 0, stream>>>(
            (const uint8_t*)vx_mxfp4, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, n_experts, top_k, n_in_ch, nb01, nb02, s11, s12, sd1, sd2);
    } else {
        xcore_grouped_mxfp4_f16mma_bm16_kernel<float><<<grid, 256, 0, stream>>>(
            (const uint8_t*)vx_mxfp4, x_f32, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, n_experts, top_k, n_in_ch, nb01, nb02, s11, s12, sd1, sd2);
    }
}
