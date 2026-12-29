#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

// v2:
// Fix v1 oracle mismatch: store half* y_d (2x smaller BW AND bit-exact with baseline's half2 ds)
// and match baseline's exact v / d Q8 rounding.
// Keeps all v1 optimizations:
// - Fast Wave64 SoA Q8 quantization (float4 load, 8 threads/block, 3 shuffles, no dead sum)
// - Fused BM=32, BN=64 INT8 MMA for large n_tokens (eliminates n_tokens>96 FP16 dequant HBM round-trip)
// - Grouped BM=16, BN=64 INT8 MMA down to n_tokens >= 4 (covers Case 3 n_tokens=6)
// - Aligned uint4 cooperative LDS loads + byte_perm in sdot4 and MMA kernels

struct block_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};

__device__ __constant__ int8_t kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static __device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x == 0) ? 0x00400000u : ((uint32_t)x << 23);
    return __uint_as_float(bits) * 0.5f;
}

static __device__ __forceinline__ int2 unpack_mxfp4_q4(int q4) {
    const uint32_t* values = reinterpret_cast<const uint32_t*>(kvalues_mxfp4);
    const uint32_t q_even = (uint32_t)q4;
    const uint32_t q_odd  = ((uint32_t)q4) >> 4;
    uint32_t v_even_low  = __builtin_mxc_byte_perm(values[1], values[0], q_even & 0x07070707u);
    uint32_t v_odd_low   = __builtin_mxc_byte_perm(values[1], values[0], q_odd  & 0x07070707u);
    uint32_t v_even_high = __builtin_mxc_byte_perm(values[3], values[2], q_even & 0x07070707u);
    uint32_t v_odd_high  = __builtin_mxc_byte_perm(values[3], values[2], q_odd  & 0x07070707u);
    uint32_t mask_even   = 0x03020100u | ((q_even & 0x08080808u) >> 1);
    uint32_t mask_odd    = 0x03020100u | ((q_odd  & 0x08080808u) >> 1);
    uint32_t res_x       = __builtin_mxc_byte_perm(v_even_high, v_even_low, mask_even);
    uint32_t res_y       = __builtin_mxc_byte_perm(v_odd_high,  v_odd_low,  mask_odd);
    return make_int2((int)res_x, (int)res_y);
}

static __device__ __forceinline__ int read_u32_unaligned_lds(const uint32_t* w32, int byte_off) {
    int widx = byte_off >> 2;
    uint32_t sh = (uint32_t)(byte_off & 3);
    uint32_t lo = w32[widx];
    uint32_t hi = w32[widx + 1];
    return (int)__builtin_mxc_byte_perm(hi, lo, 0x03020100u + sh * 0x01010101u);
}

static __device__ __forceinline__ float w64_reduce_half(float v) {
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 16);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
    return v;
}

// Fast Wave64 SoA Q8 quantization: 8 threads per 32-float block, 32 blocks per 256-thread CTA
static __global__ __launch_bounds__(256) void quantize_q8_soa_kernel(
    const float* __restrict__ x,
    int32_t* __restrict__ y_qs,
    half* __restrict__ y_d,
    int total_blocks
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x * 32 + (tid >> 3);
    int sub = tid & 7;
    if (bid >= total_blocks) return;

    float4 v = reinterpret_cast<const float4*>(x)[(size_t)bid * 8 + sub];
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 1));

    float d = amax / 127.0f;
    int q0 = (d == 0.0f) ? 0 : __float2int_rn(v.x / d);
    int q1 = (d == 0.0f) ? 0 : __float2int_rn(v.y / d);
    int q2 = (d == 0.0f) ? 0 : __float2int_rn(v.z / d);
    int q3 = (d == 0.0f) ? 0 : __float2int_rn(v.w / d);
    int32_t packed = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
    y_qs[(size_t)bid * 8 + sub] = packed;
    if (sub == 0) y_d[bid] = __float2half(d);
}

// n_tokens <= 3 path: Wave64 sdot4 with aligned uint4 cooperative LDS loads + byte_perm
static __global__ __launch_bounds__(256) void small_tok_sdot4_u4_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const int32_t* __restrict__ y_qs,
    const half* __restrict__ y_d,
    const int32_t* __restrict__ ids,
    float* __restrict__ dst,
    int K, int N, int top_k, int n_in_ch, int n_experts
) {
    int slot = blockIdx.y;
    int tok  = blockIdx.z;
    int wave = threadIdx.y; // 0..3
    int lane = threadIdx.x; // 0..63
    int row  = blockIdx.x * 4 + wave;
    int32_t eid = ids[tok * top_k + slot];
    if (eid < 0 || eid >= n_experts) {
        if (lane == 0 && row < N) dst[((size_t)tok * top_k + slot) * N + row] = 0.0f;
        return;
    }
    __shared__ uint4 sm_w_u4[4][70];
    __shared__ float sm_red[4][2];
    if (row >= N) return;

    const int nb = K >> 5;
    const size_t nb01 = (size_t)nb * 17;
    const size_t nb02 = (size_t)N * nb01;
    const uint8_t* w_end = vx_bytes + (size_t)n_experts * nb02;
    const uint8_t* x_row = vx_bytes + (size_t)eid * nb02 + (size_t)row * nb01;

    const size_t y_blk_base = ((size_t)tok * n_in_ch + (slot % n_in_ch)) * nb;
    const int32_t* y_qs_row = y_qs + y_blk_base * 8;
    const half*    y_d_row  = y_d  + y_blk_base;

    float sum = 0.0f;
    for (int kb = 0; kb < nb; kb += 64) {
        int cur_b = (nb - kb < 64) ? (nb - kb) : 64;
        const uint8_t* rp = x_row + (size_t)kb * 17;
        uintptr_t addr = (uintptr_t)rp;
        int mis = (int)(addr & 15u);
        int n_u4 = (mis + cur_b * 17 + 15) >> 4;
        uintptr_t aligned_addr = addr & ~15ULL;
        bool safe_u4 = (aligned_addr + (size_t)n_u4 * 16 <= (uintptr_t)w_end);
        if (safe_u4) {
            const uint4* src4 = reinterpret_cast<const uint4*>(aligned_addr);
            if (lane < n_u4) sm_w_u4[wave][lane] = src4[lane];
            if (lane + 64 < n_u4) sm_w_u4[wave][lane + 64] = src4[lane + 64];
        } else {
            uint8_t* dst8 = reinterpret_cast<uint8_t*>(sm_w_u4[wave]) + mis;
            int nbytes = cur_b * 17;
            for (int i = lane; i < nbytes; i += 64) dst8[i] = rp[i];
        }
        __syncwarp();

        if (lane < cur_b) {
            int ib = kb + lane;
            const uint8_t* sm_bytes = reinterpret_cast<const uint8_t*>(sm_w_u4[wave]);
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(sm_w_u4[wave]);
            int blk_off = mis + lane * 17;
            float d = e8m0_to_fp32_half(sm_bytes[blk_off]) * __half2float(y_d_row[ib]);
            const int4 q_lo = reinterpret_cast<const int4*>(y_qs_row + (size_t)ib * 8)[0];
            const int4 q_hi = reinterpret_cast<const int4*>(y_qs_row + (size_t)ib * 8)[1];

            int isum = 0;
            int aux0 = read_u32_unaligned_lds(w32, blk_off + 1);
            int aux1 = read_u32_unaligned_lds(w32, blk_off + 5);
            int aux2 = read_u32_unaligned_lds(w32, blk_off + 9);
            int aux3 = read_u32_unaligned_lds(w32, blk_off + 13);

            int2 w0 = unpack_mxfp4_q4(aux0);
            isum = __mckl_sdot4(*reinterpret_cast<const char4*>(&w0.x), *reinterpret_cast<const char4*>(&q_lo.x), isum, false);
            isum = __mckl_sdot4(*reinterpret_cast<const char4*>(&w0.y), *reinterpret_cast<const char4*>(&q_hi.x), isum, false);

            int2 w1 = unpack_mxfp4_q4(aux1);
            isum = __mckl_sdot4(*reinterpret_cast<const char4*>(&w1.x), *reinterpret_cast<const char4*>(&q_lo.y), isum, false);
            isum = __mckl_sdot4(*reinterpret_cast<const char4*>(&w1.y), *reinterpret_cast<const char4*>(&q_hi.y), isum, false);

            int2 w2 = unpack_mxfp4_q4(aux2);
            isum = __mckl_sdot4(*reinterpret_cast<const char4*>(&w2.x), *reinterpret_cast<const char4*>(&q_lo.z), isum, false);
            isum = __mckl_sdot4(*reinterpret_cast<const char4*>(&w2.y), *reinterpret_cast<const char4*>(&q_hi.z), isum, false);

            int2 w3 = unpack_mxfp4_q4(aux3);
            isum = __mckl_sdot4(*reinterpret_cast<const char4*>(&w3.x), *reinterpret_cast<const char4*>(&q_lo.w), isum, false);
            isum = __mckl_sdot4(*reinterpret_cast<const char4*>(&w3.y), *reinterpret_cast<const char4*>(&q_hi.w), isum, false);

            sum = fmaf(d, (float)isum, sum);
        }
        __syncwarp();
    }

    float v = w64_reduce_half(sum);
    if (lane == 0)  sm_red[wave][0] = v;
    if (lane == 32) sm_red[wave][1] = v;
    __syncwarp();
    if (lane == 0) dst[((size_t)tok * top_k + slot) * N + row] = sm_red[wave][0] + sm_red[wave][1];
}

// GPU counting-sort worklist builder (parameterized by BM)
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

// Fused MXFP4 x Q8_1 INT8 Matrix Core kernel: BM=16, BN=64
static __global__ __launch_bounds__(256) void grouped_mxfp4_i8mma_bm16_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const int32_t* __restrict__ y_qs,
    const half* __restrict__ y_d,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ num_tiles_ptr,
    float* __restrict__ dst_f32,
    int K, int N, int n_experts, int top_k, int n_in_ch
) {
    using v4i = __NATIVE_VECTOR__(4, int32_t);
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

    __shared__ const int32_t* s_yqs[BM];
    __shared__ const half*    s_yd[BM];
    __shared__ float*         s_dptr[BM];
    __shared__ uint4          sm_w_u4[BN][6];
    __shared__ uint8_t        sm_w_mis[BN];
    __shared__ int32_t        sm_y_qs[4][BM][8];
    __shared__ float          sm_y_d[4][BM];

    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        int tok = s / top_k, slot = s - tok * top_k;
        size_t y_blk = ((size_t)tok * n_in_ch + (slot % n_in_ch)) * nb;
        s_yqs[tid]  = y_qs + y_blk * 8;
        s_yd[tid]   = y_d  + y_blk;
        s_dptr[tid] = dst_f32 + (size_t)s * N;
    }
    __syncthreads();

    const int wave = tid >> 6, lane = tid & 63;
    const int m_sub = lane & 15, i32 = lane >> 4;
    v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint8_t* w_end    = vx_bytes + (size_t)n_experts * nb02;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * nb02;
    const int w_r = tid >> 2, w_t = tid & 3;
    const int row_ld = row_base + w_r;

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
        if (tid < BM * 4) {
            int b_loc = tid & 3, m_loc = tid >> 2;
            if (b_loc < cur_b && m_loc < m_count) {
                sm_y_d[b_loc][m_loc] = __half2float(s_yd[m_loc][kb + b_loc]);
                const int4* q4 = reinterpret_cast<const int4*>(s_yqs[m_loc] + (size_t)(kb + b_loc) * 8);
                reinterpret_cast<int4*>(sm_y_qs[b_loc][m_loc])[0] = q4[0];
                reinterpret_cast<int4*>(sm_y_qs[b_loc][m_loc])[1] = q4[1];
            } else {
                sm_y_d[b_loc][m_loc] = 0.0f;
                reinterpret_cast<int4*>(sm_y_qs[b_loc][m_loc])[0] = make_int4(0, 0, 0, 0);
                reinterpret_cast<int4*>(sm_y_qs[b_loc][m_loc])[1] = make_int4(0, 0, 0, 0);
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
                int aux_q4 = 0;
                float dw = 0.0f;
                if (r_ok) {
                    int blk_off = mis + b * 17;
                    dw = e8m0_to_fp32_half(r_sm_b[blk_off]);
                    aux_q4 = read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                }
                int2 w_unp = unpack_mxfp4_q4(aux_q4);
                int32_t b_lo = sm_y_qs[b][m_sub][i32];
                int32_t b_hi = sm_y_qs[b][m_sub][4 + i32];
                v4i s = __builtin_mxc_mma_16x16x16i8(b_lo, w_unp.x, {0, 0, 0, 0});
                s     = __builtin_mxc_mma_16x16x16i8(b_hi, w_unp.y, s);
                const float4 dy4 = reinterpret_cast<const float4*>(&sm_y_d[b][0])[i32];
                acc[0] = fmaf(dw * dy4.x, (float)s[0], acc[0]);
                acc[1] = fmaf(dw * dy4.y, (float)s[1], acc[1]);
                acc[2] = fmaf(dw * dy4.z, (float)s[2], acc[2]);
                acc[3] = fmaf(dw * dy4.w, (float)s[3], acc[3]);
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

// Fused MXFP4 x Q8_1 INT8 Matrix Core kernel: BM=32, BN=64 (2x weight reuse vs BM=16!)
static __global__ __launch_bounds__(256) void grouped_mxfp4_i8mma_bm32_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const int32_t* __restrict__ y_qs,
    const half* __restrict__ y_d,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_count,
    const int32_t* __restrict__ num_tiles_ptr,
    float* __restrict__ dst_f32,
    int K, int N, int n_experts, int top_k, int n_in_ch
) {
    using v4i = __NATIVE_VECTOR__(4, int32_t);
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

    __shared__ const int32_t* s_yqs[BM];
    __shared__ const half*    s_yd[BM];
    __shared__ float*         s_dptr[BM];
    __shared__ uint4          sm_w_u4[BN][6];
    __shared__ uint8_t        sm_w_mis[BN];
    __shared__ int32_t        sm_y_qs[4][BM][8];
    __shared__ float          sm_y_d[4][BM];

    if (tid < m_count) {
        int s = sorted_slots[m_start + tid];
        int tok = s / top_k, slot = s - tok * top_k;
        size_t y_blk = ((size_t)tok * n_in_ch + (slot % n_in_ch)) * nb;
        s_yqs[tid]  = y_qs + y_blk * 8;
        s_yd[tid]   = y_d  + y_blk;
        s_dptr[tid] = dst_f32 + (size_t)s * N;
    }
    __syncthreads();

    const int wave = tid >> 6, lane = tid & 63;
    const int m_sub = lane & 15, i32 = lane >> 4;
    v4f acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool has_m1 = (m_count > 16);

    const uint8_t* w_end    = vx_bytes + (size_t)n_experts * nb02;
    const uint8_t* w_expert = vx_bytes + (size_t)eid * nb02;
    const int w_r = tid >> 2, w_t = tid & 3;
    const int row_ld = row_base + w_r;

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
        // All 256 threads load 128 blocks x 2 int4s = 256 int4s!
        {
            int blk_idx = tid >> 1; // 0..127
            int half_q  = tid & 1;  // 0..1
            int b_loc   = blk_idx & 3;
            int m_loc   = blk_idx >> 2; // 0..31
            if (b_loc < cur_b && m_loc < m_count) {
                if (half_q == 0) sm_y_d[b_loc][m_loc] = __half2float(s_yd[m_loc][kb + b_loc]);
                const int4* q4 = reinterpret_cast<const int4*>(s_yqs[m_loc] + (size_t)(kb + b_loc) * 8);
                reinterpret_cast<int4*>(sm_y_qs[b_loc][m_loc])[half_q] = q4[half_q];
            } else {
                if (half_q == 0) sm_y_d[b_loc][m_loc] = 0.0f;
                reinterpret_cast<int4*>(sm_y_qs[b_loc][m_loc])[half_q] = make_int4(0, 0, 0, 0);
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
                int aux_q4 = 0;
                float dw = 0.0f;
                if (r_ok) {
                    int blk_off = mis + b * 17;
                    dw = e8m0_to_fp32_half(r_sm_b[blk_off]);
                    aux_q4 = read_u32_unaligned_lds(r_sm_32, blk_off + 1 + i32 * 4);
                }
                int2 w_unp = unpack_mxfp4_q4(aux_q4);

                int32_t b0_lo = sm_y_qs[b][m_sub][i32];
                int32_t b0_hi = sm_y_qs[b][m_sub][4 + i32];
                v4i s0 = __builtin_mxc_mma_16x16x16i8(b0_lo, w_unp.x, {0, 0, 0, 0});
                s0     = __builtin_mxc_mma_16x16x16i8(b0_hi, w_unp.y, s0);
                const float4 dy0 = reinterpret_cast<const float4*>(&sm_y_d[b][0])[i32];
                acc0[0] = fmaf(dw * dy0.x, (float)s0[0], acc0[0]);
                acc0[1] = fmaf(dw * dy0.y, (float)s0[1], acc0[1]);
                acc0[2] = fmaf(dw * dy0.z, (float)s0[2], acc0[2]);
                acc0[3] = fmaf(dw * dy0.w, (float)s0[3], acc0[3]);

                if (has_m1) {
                    int32_t b1_lo = sm_y_qs[b][16 + m_sub][i32];
                    int32_t b1_hi = sm_y_qs[b][16 + m_sub][4 + i32];
                    v4i s1 = __builtin_mxc_mma_16x16x16i8(b1_lo, w_unp.x, {0, 0, 0, 0});
                    s1     = __builtin_mxc_mma_16x16x16i8(b1_hi, w_unp.y, s1);
                    const float4 dy1 = reinterpret_cast<const float4*>(&sm_y_d[b][16])[i32];
                    acc1[0] = fmaf(dw * dy1.x, (float)s1[0], acc1[0]);
                    acc1[1] = fmaf(dw * dy1.y, (float)s1[1], acc1[1]);
                    acc1[2] = fmaf(dw * dy1.z, (float)s1[2], acc1[2]);
                    acc1[3] = fmaf(dw * dy1.w, (float)s1[3], acc1[3]);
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

void launch_mxfp4_moe_xcore(
    const void* vx_mxfp4, const float* x_f32, const int32_t* expert_ids, float* dst_f32,
    void* workspace, size_t workspace_bytes,
    int K, int N, int n_tokens, int top_k, int n_in_ch, int n_experts, cudaStream_t stream
) {
    if (n_tokens <= 0 || K <= 0 || N <= 0 || top_k <= 0) return;
    const int nb = K >> 5;
    const int total_q_blocks = n_tokens * n_in_ch * nb;

    size_t y_qs_bytes = ((size_t)total_q_blocks * 8 * sizeof(int32_t) + 255ULL) & ~255ULL;
    size_t y_d_bytes  = ((size_t)total_q_blocks * sizeof(half) + 255ULL) & ~255ULL;

    int32_t* y_qs = reinterpret_cast<int32_t*>(workspace);
    half*    y_d  = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(workspace) + y_qs_bytes);

    quantize_q8_soa_kernel<<<(total_q_blocks + 31) / 32, 256, 0, stream>>>(
        x_f32, y_qs, y_d, total_q_blocks
    );

    if (n_tokens <= 3) {
        dim3 grid((N + 3) / 4, top_k, n_tokens);
        small_tok_sdot4_u4_kernel<<<grid, dim3(64, 4), 0, stream>>>(
            reinterpret_cast<const uint8_t*>(vx_mxfp4), y_qs, y_d, expert_ids, dst_f32,
            K, N, top_k, n_in_ch, n_experts
        );
        return;
    }

    const int S = n_tokens * top_k;
    const bool use_bm32 = (S >= n_experts * 16);
    const int BM = use_bm32 ? 32 : 16;

    int max_tiles = (S / BM) + n_experts + 2;
    if (max_tiles > S) max_tiles = S;
    if (max_tiles < 1) max_tiles = 1;

    int32_t* ws_i = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(workspace) + y_qs_bytes + y_d_bytes);
    int32_t* sorted_slots  = ws_i;
    int32_t* tile_expert   = sorted_slots + S;
    int32_t* tile_m_start  = tile_expert + max_tiles;
    int32_t* tile_m_count  = tile_m_start + max_tiles;
    int32_t* num_tiles_ptr = tile_m_count + max_tiles;

    build_moe_worklist_kernel<<<1, 256, 0, stream>>>(
        expert_ids, sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
        n_tokens, top_k, n_experts, BM
    );

    if (use_bm32) {
        grouped_mxfp4_i8mma_bm32_kernel<<<dim3((N + 63) / 64, max_tiles, 1), 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(vx_mxfp4), y_qs, y_d,
            sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, n_experts, top_k, n_in_ch
        );
    } else {
        grouped_mxfp4_i8mma_bm16_kernel<<<dim3((N + 63) / 64, max_tiles, 1), 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(vx_mxfp4), y_qs, y_d,
            sorted_slots, tile_expert, tile_m_start, tile_m_count, num_tiles_ptr,
            dst_f32, K, N, n_experts, top_k, n_in_ch
        );
    }
}
