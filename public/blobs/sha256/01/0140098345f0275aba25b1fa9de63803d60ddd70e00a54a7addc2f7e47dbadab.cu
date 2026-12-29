#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

struct block_q8_0 {
    half d;
    int8_t qs[32];
};

struct block_q8_1 {
    half2 ds;
    int8_t qs[32];
};

struct Q8GroupArgs {
    const void* x[8];
    float* dst[8];
    uint32_t nrows[8];
    uint32_t block_end[8];
    int n_mats;
};

using v4i = __NATIVE_VECTOR__(4, int32_t);

static __device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
    return __mckl_sdot4(*reinterpret_cast<const char4*>(&a),
                        *reinterpret_cast<const char4*>(&b), c, false);
}

static __device__ __forceinline__ float w64_reduce_half(float v) {
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 16);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
    return v;
}

static __device__ __forceinline__ void unpack_q8_0_half(
    const uint32_t* __restrict__ sr,
    uint32_t mis,
    int kb,
    int part,
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3,
    float& dx
) {
    uint32_t d_byte = mis + (uint32_t)kb * 34u;
    uint32_t dw = sr[d_byte >> 2];
    bool d_hi = (d_byte & 2u) != 0u;
    uint16_t d16 = d_hi ? (uint16_t)(dw >> 16) : (uint16_t)(dw & 0xFFFFu);
    dx = __half2float(*reinterpret_cast<const half*>(&d16));

    uint32_t q_byte = d_byte + 2u + (uint32_t)(part << 4);
    uint32_t widx = q_byte >> 2;
    uint32_t w0 = sr[widx];
    uint32_t w1 = sr[widx + 1];
    uint32_t w2 = sr[widx + 2];
    uint32_t w3 = sr[widx + 3];
    if (!d_hi) {
        uint32_t w4 = sr[widx + 4];
        v0 = __builtin_mxc_byte_perm(w1, w0, 0x05040302);
        v1 = __builtin_mxc_byte_perm(w2, w1, 0x05040302);
        v2 = __builtin_mxc_byte_perm(w3, w2, 0x05040302);
        v3 = __builtin_mxc_byte_perm(w4, w3, 0x05040302);
    } else {
        v0 = w0; v1 = w1; v2 = w2; v3 = w3;
    }
}

// ============================================================================
// Path 1 (ncols_dst == 1): Software-pipelined coalesced uint4 Wave64 kernel
// Lean <= 62 MTregs (8 warps/PEU = 2 CTAs/PEU) + hardware __mckl_sdot4
// Epilogue uses __syncwarp() per wave instead of CTA __syncthreads()!
// ============================================================================
static __global__ __launch_bounds__(256) void q8_0_pipe_u4_j1_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int nb
) {
    constexpr int NWAVES = 4;
    int m = 0;
    while (m < args.n_mats - 1 && blockIdx.x >= args.block_end[m]) ++m;
    uint32_t block0 = m > 0 ? args.block_end[m - 1] : 0;
    int nrows_x = (int)args.nrows[m];

    int wave = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int row = (int)(blockIdx.x - block0) * NWAVES + wave;
    bool valid = (row < nrows_x);

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    __shared__ uint32_t sm[NWAVES][272];
    __shared__ float s2[NWAVES][2];

    float sum = 0.0f;

    if (valid) {
        const uint8_t* rb = reinterpret_cast<const uint8_t*>(x_base + (size_t)row * nb);

        int kb = lane >> 1;
        int part = lane & 1;
        bool odd_blk = (kb & 1) != 0;
        int widx = (kb * 34 + 2 + part * 16) >> 2;
        int d_widx = (kb * 34) >> 2;

        bool aligned16 = ((((uintptr_t)rb) & 15u) == 0u) && ((nb & 7) == 0);
        int nb_main = aligned16 ? (nb & ~31) : 0;

        if (nb_main > 0) {
            const uint4* src = reinterpret_cast<const uint4*>(rb);
            uint4 g0 = src[lane];
            uint4 g1 = (lane < 4) ? src[64 + lane] : make_uint4(0, 0, 0, 0);

            for (int k0 = 0; k0 < nb_main; k0 += 32) {
                reinterpret_cast<uint4*>(sm[wave])[lane] = g0;
                if (lane < 4) reinterpret_cast<uint4*>(sm[wave])[64 + lane] = g1;
                __syncwarp();

                if (k0 + 32 < nb_main) {
                    const uint4* next_src = reinterpret_cast<const uint4*>(rb + (size_t)(k0 + 32) * 34);
                    g0 = next_src[lane];
                    if (lane < 4) g1 = next_src[64 + lane];
                }

                const uint32_t* sr = sm[wave];
                uint32_t w0 = sr[widx], w1 = sr[widx + 1], w2 = sr[widx + 2], w3 = sr[widx + 3];
                uint32_t v0, v1, v2, v3;
                if (!odd_blk) {
                    uint32_t w4 = sr[widx + 4];
                    v0 = __builtin_mxc_byte_perm(w1, w0, 0x05040302);
                    v1 = __builtin_mxc_byte_perm(w2, w1, 0x05040302);
                    v2 = __builtin_mxc_byte_perm(w3, w2, 0x05040302);
                    v3 = __builtin_mxc_byte_perm(w4, w3, 0x05040302);
                } else {
                    v0 = w0; v1 = w1; v2 = w2; v3 = w3;
                }
                uint32_t dw = sr[d_widx];
                uint16_t d16 = odd_blk ? (dw >> 16) : (dw & 0xFFFFu);
                float dx = __half2float(*reinterpret_cast<const half*>(&d16));

                const block_q8_1* yk = vy + (k0 + kb);
                int4 u4 = *reinterpret_cast<const int4*>(yk->qs + (part << 4));
                float yd = __low2float(yk->ds);
                int s = dp4a_s8((int)v0, u4.x, 0);
                s = dp4a_s8((int)v1, u4.y, s);
                s = dp4a_s8((int)v2, u4.z, s);
                s = dp4a_s8((int)v3, u4.w, s);
                sum = fmaf(dx * yd, (float)s, sum);
            }
        }

        for (int ib = nb_main + kb; ib < nb; ib += 32) {
            const block_q8_0& bx = x_base[(size_t)row * nb + ib];
            const block_q8_1& by = vy[ib];
            float dx = __half2float(bx.d);
            float yd = __low2float(by.ds);
            const int8_t* xq = bx.qs + (part << 4);
            const int8_t* yq = by.qs + (part << 4);
            int s = 0;
            #pragma unroll
            for (int u = 0; u < 16; ++u) s += (int)xq[u] * (int)yq[u];
            sum = fmaf(dx * yd, (float)s, sum);
        }

        float v = w64_reduce_half(sum);
        if (lane == 0)  s2[wave][0] = v;
        if (lane == 32) s2[wave][1] = v;
        __syncwarp();
        if (lane == 0) {
            dst_base[row] = s2[wave][0] + s2[wave][1];
        }
    }
}

// ============================================================================
// Path 2 (ncols_dst == 2, 3): NROWS=2 per wave reusing Y across 2 rows
// ============================================================================
template <int J>
static __global__ __launch_bounds__(128) void q8_0_group_nr2_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int nb
) {
    constexpr int NWAVES = 2;
    constexpr int NROWS = 2;
    int m = 0;
    while (m < args.n_mats - 1 && blockIdx.x >= args.block_end[m]) ++m;
    uint32_t block0 = m > 0 ? args.block_end[m - 1] : 0;
    int nrows_x = (int)args.nrows[m];
    int wave = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int row0 = (int)(blockIdx.x - block0) * (NWAVES * NROWS) + wave * NROWS;
    bool valid_wave = (row0 < nrows_x);

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    __shared__ uint32_t sm[NWAVES][NROWS][276];
    __shared__ float s2[NWAVES][NROWS][J][2];

    float sum[NROWS][J];
    #pragma unroll
    for (int r = 0; r < NROWS; ++r)
        #pragma unroll
        for (int j = 0; j < J; ++j) sum[r][j] = 0.0f;

    if (valid_wave) {
        const uint8_t* rb[NROWS];
        #pragma unroll
        for (int r = 0; r < NROWS; ++r) {
            int rr = (row0 + r < nrows_x) ? (row0 + r) : (nrows_x - 1);
            rb[r] = reinterpret_cast<const uint8_t*>(x_base + (size_t)rr * nb);
        }

        int kb = lane >> 1;
        int part = lane & 1;

        for (int k0 = 0; k0 < nb; k0 += 32) {
            int k_cnt = (nb - k0 < 32) ? (nb - k0) : 32;
            uint32_t nbytes = (uint32_t)k_cnt * 34u;
            uint32_t mis_r[NROWS];

            #pragma unroll
            for (int r = 0; r < NROWS; ++r) {
                uintptr_t addr = reinterpret_cast<uintptr_t>(rb[r] + (size_t)k0 * 34);
                mis_r[r] = (uint32_t)(addr & 15u);
                const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
                int nvec = (int)((mis_r[r] + nbytes + 15u) >> 4);
                if (lane < nvec) reinterpret_cast<uint4*>(sm[wave][r])[lane] = src[lane];
                if (64 + lane < nvec) reinterpret_cast<uint4*>(sm[wave][r])[64 + lane] = src[64 + lane];
            }
            __syncwarp();

            if (kb < k_cnt) {
                int4 u4[J];
                float yd[J];
                #pragma unroll
                for (int j = 0; j < J; ++j) {
                    const block_q8_1* yk = vy + (size_t)j * nb + (k0 + kb);
                    u4[j] = *reinterpret_cast<const int4*>(yk->qs + (part << 4));
                    yd[j] = __low2float(yk->ds);
                }
                #pragma unroll
                for (int r = 0; r < NROWS; ++r) {
                    uint32_t v0, v1, v2, v3;
                    float dx;
                    unpack_q8_0_half(sm[wave][r], mis_r[r], kb, part, v0, v1, v2, v3, dx);
                    #pragma unroll
                    for (int j = 0; j < J; ++j) {
                        int s = dp4a_s8((int)v0, u4[j].x, 0);
                        s = dp4a_s8((int)v1, u4[j].y, s);
                        s = dp4a_s8((int)v2, u4[j].z, s);
                        s = dp4a_s8((int)v3, u4[j].w, s);
                        sum[r][j] = fmaf(dx * yd[j], (float)s, sum[r][j]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < NROWS; ++r) {
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            float v = w64_reduce_half(sum[r][j]);
            if (lane == 0)  s2[wave][r][j][0] = v;
            if (lane == 32) s2[wave][r][j][1] = v;
        }
    }
    __syncthreads();
    if (valid_wave && lane < NROWS * J) {
        int r = lane / J, j = lane % J;
        if (row0 + r < nrows_x) {
            dst_base[(size_t)j * nrows_x + row0 + r] = s2[wave][r][j][0] + s2[wave][r][j][1];
        }
    }
}

// ============================================================================
// Path 3 (4 <= ncols_dst <= 5): 2D-grid J_TILE=4 Wave64 kernel
// ============================================================================
static __global__ __launch_bounds__(256) void q8_0_grid_tile4_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int nb,
    int ncols_dst
) {
    constexpr int NWAVES = 4;
    int m = 0;
    while (m < args.n_mats - 1 && blockIdx.x >= args.block_end[m]) ++m;
    uint32_t block0 = m > 0 ? args.block_end[m - 1] : 0;
    int nrows_x = (int)args.nrows[m];

    int wave = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int row = (int)(blockIdx.x - block0) * NWAVES + wave;
    int j0 = (int)blockIdx.y * 4;
    int j_rem = ncols_dst - j0;
    if (j_rem > 4) j_rem = 4;
    bool valid = (row < nrows_x) && (j_rem > 0);

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    __shared__ uint32_t sm[NWAVES][276];
    __shared__ float s2[NWAVES][4][2];

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    if (valid) {
        const uint8_t* rb = reinterpret_cast<const uint8_t*>(x_base + (size_t)row * nb);
        int kb = lane >> 1;
        int part = lane & 1;

        int j1_idx = (j_rem > 1) ? (j0 + 1) : j0;
        int j2_idx = (j_rem > 2) ? (j0 + 2) : j0;
        int j3_idx = (j_rem > 3) ? (j0 + 3) : j0;

        for (int k0 = 0; k0 < nb; k0 += 32) {
            int k_cnt = (nb - k0 < 32) ? (nb - k0) : 32;
            uint32_t nbytes = (uint32_t)k_cnt * 34u;
            uintptr_t addr = reinterpret_cast<uintptr_t>(rb + (size_t)k0 * 34);
            uint32_t mis = (uint32_t)(addr & 15u);
            const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
            int nvec = (int)((mis + nbytes + 15u) >> 4);

            if (lane < nvec) reinterpret_cast<uint4*>(sm[wave])[lane] = src[lane];
            if (64 + lane < nvec) reinterpret_cast<uint4*>(sm[wave])[64 + lane] = src[64 + lane];
            __syncwarp();

            if (kb < k_cnt) {
                uint32_t v0, v1, v2, v3;
                float dx;
                unpack_q8_0_half(sm[wave], mis, kb, part, v0, v1, v2, v3, dx);

                {
                    const block_q8_1* yk = vy + (size_t)j0 * nb + (k0 + kb);
                    int4 u4 = *reinterpret_cast<const int4*>(yk->qs + (part << 4));
                    int s = dp4a_s8((int)v0, u4.x, 0);
                    s = dp4a_s8((int)v1, u4.y, s);
                    s = dp4a_s8((int)v2, u4.z, s);
                    s = dp4a_s8((int)v3, u4.w, s);
                    sum0 = fmaf(dx * __low2float(yk->ds), (float)s, sum0);
                }
                {
                    const block_q8_1* yk = vy + (size_t)j1_idx * nb + (k0 + kb);
                    int4 u4 = *reinterpret_cast<const int4*>(yk->qs + (part << 4));
                    int s = dp4a_s8((int)v0, u4.x, 0);
                    s = dp4a_s8((int)v1, u4.y, s);
                    s = dp4a_s8((int)v2, u4.z, s);
                    s = dp4a_s8((int)v3, u4.w, s);
                    sum1 = fmaf(dx * __low2float(yk->ds), (float)s, sum1);
                }
                {
                    const block_q8_1* yk = vy + (size_t)j2_idx * nb + (k0 + kb);
                    int4 u4 = *reinterpret_cast<const int4*>(yk->qs + (part << 4));
                    int s = dp4a_s8((int)v0, u4.x, 0);
                    s = dp4a_s8((int)v1, u4.y, s);
                    s = dp4a_s8((int)v2, u4.z, s);
                    s = dp4a_s8((int)v3, u4.w, s);
                    sum2 = fmaf(dx * __low2float(yk->ds), (float)s, sum2);
                }
                {
                    const block_q8_1* yk = vy + (size_t)j3_idx * nb + (k0 + kb);
                    int4 u4 = *reinterpret_cast<const int4*>(yk->qs + (part << 4));
                    int s = dp4a_s8((int)v0, u4.x, 0);
                    s = dp4a_s8((int)v1, u4.y, s);
                    s = dp4a_s8((int)v2, u4.z, s);
                    s = dp4a_s8((int)v3, u4.w, s);
                    sum3 = fmaf(dx * __low2float(yk->ds), (float)s, sum3);
                }
            }
        }
    }

    float r0 = w64_reduce_half(sum0);
    float r1 = w64_reduce_half(sum1);
    float r2 = w64_reduce_half(sum2);
    float r3 = w64_reduce_half(sum3);
    if (lane == 0) {
        s2[wave][0][0] = r0; s2[wave][1][0] = r1; s2[wave][2][0] = r2; s2[wave][3][0] = r3;
    }
    if (lane == 32) {
        s2[wave][0][1] = r0; s2[wave][1][1] = r1; s2[wave][2][1] = r2; s2[wave][3][1] = r3;
    }
    __syncthreads();
    if (valid && lane < j_rem) {
        dst_base[(size_t)(j0 + lane) * nrows_x + row] = s2[wave][lane][0] + s2[wave][lane][1];
    }
}

// Helper to unpack W fragment (w0, w1) and scale dx for block kb from sm_x
static __device__ __forceinline__ void unpack_w_mma(
    const uint32_t* __restrict__ sr,
    uint32_t my_mis,
    int kb,
    int grp,
    int32_t& w0,
    int32_t& w1,
    float& dx
) {
    uint32_t d_byte = my_mis + (uint32_t)kb * 34u;
    uint32_t dw = sr[d_byte >> 2];
    bool d_hi = (d_byte & 2u) != 0u;
    uint16_t d16 = d_hi ? (uint16_t)(dw >> 16) : (uint16_t)(dw & 0xFFFFu);
    dx = __half2float(*reinterpret_cast<const half*>(&d16));

    uint32_t q_byte0 = d_byte + 2u + (uint32_t)(grp << 2);
    uint32_t widx0 = q_byte0 >> 2;
    uint32_t widx1 = widx0 + 4u;
    if (!d_hi) {
        w0 = (int32_t)__builtin_mxc_byte_perm(sr[widx0 + 1], sr[widx0], 0x05040302);
        w1 = (int32_t)__builtin_mxc_byte_perm(sr[widx1 + 1], sr[widx1], 0x05040302);
    } else {
        w0 = (int32_t)sr[widx0];
        w1 = (int32_t)sr[widx1];
    }
}

// ============================================================================
// Path 4 (ncols_dst >= 6): Coalesced 128B/256B Burst Wave64 INT8 MMA Kernel
// - NWAVES = 2 (128 threads = 32 rows/CTA) -> < 16 KiB WSM, high CU/PEU occupancy
// - KB_STEP = 8 (COL_TILES=1): 16 threads/row = 256B contiguous burst per row,
//   only 12 K-iters for K=3072, paired-kb MMA issue to hide 20-cycle MMA latency!
// - KB_STEP = 4 (COL_TILES=2,4): 8 threads/row = 128B contiguous burst per row,
//   batched ct=0..COL_TILES-1 MMA issue before FP32 fmaf, <= 96 MTregs!
// ============================================================================
template <int COL_TILES, int KB_STEP>
static __global__ __launch_bounds__(128) void q8_0_mma_coalesced_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int nb,
    int ncols_dst
) {
    constexpr int NWAVES = 2;
    constexpr int BM_COLS = COL_TILES * 16;
    // Max uint4s per row: KB_STEP=8 -> 18 (72 u32s + 1 pad = 73); KB_STEP=4 -> 10 (40 u32s + 1 pad = 41)
    constexpr int MAX_VEC = (KB_STEP == 8) ? 18 : 10;
    constexpr int SM_X_STRIDE = MAX_VEC * 4 + 1;

    int m = 0;
    while (m < args.n_mats - 1 && blockIdx.x >= args.block_end[m]) ++m;
    uint32_t block0 = m > 0 ? args.block_end[m - 1] : 0;
    int nrows_x = (int)args.nrows[m];

    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int idx16 = lane & 15;
    int grp = lane >> 4; // 0..3

    int row_wave0 = (int)(blockIdx.x - block0) * (NWAVES * 16) + wave * 16;
    int col_cta0 = (int)blockIdx.y * BM_COLS;

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    __shared__ uint32_t sm_x[NWAVES][16][SM_X_STRIDE];
    __shared__ uint8_t  sm_mis[NWAVES][16];
    __shared__ int32_t  sm_yq[KB_STEP][BM_COLS][9];
    __shared__ float    sm_yd[KB_STEP][BM_COLS];

    float acc[COL_TILES][4];
    #pragma unroll
    for (int ct = 0; ct < COL_TILES; ++ct) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) acc[ct][v] = 0.0f;
    }

    for (int k0 = 0; k0 < nb; k0 += KB_STEP) {
        int k_cnt = (nb - k0 < KB_STEP) ? (nb - k0) : KB_STEP;
        uint32_t nbytes = (uint32_t)k_cnt * 34u;

        // 1. Coalesced burst load of X (block_q8_0) for this wave's 16 rows
        if constexpr (KB_STEP == 8) {
            // 16 threads per row -> 256B contiguous per load, 4 rows per step x 4 steps
            int t_load = lane & 15;
            int r_grp = lane >> 4; // 0..3
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int r_local = r_grp + ri * 4;
                int rr = row_wave0 + r_local;
                if (rr >= nrows_x) rr = nrows_x - 1;
                const uint8_t* ptr = reinterpret_cast<const uint8_t*>(x_base + (size_t)rr * nb + k0);
                uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
                uint32_t mis = (uint32_t)(addr & 15u);
                const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
                int nvec = (int)((mis + nbytes + 15u) >> 4); // max 18
                if (t_load == 0) sm_mis[wave][r_local] = (uint8_t)mis;

                if (t_load < nvec) {
                    uint4 g = src[t_load];
                    uint32_t* d = &sm_x[wave][r_local][t_load * 4];
                    d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = g.w;
                }
                if (t_load + 16 < nvec) {
                    uint4 g = src[t_load + 16];
                    uint32_t* d = &sm_x[wave][r_local][(t_load + 16) * 4];
                    d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = g.w;
                }
            }
        } else {
            // KB_STEP == 4: 8 threads per row -> 128B contiguous per load, 8 rows per step x 2 steps
            int t_load = lane & 7;
            int r_grp = lane >> 3; // 0..7
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                int r_local = r_grp + ri * 8;
                int rr = row_wave0 + r_local;
                if (rr >= nrows_x) rr = nrows_x - 1;
                const uint8_t* ptr = reinterpret_cast<const uint8_t*>(x_base + (size_t)rr * nb + k0);
                uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
                uint32_t mis = (uint32_t)(addr & 15u);
                const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
                int nvec = (int)((mis + nbytes + 15u) >> 4); // max 10
                if (t_load == 0) sm_mis[wave][r_local] = (uint8_t)mis;

                if (t_load < nvec) {
                    uint4 g = src[t_load];
                    uint32_t* d = &sm_x[wave][r_local][t_load * 4];
                    d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = g.w;
                }
                if (t_load + 8 < nvec) {
                    uint4 g = src[t_load + 8];
                    uint32_t* d = &sm_x[wave][r_local][(t_load + 8) * 4];
                    d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = g.w;
                }
            }
        }

        // 2. Load Y (block_q8_1) for CTA's BM_COLS columns x k_cnt blocks
        {
            constexpr int TOTAL_Y = KB_STEP * BM_COLS;
            #pragma unroll
            for (int idx = tid; idx < TOTAL_Y; idx += 128) {
                int kb = idx / BM_COLS;
                int c  = idx % BM_COLS;
                int col = col_cta0 + c;
                if (kb < k_cnt && col < ncols_dst) {
                    const block_q8_1* yk = vy + (size_t)col * nb + (k0 + kb);
                    sm_yd[kb][c] = __low2float(yk->ds);
                    int4 q0 = *reinterpret_cast<const int4*>(yk->qs);
                    int4 q1 = *reinterpret_cast<const int4*>(yk->qs + 16);
                    int32_t* dq = sm_yq[kb][c];
                    dq[0] = q0.x; dq[1] = q0.y; dq[2] = q0.z; dq[3] = q0.w;
                    dq[4] = q1.x; dq[5] = q1.y; dq[6] = q1.z; dq[7] = q1.w;
                } else {
                    sm_yd[kb][c] = 0.0f;
                    int32_t* dq = sm_yq[kb][c];
                    dq[0] = 0; dq[1] = 0; dq[2] = 0; dq[3] = 0;
                    dq[4] = 0; dq[5] = 0; dq[6] = 0; dq[7] = 0;
                }
            }
        }

        __syncthreads();

        uint32_t my_mis = (uint32_t)sm_mis[wave][idx16];
        const uint32_t* sr = sm_x[wave][idx16];

        if constexpr (COL_TILES == 1) {
            // Pair 2 consecutive kb blocks to overlap 4 MMAs and hide MMA latency
            int kb = 0;
            for (; kb + 1 < k_cnt; kb += 2) {
                int32_t w0_a, w1_a, w0_b, w1_b;
                float dx_a, dx_b;
                unpack_w_mma(sr, my_mis, kb,     grp, w0_a, w1_a, dx_a);
                unpack_w_mma(sr, my_mis, kb + 1, grp, w0_b, w1_b, dx_b);

                int32_t y0_a = sm_yq[kb][idx16][grp];
                int32_t y1_a = sm_yq[kb][idx16][4 + grp];
                int32_t y0_b = sm_yq[kb + 1][idx16][grp];
                int32_t y1_b = sm_yq[kb + 1][idx16][4 + grp];

                v4i sa = {0, 0, 0, 0};
                v4i sb = {0, 0, 0, 0};
                sa = __builtin_mxc_mma_16x16x16i8(y0_a, w0_a, sa);
                sb = __builtin_mxc_mma_16x16x16i8(y0_b, w0_b, sb);
                sa = __builtin_mxc_mma_16x16x16i8(y1_a, w1_a, sa);
                sb = __builtin_mxc_mma_16x16x16i8(y1_b, w1_b, sb);

                int c_base = grp << 2;
                acc[0][0] = fmaf(dx_a * sm_yd[kb][c_base + 0], (float)sa[0], acc[0][0]);
                acc[0][1] = fmaf(dx_a * sm_yd[kb][c_base + 1], (float)sa[1], acc[0][1]);
                acc[0][2] = fmaf(dx_a * sm_yd[kb][c_base + 2], (float)sa[2], acc[0][2]);
                acc[0][3] = fmaf(dx_a * sm_yd[kb][c_base + 3], (float)sa[3], acc[0][3]);

                acc[0][0] = fmaf(dx_b * sm_yd[kb + 1][c_base + 0], (float)sb[0], acc[0][0]);
                acc[0][1] = fmaf(dx_b * sm_yd[kb + 1][c_base + 1], (float)sb[1], acc[0][1]);
                acc[0][2] = fmaf(dx_b * sm_yd[kb + 1][c_base + 2], (float)sb[2], acc[0][2]);
                acc[0][3] = fmaf(dx_b * sm_yd[kb + 1][c_base + 3], (float)sb[3], acc[0][3]);
            }
            if (kb < k_cnt) {
                int32_t w0, w1;
                float dx;
                unpack_w_mma(sr, my_mis, kb, grp, w0, w1, dx);
                v4i sa = {0, 0, 0, 0};
                sa = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][idx16][grp], w0, sa);
                sa = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][idx16][4 + grp], w1, sa);
                int c_base = grp << 2;
                acc[0][0] = fmaf(dx * sm_yd[kb][c_base + 0], (float)sa[0], acc[0][0]);
                acc[0][1] = fmaf(dx * sm_yd[kb][c_base + 1], (float)sa[1], acc[0][1]);
                acc[0][2] = fmaf(dx * sm_yd[kb][c_base + 2], (float)sa[2], acc[0][2]);
                acc[0][3] = fmaf(dx * sm_yd[kb][c_base + 3], (float)sa[3], acc[0][3]);
            }
        } else {
            #pragma unroll 1
            for (int kb = 0; kb < k_cnt; ++kb) {
                int32_t w0, w1;
                float dx;
                unpack_w_mma(sr, my_mis, kb, grp, w0, w1, dx);

                v4i s[COL_TILES];
                #pragma unroll
                for (int ct = 0; ct < COL_TILES; ++ct) {
                    int y_c = ct * 16 + idx16;
                    s[ct] = {0, 0, 0, 0};
                    s[ct] = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][y_c][grp], w0, s[ct]);
                    s[ct] = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][y_c][4 + grp], w1, s[ct]);
                }
                #pragma unroll
                for (int ct = 0; ct < COL_TILES; ++ct) {
                    int c_base = ct * 16 + (grp << 2);
                    acc[ct][0] = fmaf(dx * sm_yd[kb][c_base + 0], (float)s[ct][0], acc[ct][0]);
                    acc[ct][1] = fmaf(dx * sm_yd[kb][c_base + 1], (float)s[ct][1], acc[ct][1]);
                    acc[ct][2] = fmaf(dx * sm_yd[kb][c_base + 2], (float)s[ct][2], acc[ct][2]);
                    acc[ct][3] = fmaf(dx * sm_yd[kb][c_base + 3], (float)s[ct][3], acc[ct][3]);
                }
            }
        }

        __syncthreads();
    }

    int row = row_wave0 + idx16;
    if (row < nrows_x) {
        #pragma unroll
        for (int ct = 0; ct < COL_TILES; ++ct) {
            int c_base = col_cta0 + ct * 16 + (grp << 2);
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                int col = c_base + v;
                if (col < ncols_dst) {
                    dst_base[(size_t)col * nrows_x + row] = acc[ct][v];
                }
            }
        }
    }
}

void launch_q8_0_mmvq_xcore(
    const void* const* h_x_ptrs,
    const int* h_nrows,
    float* const* h_dst_ptrs,
    const void* vy_q8_1,
    int n_mats, int K, int ncols_dst,
    cudaStream_t stream
) {
    if (n_mats <= 0 || ncols_dst <= 0 || K <= 0) return;
    const block_q8_1* vy = reinterpret_cast<const block_q8_1*>(vy_q8_1);
    int nb = K / 32;

    if (ncols_dst >= 6) {
        constexpr uint32_t ROWS_PER_CTA_MMA = 32;
        for (int m0 = 0; m0 < n_mats; m0 += 8) {
            int m_cnt = (n_mats - m0 < 8) ? (n_mats - m0) : 8;
            Q8GroupArgs args{};
            args.n_mats = m_cnt;
            uint32_t nblocks = 0;
            for (int m = 0; m < m_cnt; ++m) {
                args.x[m] = h_x_ptrs[m0 + m];
                args.dst[m] = h_dst_ptrs[m0 + m];
                args.nrows[m] = (uint32_t)h_nrows[m0 + m];
                nblocks += ((uint32_t)h_nrows[m0 + m] + (ROWS_PER_CTA_MMA - 1u)) / ROWS_PER_CTA_MMA;
                args.block_end[m] = nblocks;
            }
            if (nblocks == 0) continue;

            if (ncols_dst <= 16) {
                dim3 grid(nblocks, 1, 1);
                q8_0_mma_coalesced_kernel<1, 8><<<grid, 128, 0, stream>>>(args, vy, nb, ncols_dst);
            } else if (ncols_dst <= 32) {
                dim3 grid(nblocks, 1, 1);
                q8_0_mma_coalesced_kernel<2, 4><<<grid, 128, 0, stream>>>(args, vy, nb, ncols_dst);
            } else {
                uint32_t grid_y = ((uint32_t)ncols_dst + 63u) / 64u;
                dim3 grid(nblocks, grid_y, 1);
                q8_0_mma_coalesced_kernel<4, 4><<<grid, 128, 0, stream>>>(args, vy, nb, ncols_dst);
            }
        }
        return;
    }

    constexpr uint32_t ROWS_PER_CTA = 4;
    for (int m0 = 0; m0 < n_mats; m0 += 8) {
        int m_cnt = (n_mats - m0 < 8) ? (n_mats - m0) : 8;
        Q8GroupArgs args{};
        args.n_mats = m_cnt;
        uint32_t nblocks = 0;
        for (int m = 0; m < m_cnt; ++m) {
            args.x[m] = h_x_ptrs[m0 + m];
            args.dst[m] = h_dst_ptrs[m0 + m];
            args.nrows[m] = (uint32_t)h_nrows[m0 + m];
            nblocks += ((uint32_t)h_nrows[m0 + m] + (ROWS_PER_CTA - 1u)) / ROWS_PER_CTA;
            args.block_end[m] = nblocks;
        }
        if (nblocks == 0) continue;

        if (ncols_dst == 1) {
            q8_0_pipe_u4_j1_kernel<<<nblocks, 256, 0, stream>>>(args, vy, nb);
        } else if (ncols_dst == 2) {
            q8_0_group_nr2_kernel<2><<<nblocks, 128, 0, stream>>>(args, vy, nb);
        } else if (ncols_dst == 3) {
            q8_0_group_nr2_kernel<3><<<nblocks, 128, 0, stream>>>(args, vy, nb);
        } else {
            uint32_t grid_y = ((uint32_t)ncols_dst + 3u) / 4u;
            dim3 grid(nblocks, grid_y, 1);
            q8_0_grid_tile4_kernel<<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst);
        }
    }
}
