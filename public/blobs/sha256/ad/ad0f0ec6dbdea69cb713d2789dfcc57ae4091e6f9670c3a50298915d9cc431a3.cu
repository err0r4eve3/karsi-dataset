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
// Path 4a (6 <= ncols_dst <= 16): 32x16 CTA-Split-K 4-Wave Wave64 INT8 MMA
// Proven winner on Cases 3 (50.9x), 4 (2.32x), 5 (5.00x)!
// ============================================================================
static __global__ __launch_bounds__(256) void q8_0_mma_32x16_splitk_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int nb,
    int ncols_dst
) {
    constexpr int KB_STEP = 4;

    int m = 0;
    while (m < args.n_mats - 1 && blockIdx.x >= args.block_end[m]) ++m;
    uint32_t block0 = m > 0 ? args.block_end[m - 1] : 0;
    int nrows_x = (int)args.nrows[m];

    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int wave_r = wave >> 1;
    int wave_k = wave & 1;
    int idx16 = lane & 15;
    int grp = lane >> 4;

    int row_cta0 = (int)(blockIdx.x - block0) * 32;

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    union SharedMem {
        struct {
            uint32_t x[32][41];    // 5248 B
            int32_t  yq[4][16][9]; // 2304 B
            float    yd[4][16];    //  256 B
            uint8_t  mis[32];      //   32 B
        } s;                       // 7840 B (< 8 KiB!)
        float red[2][16][16];      // 2048 B
    };
    __shared__ SharedMem sm;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    int r_load = tid >> 3;
    int t_load = tid & 7;
    int rr_load = row_cta0 + r_load;
    if (rr_load >= nrows_x) rr_load = nrows_x - 1;
    const uint8_t* rb_load = reinterpret_cast<const uint8_t*>(x_base + (size_t)rr_load * nb);

    int r_idx = wave_r * 16 + idx16;
    int kb0 = wave_k * 2;
    int c_base = grp << 2;

    for (int k0 = 0; k0 < nb; k0 += KB_STEP) {
        int k_cnt = (nb - k0 < KB_STEP) ? (nb - k0) : KB_STEP;
        uint32_t nbytes = (uint32_t)k_cnt * 34u;

        {
            uintptr_t addr = reinterpret_cast<uintptr_t>(rb_load + (size_t)k0 * 34);
            uint32_t mis = (uint32_t)(addr & 15u);
            const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
            int nvec = (int)((mis + nbytes + 15u) >> 4);
            if (t_load == 0) sm.s.mis[r_load] = (uint8_t)mis;

            if (t_load < nvec) {
                uint4 g = src[t_load];
                uint32_t* d = &sm.s.x[r_load][t_load * 4];
                d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = g.w;
            }
            if (t_load + 8 < nvec) {
                uint4 g = src[t_load + 8];
                uint32_t* d = &sm.s.x[r_load][(t_load + 8) * 4];
                d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = g.w;
            }
        }

        if (tid < 64) {
            int kb = tid >> 4;
            int c  = tid & 15;
            if (kb < k_cnt && c < ncols_dst) {
                const block_q8_1* yk = vy + (size_t)c * nb + (k0 + kb);
                sm.s.yd[kb][c] = __low2float(yk->ds);
                int4 q0 = *reinterpret_cast<const int4*>(yk->qs);
                int4 q1 = *reinterpret_cast<const int4*>(yk->qs + 16);
                int32_t* dq = sm.s.yq[kb][c];
                dq[0] = q0.x; dq[1] = q0.y; dq[2] = q0.z; dq[3] = q0.w;
                dq[4] = q1.x; dq[5] = q1.y; dq[6] = q1.z; dq[7] = q1.w;
            } else {
                sm.s.yd[kb][c] = 0.0f;
                int32_t* dq = sm.s.yq[kb][c];
                dq[0] = 0; dq[1] = 0; dq[2] = 0; dq[3] = 0;
                dq[4] = 0; dq[5] = 0; dq[6] = 0; dq[7] = 0;
            }
        }

        __syncthreads();

        uint32_t my_mis = (uint32_t)sm.s.mis[r_idx];
        const uint32_t* sr = sm.s.x[r_idx];

        if (kb0 + 1 < k_cnt) {
            int32_t w0_a, w1_a, w0_b, w1_b;
            float dx_a, dx_b;
            unpack_w_mma(sr, my_mis, kb0,     grp, w0_a, w1_a, dx_a);
            unpack_w_mma(sr, my_mis, kb0 + 1, grp, w0_b, w1_b, dx_b);

            v4i sa = {0, 0, 0, 0};
            v4i sb = {0, 0, 0, 0};
            sa = __builtin_mxc_mma_16x16x16i8(sm.s.yq[kb0][idx16][grp],         w0_a, sa);
            sb = __builtin_mxc_mma_16x16x16i8(sm.s.yq[kb0 + 1][idx16][grp],     w0_b, sb);
            sa = __builtin_mxc_mma_16x16x16i8(sm.s.yq[kb0][idx16][4 + grp],     w1_a, sa);
            sb = __builtin_mxc_mma_16x16x16i8(sm.s.yq[kb0 + 1][idx16][4 + grp], w1_b, sb);

            acc0 = fmaf(dx_a * sm.s.yd[kb0][c_base + 0], (float)sa[0], acc0);
            acc1 = fmaf(dx_a * sm.s.yd[kb0][c_base + 1], (float)sa[1], acc1);
            acc2 = fmaf(dx_a * sm.s.yd[kb0][c_base + 2], (float)sa[2], acc2);
            acc3 = fmaf(dx_a * sm.s.yd[kb0][c_base + 3], (float)sa[3], acc3);

            acc0 = fmaf(dx_b * sm.s.yd[kb0 + 1][c_base + 0], (float)sb[0], acc0);
            acc1 = fmaf(dx_b * sm.s.yd[kb0 + 1][c_base + 1], (float)sb[1], acc1);
            acc2 = fmaf(dx_b * sm.s.yd[kb0 + 1][c_base + 2], (float)sb[2], acc2);
            acc3 = fmaf(dx_b * sm.s.yd[kb0 + 1][c_base + 3], (float)sb[3], acc3);
        } else if (kb0 < k_cnt) {
            int32_t w0, w1;
            float dx;
            unpack_w_mma(sr, my_mis, kb0, grp, w0, w1, dx);

            v4i sa = {0, 0, 0, 0};
            sa = __builtin_mxc_mma_16x16x16i8(sm.s.yq[kb0][idx16][grp],     w0, sa);
            sa = __builtin_mxc_mma_16x16x16i8(sm.s.yq[kb0][idx16][4 + grp], w1, sa);

            acc0 = fmaf(dx * sm.s.yd[kb0][c_base + 0], (float)sa[0], acc0);
            acc1 = fmaf(dx * sm.s.yd[kb0][c_base + 1], (float)sa[1], acc1);
            acc2 = fmaf(dx * sm.s.yd[kb0][c_base + 2], (float)sa[2], acc2);
            acc3 = fmaf(dx * sm.s.yd[kb0][c_base + 3], (float)sa[3], acc3);
        }

        __syncthreads();
    }

    if (wave_k == 1) {
        sm.red[wave_r][idx16][c_base + 0] = acc0;
        sm.red[wave_r][idx16][c_base + 1] = acc1;
        sm.red[wave_r][idx16][c_base + 2] = acc2;
        sm.red[wave_r][idx16][c_base + 3] = acc3;
    }
    __syncthreads();

    if (wave_k == 0) {
        int row = row_cta0 + wave_r * 16 + idx16;
        if (row < nrows_x) {
            if (c_base + 0 < ncols_dst) dst_base[(size_t)(c_base + 0) * nrows_x + row] = acc0 + sm.red[wave_r][idx16][c_base + 0];
            if (c_base + 1 < ncols_dst) dst_base[(size_t)(c_base + 1) * nrows_x + row] = acc1 + sm.red[wave_r][idx16][c_base + 1];
            if (c_base + 2 < ncols_dst) dst_base[(size_t)(c_base + 2) * nrows_x + row] = acc2 + sm.red[wave_r][idx16][c_base + 2];
            if (c_base + 3 < ncols_dst) dst_base[(size_t)(c_base + 3) * nrows_x + row] = acc3 + sm.red[wave_r][idx16][c_base + 3];
        }
    }
}

// ============================================================================
// Path 4b (17 <= ncols_dst <= 32): 32x32 2x2 Warp-Tiled 4-Wave INT8 MMA
// ============================================================================
static __global__ __launch_bounds__(256) void q8_0_mma_32x32_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int nb,
    int ncols_dst
) {
    constexpr int KB_STEP = 4;
    constexpr int BM_COLS = 32;

    int m = 0;
    while (m < args.n_mats - 1 && blockIdx.x >= args.block_end[m]) ++m;
    uint32_t block0 = m > 0 ? args.block_end[m - 1] : 0;
    int nrows_x = (int)args.nrows[m];

    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int wave_r = wave >> 1;
    int wave_c = wave & 1;
    int idx16 = lane & 15;
    int grp = lane >> 4;

    int row_cta0 = (int)(blockIdx.x - block0) * 32;
    int col_cta0 = (int)blockIdx.y * BM_COLS;

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    __shared__ uint32_t sm_x[32][41];
    __shared__ int32_t  sm_yq[KB_STEP][BM_COLS][9];
    __shared__ float    sm_yd[KB_STEP][BM_COLS];
    __shared__ uint8_t  sm_mis[32];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    int r_load = tid >> 3;
    int t_load = tid & 7;
    int rr_load = row_cta0 + r_load;
    if (rr_load >= nrows_x) rr_load = nrows_x - 1;
    const uint8_t* rb_load = reinterpret_cast<const uint8_t*>(x_base + (size_t)rr_load * nb);

    int r_idx = wave_r * 16 + idx16;
    int col_wave_off = wave_c * 16;

    for (int k0 = 0; k0 < nb; k0 += KB_STEP) {
        int k_cnt = (nb - k0 < KB_STEP) ? (nb - k0) : KB_STEP;
        uint32_t nbytes = (uint32_t)k_cnt * 34u;

        {
            uintptr_t addr = reinterpret_cast<uintptr_t>(rb_load + (size_t)k0 * 34);
            uint32_t mis = (uint32_t)(addr & 15u);
            const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
            int nvec = (int)((mis + nbytes + 15u) >> 4);
            if (t_load == 0) sm_mis[r_load] = (uint8_t)mis;

            if (t_load < nvec) {
                uint4 g = src[t_load];
                uint32_t* d = &sm_x[r_load][t_load * 4];
                d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = g.w;
            }
            if (t_load + 8 < nvec) {
                uint4 g = src[t_load + 8];
                uint32_t* d = &sm_x[r_load][(t_load + 8) * 4];
                d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = g.w;
            }
        }

        if (tid < 128) {
            int kb = tid >> 5;
            int c  = tid & 31;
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

        __syncthreads();

        uint32_t my_mis = (uint32_t)sm_mis[r_idx];
        const uint32_t* sr = sm_x[r_idx];

        #pragma unroll 1
        for (int kb = 0; kb < k_cnt; ++kb) {
            int32_t w0, w1;
            float dx;
            unpack_w_mma(sr, my_mis, kb, grp, w0, w1, dx);

            int y_c = col_wave_off + idx16;
            v4i s = {0, 0, 0, 0};
            s = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][y_c][grp],     w0, s);
            s = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][y_c][4 + grp], w1, s);

            int c_base = col_wave_off + (grp << 2);
            acc0 = fmaf(dx * sm_yd[kb][c_base + 0], (float)s[0], acc0);
            acc1 = fmaf(dx * sm_yd[kb][c_base + 1], (float)s[1], acc1);
            acc2 = fmaf(dx * sm_yd[kb][c_base + 2], (float)s[2], acc2);
            acc3 = fmaf(dx * sm_yd[kb][c_base + 3], (float)s[3], acc3);
        }

        __syncthreads();
    }

    int row = row_cta0 + wave_r * 16 + idx16;
    if (row < nrows_x) {
        int c_base = col_cta0 + col_wave_off + (grp << 2);
        if (c_base + 0 < ncols_dst) dst_base[(size_t)(c_base + 0) * nrows_x + row] = acc0;
        if (c_base + 1 < ncols_dst) dst_base[(size_t)(c_base + 1) * nrows_x + row] = acc1;
        if (c_base + 2 < ncols_dst) dst_base[(size_t)(c_base + 2) * nrows_x + row] = acc2;
        if (c_base + 3 < ncols_dst) dst_base[(size_t)(c_base + 3) * nrows_x + row] = acc3;
    }
}

// ============================================================================
// Path 4c (ncols_dst > 32): Proven 64x64 4-Wave Wave64 INT8 MMA (s0003: 9.20x!)
// 64 rows/CTA (4 waves x 16 rows) x 64 cols/CTA (COL_TILES=4) -> 2x Y reuse!
// ============================================================================
static __global__ __launch_bounds__(256) void q8_0_mma_64x64_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int nb,
    int ncols_dst
) {
    constexpr int NWAVES = 4;
    constexpr int KB_STEP = 4;
    constexpr int COL_TILES = 4;
    constexpr int BM_COLS = 64;

    int m = 0;
    while (m < args.n_mats - 1 && blockIdx.x >= args.block_end[m]) ++m;
    uint32_t block0 = m > 0 ? args.block_end[m - 1] : 0;
    int nrows_x = (int)args.nrows[m];

    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int idx16 = lane & 15;
    int grp = lane >> 4;

    int row_wave0 = (int)(blockIdx.x - block0) * (NWAVES * 16) + wave * 16;
    int col_cta0 = (int)blockIdx.y * BM_COLS;

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    __shared__ uint32_t sm_x[NWAVES][16][41];
    __shared__ uint8_t  sm_mis[NWAVES][16];
    __shared__ int32_t  sm_yq[KB_STEP][BM_COLS][9];
    __shared__ float    sm_yd[KB_STEP][BM_COLS];

    float acc[COL_TILES][4];
    #pragma unroll
    for (int ct = 0; ct < COL_TILES; ++ct) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) acc[ct][v] = 0.0f;
    }

    int r_load = lane >> 2;
    int t_load = lane & 3;
    int rr_load = row_wave0 + r_load;
    if (rr_load >= nrows_x) rr_load = nrows_x - 1;
    const uint8_t* rb_load = reinterpret_cast<const uint8_t*>(x_base + (size_t)rr_load * nb);

    for (int k0 = 0; k0 < nb; k0 += KB_STEP) {
        int k_cnt = (nb - k0 < KB_STEP) ? (nb - k0) : KB_STEP;
        uint32_t nbytes = (uint32_t)k_cnt * 34u;

        {
            uintptr_t addr = reinterpret_cast<uintptr_t>(rb_load + (size_t)k0 * 34);
            uint32_t mis = (uint32_t)(addr & 15u);
            const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
            int nvec = (int)((mis + nbytes + 15u) >> 4);
            if (t_load == 0) sm_mis[wave][r_load] = (uint8_t)mis;

            #pragma unroll
            for (int v = t_load; v < 10; v += 4) {
                if (v < nvec) {
                    uint4 g = src[v];
                    uint32_t* dst_sm = &sm_x[wave][r_load][v * 4];
                    dst_sm[0] = g.x;
                    dst_sm[1] = g.y;
                    dst_sm[2] = g.z;
                    dst_sm[3] = g.w;
                }
            }
        }

        {
            int kb = tid >> 6;
            int c  = tid & 63;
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

        __syncthreads();

        uint32_t my_mis = (uint32_t)sm_mis[wave][idx16];
        const uint32_t* sr = sm_x[wave][idx16];

        #pragma unroll
        for (int kb = 0; kb < KB_STEP; ++kb) {
            if (kb >= k_cnt) break;

            int32_t w0, w1;
            float dx;
            unpack_w_mma(sr, my_mis, kb, grp, w0, w1, dx);

            #pragma unroll
            for (int ct = 0; ct < COL_TILES; ++ct) {
                int y_c = ct * 16 + idx16;
                int32_t y0 = sm_yq[kb][y_c][grp];
                int32_t y1 = sm_yq[kb][y_c][4 + grp];

                v4i s = {0, 0, 0, 0};
                s = __builtin_mxc_mma_16x16x16i8(y0, w0, s);
                s = __builtin_mxc_mma_16x16x16i8(y1, w1, s);

                int c_base = ct * 16 + (grp << 2);
                acc[ct][0] = fmaf(dx * sm_yd[kb][c_base + 0], (float)s[0], acc[ct][0]);
                acc[ct][1] = fmaf(dx * sm_yd[kb][c_base + 1], (float)s[1], acc[ct][1]);
                acc[ct][2] = fmaf(dx * sm_yd[kb][c_base + 2], (float)s[2], acc[ct][2]);
                acc[ct][3] = fmaf(dx * sm_yd[kb][c_base + 3], (float)s[3], acc[ct][3]);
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

    if (ncols_dst > 32) {
        constexpr uint32_t ROWS_PER_CTA_64 = 64;
        for (int m0 = 0; m0 < n_mats; m0 += 8) {
            int m_cnt = (n_mats - m0 < 8) ? (n_mats - m0) : 8;
            Q8GroupArgs args{};
            args.n_mats = m_cnt;
            uint32_t nblocks = 0;
            for (int m = 0; m < m_cnt; ++m) {
                args.x[m] = h_x_ptrs[m0 + m];
                args.dst[m] = h_dst_ptrs[m0 + m];
                args.nrows[m] = (uint32_t)h_nrows[m0 + m];
                nblocks += ((uint32_t)h_nrows[m0 + m] + (ROWS_PER_CTA_64 - 1u)) / ROWS_PER_CTA_64;
                args.block_end[m] = nblocks;
            }
            if (nblocks == 0) continue;
            uint32_t grid_y = ((uint32_t)ncols_dst + 63u) / 64u;
            dim3 grid(nblocks, grid_y, 1);
            q8_0_mma_64x64_kernel<<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst);
        }
        return;
    }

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
                q8_0_mma_32x16_splitk_kernel<<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst);
            } else {
                dim3 grid(nblocks, 1, 1);
                q8_0_mma_32x32_kernel<<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst);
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
