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
// Path 1 (ncols_dst == 1): Zero-LDS Direct Global-Load 1-Block/Lane Wave64
// - 0 bytes shared memory, 0 bsm_bank_conflict, 0 __syncwarp()!
// - Each 32-lane half-wave handles NR=2 rows (16 rows/CTA with NWAVES=4)
// - Works for ANY even nb (K=768/nb=24, K=1536/nb=48, K=3072/nb=96!)
// ============================================================================
static __device__ __forceinline__ float eval_q8_0_block_direct(
    const uint8_t* __restrict__ rb,
    int ib,
    bool odd_blk,
    int4 y0,
    int4 y1,
    float yd
) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(rb + (size_t)ib * 34 - (odd_blk ? 2u : 0u));
    uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3];
    uint32_t w4 = p[4], w5 = p[5], w6 = p[6], w7 = p[7], w8 = p[8];
    uint16_t d16;
    int s;
    if (!odd_blk) {
        d16 = (uint16_t)(w0 & 0xFFFFu);
        s = dp4a_s8((int)__builtin_mxc_byte_perm(w1, w0, 0x05040302), y0.x, 0);
        s = dp4a_s8((int)__builtin_mxc_byte_perm(w2, w1, 0x05040302), y0.y, s);
        s = dp4a_s8((int)__builtin_mxc_byte_perm(w3, w2, 0x05040302), y0.z, s);
        s = dp4a_s8((int)__builtin_mxc_byte_perm(w4, w3, 0x05040302), y0.w, s);
        s = dp4a_s8((int)__builtin_mxc_byte_perm(w5, w4, 0x05040302), y1.x, s);
        s = dp4a_s8((int)__builtin_mxc_byte_perm(w6, w5, 0x05040302), y1.y, s);
        s = dp4a_s8((int)__builtin_mxc_byte_perm(w7, w6, 0x05040302), y1.z, s);
        s = dp4a_s8((int)__builtin_mxc_byte_perm(w8, w7, 0x05040302), y1.w, s);
    } else {
        d16 = (uint16_t)(w0 >> 16);
        s = dp4a_s8((int)w1, y0.x, 0);
        s = dp4a_s8((int)w2, y0.y, s);
        s = dp4a_s8((int)w3, y0.z, s);
        s = dp4a_s8((int)w4, y0.w, s);
        s = dp4a_s8((int)w5, y1.x, s);
        s = dp4a_s8((int)w6, y1.y, s);
        s = dp4a_s8((int)w7, y1.z, s);
        s = dp4a_s8((int)w8, y1.w, s);
    }
    float dx = __half2float(*reinterpret_cast<const half*>(&d16));
    return (dx * yd) * (float)s;
}

static __global__ __launch_bounds__(256) void q8_0_direct_j1_nr2_kernel(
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
    int hw = lane >> 5;       // 0 or 1
    int lane32 = lane & 31;   // 0..31

    int row0 = (int)(blockIdx.x - block0) * (NWAVES * 4) + wave * 4 + hw * 2;
    if (row0 >= nrows_x) return;
    bool valid1 = (row0 + 1 < nrows_x);

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    const uint8_t* rb0 = reinterpret_cast<const uint8_t*>(x_base + (size_t)row0 * nb);
    const uint8_t* rb1 = valid1 ? (rb0 + (size_t)nb * 34) : rb0;
    bool odd_blk = (lane32 & 1) != 0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int k0 = 0; k0 < nb; k0 += 32) {
        int ib = k0 + lane32;
        if (ib < nb) {
            const block_q8_1* yk = vy + ib;
            int4 y0 = *reinterpret_cast<const int4*>(yk->qs);
            int4 y1 = *reinterpret_cast<const int4*>(yk->qs + 16);
            float yd = __low2float(yk->ds);

            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(rb0 + (size_t)ib * 34 - (odd_blk ? 2u : 0u));
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(rb1 + (size_t)ib * 34 - (odd_blk ? 2u : 0u));

            uint32_t a0 = p0[0], a1 = p0[1], a2 = p0[2], a3 = p0[3];
            uint32_t a4 = p0[4], a5 = p0[5], a6 = p0[6], a7 = p0[7], a8 = p0[8];
            uint32_t b0 = p1[0], b1 = p1[1], b2 = p1[2], b3 = p1[3];
            uint32_t b4 = p1[4], b5 = p1[5], b6 = p1[6], b7 = p1[7], b8 = p1[8];

            if (!odd_blk) {
                uint16_t d16_0 = (uint16_t)(a0 & 0xFFFFu);
                float dx0 = __half2float(*reinterpret_cast<const half*>(&d16_0));
                int s0 = dp4a_s8((int)__builtin_mxc_byte_perm(a1, a0, 0x05040302), y0.x, 0);
                s0 = dp4a_s8((int)__builtin_mxc_byte_perm(a2, a1, 0x05040302), y0.y, s0);
                s0 = dp4a_s8((int)__builtin_mxc_byte_perm(a3, a2, 0x05040302), y0.z, s0);
                s0 = dp4a_s8((int)__builtin_mxc_byte_perm(a4, a3, 0x05040302), y0.w, s0);
                s0 = dp4a_s8((int)__builtin_mxc_byte_perm(a5, a4, 0x05040302), y1.x, s0);
                s0 = dp4a_s8((int)__builtin_mxc_byte_perm(a6, a5, 0x05040302), y1.y, s0);
                s0 = dp4a_s8((int)__builtin_mxc_byte_perm(a7, a6, 0x05040302), y1.z, s0);
                s0 = dp4a_s8((int)__builtin_mxc_byte_perm(a8, a7, 0x05040302), y1.w, s0);
                sum0 = fmaf(dx0 * yd, (float)s0, sum0);

                uint16_t d16_1 = (uint16_t)(b0 & 0xFFFFu);
                float dx1 = __half2float(*reinterpret_cast<const half*>(&d16_1));
                int s1 = dp4a_s8((int)__builtin_mxc_byte_perm(b1, b0, 0x05040302), y0.x, 0);
                s1 = dp4a_s8((int)__builtin_mxc_byte_perm(b2, b1, 0x05040302), y0.y, s1);
                s1 = dp4a_s8((int)__builtin_mxc_byte_perm(b3, b2, 0x05040302), y0.z, s1);
                s1 = dp4a_s8((int)__builtin_mxc_byte_perm(b4, b3, 0x05040302), y0.w, s1);
                s1 = dp4a_s8((int)__builtin_mxc_byte_perm(b5, b4, 0x05040302), y1.x, s1);
                s1 = dp4a_s8((int)__builtin_mxc_byte_perm(b6, b5, 0x05040302), y1.y, s1);
                s1 = dp4a_s8((int)__builtin_mxc_byte_perm(b7, b6, 0x05040302), y1.z, s1);
                s1 = dp4a_s8((int)__builtin_mxc_byte_perm(b8, b7, 0x05040302), y1.w, s1);
                sum1 = fmaf(dx1 * yd, (float)s1, sum1);
            } else {
                uint16_t d16_0 = (uint16_t)(a0 >> 16);
                float dx0 = __half2float(*reinterpret_cast<const half*>(&d16_0));
                int s0 = dp4a_s8((int)a1, y0.x, 0);
                s0 = dp4a_s8((int)a2, y0.y, s0);
                s0 = dp4a_s8((int)a3, y0.z, s0);
                s0 = dp4a_s8((int)a4, y0.w, s0);
                s0 = dp4a_s8((int)a5, y1.x, s0);
                s0 = dp4a_s8((int)a6, y1.y, s0);
                s0 = dp4a_s8((int)a7, y1.z, s0);
                s0 = dp4a_s8((int)a8, y1.w, s0);
                sum0 = fmaf(dx0 * yd, (float)s0, sum0);

                uint16_t d16_1 = (uint16_t)(b0 >> 16);
                float dx1 = __half2float(*reinterpret_cast<const half*>(&d16_1));
                int s1 = dp4a_s8((int)b1, y0.x, 0);
                s1 = dp4a_s8((int)b2, y0.y, s1);
                s1 = dp4a_s8((int)b3, y0.z, s1);
                s1 = dp4a_s8((int)b4, y0.w, s1);
                s1 = dp4a_s8((int)b5, y1.x, s1);
                s1 = dp4a_s8((int)b6, y1.y, s1);
                s1 = dp4a_s8((int)b7, y1.z, s1);
                s1 = dp4a_s8((int)b8, y1.w, s1);
                sum1 = fmaf(dx1 * yd, (float)s1, sum1);
            }
        }
    }

    float r0 = w64_reduce_half(sum0);
    float r1 = w64_reduce_half(sum1);
    if (lane32 == 0) {
        dst_base[row0] = r0;
        if (valid1) dst_base[row0 + 1] = r1;
    }
}

// ============================================================================
// Path 1b (ncols_dst == 1, K % 1024 == 0): 4-Row-Per-Wave Pipelined uint4 Wave64
// - 16 rows/CTA, 4x MLP (4 rows prefetched in flight), 4x Y reuse
// - Reuses sm[NWAVES][2][272] (8.7 KiB WSM) in ping-pong pairs (r0,r1)/(r2,r3)
// - Eliminates 75% of dw LDS reads via w0 reuse (even kb, part=0) + __shfl_sync
// ============================================================================
static __global__ __launch_bounds__(256) void q8_0_pipe_u4_j1_nr4_kernel(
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
    int row0 = (int)(blockIdx.x - block0) * (NWAVES * 4) + wave * 4;
    bool valid0 = (row0 < nrows_x);
    bool valid1 = (row0 + 1 < nrows_x);
    bool valid2 = (row0 + 2 < nrows_x);
    bool valid3 = (row0 + 3 < nrows_x);

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    __shared__ uint32_t sm[NWAVES][2][272];
    __shared__ float s2[NWAVES][4][2];

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    if (valid0) {
        const uint8_t* rb0 = reinterpret_cast<const uint8_t*>(x_base + (size_t)row0 * nb);
        const size_t row_bytes = (size_t)nb * 34;
        const uint8_t* rb1 = valid1 ? (rb0 + row_bytes) : rb0;
        const uint8_t* rb2 = valid2 ? (rb0 + row_bytes * 2) : rb0;
        const uint8_t* rb3 = valid3 ? (rb0 + row_bytes * 3) : rb0;

        int kb = lane >> 1;
        int part = lane & 1;
        bool odd_blk = (kb & 1) != 0;
        int widx = (kb * 34 + 2 + part * 16) >> 2;
        int d_widx = (kb * 34) >> 2;
        int even_lane = lane & ~1;

        bool aligned16 = ((((uintptr_t)rb0) & 15u) == 0u) && ((nb & 7) == 0);
        int nb_main = aligned16 ? (nb & ~31) : 0;

        if (nb_main > 0) {
            const uint4* src0 = reinterpret_cast<const uint4*>(rb0);
            const uint4* src1 = reinterpret_cast<const uint4*>(rb1);
            const uint4* src2 = reinterpret_cast<const uint4*>(rb2);
            const uint4* src3 = reinterpret_cast<const uint4*>(rb3);

            uint4 g0_0 = src0[lane];
            uint4 g1_0 = (lane < 4) ? src0[64 + lane] : make_uint4(0, 0, 0, 0);
            uint4 g0_1 = src1[lane];
            uint4 g1_1 = (lane < 4) ? src1[64 + lane] : make_uint4(0, 0, 0, 0);
            uint4 g0_2 = src2[lane];
            uint4 g1_2 = (lane < 4) ? src2[64 + lane] : make_uint4(0, 0, 0, 0);
            uint4 g0_3 = src3[lane];
            uint4 g1_3 = (lane < 4) ? src3[64 + lane] : make_uint4(0, 0, 0, 0);

            for (int k0 = 0; k0 < nb_main; k0 += 32) {
                const block_q8_1* yk = vy + (k0 + kb);
                int4 u4 = *reinterpret_cast<const int4*>(yk->qs + (part << 4));
                float yd = __low2float(yk->ds);

                int next_k0 = k0 + 32;

                // Pair 0: rows 0 & 1
                reinterpret_cast<uint4*>(sm[wave][0])[lane] = g0_0;
                if (lane < 4) reinterpret_cast<uint4*>(sm[wave][0])[64 + lane] = g1_0;
                reinterpret_cast<uint4*>(sm[wave][1])[lane] = g0_1;
                if (lane < 4) reinterpret_cast<uint4*>(sm[wave][1])[64 + lane] = g1_1;
                __syncwarp();

                if (next_k0 < nb_main) {
                    const uint4* nsrc0 = reinterpret_cast<const uint4*>(rb0 + (size_t)next_k0 * 34);
                    const uint4* nsrc1 = reinterpret_cast<const uint4*>(rb1 + (size_t)next_k0 * 34);
                    g0_0 = nsrc0[lane];
                    if (lane < 4) g1_0 = nsrc0[64 + lane];
                    g0_1 = nsrc1[lane];
                    if (lane < 4) g1_1 = nsrc1[64 + lane];
                }
                asm volatile("" ::: "memory");

                {
                    const uint32_t* sr = sm[wave][0];
                    uint32_t w0 = sr[widx], w1 = sr[widx + 1], w2 = sr[widx + 2], w3 = sr[widx + 3];
                    uint32_t v0, v1, v2, v3;
                    uint16_t d16 = 0;
                    if (!odd_blk) {
                        uint32_t w4 = sr[widx + 4];
                        v0 = __builtin_mxc_byte_perm(w1, w0, 0x05040302);
                        v1 = __builtin_mxc_byte_perm(w2, w1, 0x05040302);
                        v2 = __builtin_mxc_byte_perm(w3, w2, 0x05040302);
                        v3 = __builtin_mxc_byte_perm(w4, w3, 0x05040302);
                        if (part == 0) d16 = (uint16_t)(w0 & 0xFFFFu);
                    } else {
                        v0 = w0; v1 = w1; v2 = w2; v3 = w3;
                        if (part == 0) d16 = (uint16_t)(sr[d_widx] >> 16);
                    }
                    float dx = __half2float(*reinterpret_cast<const half*>(&d16));
                    dx = __shfl_sync(0xffffffffffffffffULL, dx, even_lane);
                    int s = dp4a_s8((int)v0, u4.x, 0);
                    s = dp4a_s8((int)v1, u4.y, s);
                    s = dp4a_s8((int)v2, u4.z, s);
                    s = dp4a_s8((int)v3, u4.w, s);
                    sum0 = fmaf(dx * yd, (float)s, sum0);
                }
                {
                    const uint32_t* sr = sm[wave][1];
                    uint32_t w0 = sr[widx], w1 = sr[widx + 1], w2 = sr[widx + 2], w3 = sr[widx + 3];
                    uint32_t v0, v1, v2, v3;
                    uint16_t d16 = 0;
                    if (!odd_blk) {
                        uint32_t w4 = sr[widx + 4];
                        v0 = __builtin_mxc_byte_perm(w1, w0, 0x05040302);
                        v1 = __builtin_mxc_byte_perm(w2, w1, 0x05040302);
                        v2 = __builtin_mxc_byte_perm(w3, w2, 0x05040302);
                        v3 = __builtin_mxc_byte_perm(w4, w3, 0x05040302);
                        if (part == 0) d16 = (uint16_t)(w0 & 0xFFFFu);
                    } else {
                        v0 = w0; v1 = w1; v2 = w2; v3 = w3;
                        if (part == 0) d16 = (uint16_t)(sr[d_widx] >> 16);
                    }
                    float dx = __half2float(*reinterpret_cast<const half*>(&d16));
                    dx = __shfl_sync(0xffffffffffffffffULL, dx, even_lane);
                    int s = dp4a_s8((int)v0, u4.x, 0);
                    s = dp4a_s8((int)v1, u4.y, s);
                    s = dp4a_s8((int)v2, u4.z, s);
                    s = dp4a_s8((int)v3, u4.w, s);
                    sum1 = fmaf(dx * yd, (float)s, sum1);
                }
                __syncwarp();

                // Pair 1: rows 2 & 3
                reinterpret_cast<uint4*>(sm[wave][0])[lane] = g0_2;
                if (lane < 4) reinterpret_cast<uint4*>(sm[wave][0])[64 + lane] = g1_2;
                reinterpret_cast<uint4*>(sm[wave][1])[lane] = g0_3;
                if (lane < 4) reinterpret_cast<uint4*>(sm[wave][1])[64 + lane] = g1_3;
                __syncwarp();

                if (next_k0 < nb_main) {
                    const uint4* nsrc2 = reinterpret_cast<const uint4*>(rb2 + (size_t)next_k0 * 34);
                    const uint4* nsrc3 = reinterpret_cast<const uint4*>(rb3 + (size_t)next_k0 * 34);
                    g0_2 = nsrc2[lane];
                    if (lane < 4) g1_2 = nsrc2[64 + lane];
                    g0_3 = nsrc3[lane];
                    if (lane < 4) g1_3 = nsrc3[64 + lane];
                }
                asm volatile("" ::: "memory");

                {
                    const uint32_t* sr = sm[wave][0];
                    uint32_t w0 = sr[widx], w1 = sr[widx + 1], w2 = sr[widx + 2], w3 = sr[widx + 3];
                    uint32_t v0, v1, v2, v3;
                    uint16_t d16 = 0;
                    if (!odd_blk) {
                        uint32_t w4 = sr[widx + 4];
                        v0 = __builtin_mxc_byte_perm(w1, w0, 0x05040302);
                        v1 = __builtin_mxc_byte_perm(w2, w1, 0x05040302);
                        v2 = __builtin_mxc_byte_perm(w3, w2, 0x05040302);
                        v3 = __builtin_mxc_byte_perm(w4, w3, 0x05040302);
                        if (part == 0) d16 = (uint16_t)(w0 & 0xFFFFu);
                    } else {
                        v0 = w0; v1 = w1; v2 = w2; v3 = w3;
                        if (part == 0) d16 = (uint16_t)(sr[d_widx] >> 16);
                    }
                    float dx = __half2float(*reinterpret_cast<const half*>(&d16));
                    dx = __shfl_sync(0xffffffffffffffffULL, dx, even_lane);
                    int s = dp4a_s8((int)v0, u4.x, 0);
                    s = dp4a_s8((int)v1, u4.y, s);
                    s = dp4a_s8((int)v2, u4.z, s);
                    s = dp4a_s8((int)v3, u4.w, s);
                    sum2 = fmaf(dx * yd, (float)s, sum2);
                }
                {
                    const uint32_t* sr = sm[wave][1];
                    uint32_t w0 = sr[widx], w1 = sr[widx + 1], w2 = sr[widx + 2], w3 = sr[widx + 3];
                    uint32_t v0, v1, v2, v3;
                    uint16_t d16 = 0;
                    if (!odd_blk) {
                        uint32_t w4 = sr[widx + 4];
                        v0 = __builtin_mxc_byte_perm(w1, w0, 0x05040302);
                        v1 = __builtin_mxc_byte_perm(w2, w1, 0x05040302);
                        v2 = __builtin_mxc_byte_perm(w3, w2, 0x05040302);
                        v3 = __builtin_mxc_byte_perm(w4, w3, 0x05040302);
                        if (part == 0) d16 = (uint16_t)(w0 & 0xFFFFu);
                    } else {
                        v0 = w0; v1 = w1; v2 = w2; v3 = w3;
                        if (part == 0) d16 = (uint16_t)(sr[d_widx] >> 16);
                    }
                    float dx = __half2float(*reinterpret_cast<const half*>(&d16));
                    dx = __shfl_sync(0xffffffffffffffffULL, dx, even_lane);
                    int s = dp4a_s8((int)v0, u4.x, 0);
                    s = dp4a_s8((int)v1, u4.y, s);
                    s = dp4a_s8((int)v2, u4.z, s);
                    s = dp4a_s8((int)v3, u4.w, s);
                    sum3 = fmaf(dx * yd, (float)s, sum3);
                }
                __syncwarp();
            }
        }

        for (int ib = nb_main + kb; ib < nb; ib += 32) {
            const block_q8_1& by = vy[ib];
            float yd = __low2float(by.ds);
            const int8_t* yq = by.qs + (part << 4);
            auto eval_scalar = [&](int r_off, float& acc) __attribute__((always_inline)) {
                const block_q8_0& bx = x_base[(size_t)(row0 + r_off) * nb + ib];
                float dx = __half2float(bx.d);
                const int8_t* xq = bx.qs + (part << 4);
                int s = 0;
                #pragma unroll
                for (int u = 0; u < 16; ++u) s += (int)xq[u] * (int)yq[u];
                acc = fmaf(dx * yd, (float)s, acc);
            };
            eval_scalar(0, sum0);
            if (valid1) eval_scalar(1, sum1);
            if (valid2) eval_scalar(2, sum2);
            if (valid3) eval_scalar(3, sum3);
        }

        float r0 = w64_reduce_half(sum0);
        float r1 = w64_reduce_half(sum1);
        float r2 = w64_reduce_half(sum2);
        float r3 = w64_reduce_half(sum3);
        if (lane == 0)  { s2[wave][0][0] = r0; s2[wave][1][0] = r1; s2[wave][2][0] = r2; s2[wave][3][0] = r3; }
        if (lane == 32) { s2[wave][0][1] = r0; s2[wave][1][1] = r1; s2[wave][2][1] = r2; s2[wave][3][1] = r3; }
        __syncwarp();
        if (lane == 0) dst_base[row0] = s2[wave][0][0] + s2[wave][0][1];
        if (lane == 1 && valid1) dst_base[row0 + 1] = s2[wave][1][0] + s2[wave][1][1];
        if (lane == 2 && valid2) dst_base[row0 + 2] = s2[wave][2][0] + s2[wave][2][1];
        if (lane == 3 && valid3) dst_base[row0 + 3] = s2[wave][3][0] + s2[wave][3][1];
    }
}

// ============================================================================
// Path 1b-orig (ncols_dst == 1, K % 1024 == 0): Exact baseline 2-Row-Per-Wave
// ============================================================================
static __global__ __launch_bounds__(256) void q8_0_pipe_u4_j1_nr2_kernel(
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
    int row0 = (int)(blockIdx.x - block0) * (NWAVES * 2) + wave * 2;
    bool valid0 = (row0 < nrows_x);
    bool valid1 = (row0 + 1 < nrows_x);

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    __shared__ uint32_t sm[NWAVES][2][272];
    __shared__ float s2[NWAVES][2][2];

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if (valid0) {
        const uint8_t* rb0 = reinterpret_cast<const uint8_t*>(x_base + (size_t)row0 * nb);
        const uint8_t* rb1 = valid1 ? (rb0 + (size_t)nb * 34) : rb0;

        int kb = lane >> 1;
        int part = lane & 1;
        bool odd_blk = (kb & 1) != 0;
        int widx = (kb * 34 + 2 + part * 16) >> 2;
        int d_widx = (kb * 34) >> 2;

        bool aligned16 = ((((uintptr_t)rb0) & 15u) == 0u) && ((nb & 7) == 0);
        int nb_main = aligned16 ? (nb & ~31) : 0;

        if (nb_main > 0) {
            const uint4* src0 = reinterpret_cast<const uint4*>(rb0);
            const uint4* src1 = reinterpret_cast<const uint4*>(rb1);
            uint4 g0_a = src0[lane];
            uint4 g1_a = (lane < 4) ? src0[64 + lane] : make_uint4(0, 0, 0, 0);
            uint4 g0_b = src1[lane];
            uint4 g1_b = (lane < 4) ? src1[64 + lane] : make_uint4(0, 0, 0, 0);

            for (int k0 = 0; k0 < nb_main; k0 += 32) {
                reinterpret_cast<uint4*>(sm[wave][0])[lane] = g0_a;
                if (lane < 4) reinterpret_cast<uint4*>(sm[wave][0])[64 + lane] = g1_a;
                reinterpret_cast<uint4*>(sm[wave][1])[lane] = g0_b;
                if (lane < 4) reinterpret_cast<uint4*>(sm[wave][1])[64 + lane] = g1_b;
                __syncwarp();

                int next_k0 = k0 + 32;
                if (next_k0 < nb_main) {
                    const uint4* nsrc0 = reinterpret_cast<const uint4*>(rb0 + (size_t)next_k0 * 34);
                    const uint4* nsrc1 = reinterpret_cast<const uint4*>(rb1 + (size_t)next_k0 * 34);
                    g0_a = nsrc0[lane];
                    if (lane < 4) g1_a = nsrc0[64 + lane];
                    g0_b = nsrc1[lane];
                    if (lane < 4) g1_b = nsrc1[64 + lane];
                }
                asm volatile("" ::: "memory");

                const block_q8_1* yk = vy + (k0 + kb);
                int4 u4 = *reinterpret_cast<const int4*>(yk->qs + (part << 4));
                float yd = __low2float(yk->ds);

                {
                    const uint32_t* sr = sm[wave][0];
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
                    int s = dp4a_s8((int)v0, u4.x, 0);
                    s = dp4a_s8((int)v1, u4.y, s);
                    s = dp4a_s8((int)v2, u4.z, s);
                    s = dp4a_s8((int)v3, u4.w, s);
                    sum0 = fmaf(dx * yd, (float)s, sum0);
                }
                {
                    const uint32_t* sr = sm[wave][1];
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
                    int s = dp4a_s8((int)v0, u4.x, 0);
                    s = dp4a_s8((int)v1, u4.y, s);
                    s = dp4a_s8((int)v2, u4.z, s);
                    s = dp4a_s8((int)v3, u4.w, s);
                    sum1 = fmaf(dx * yd, (float)s, sum1);
                }
            }
        }

        for (int ib = nb_main + kb; ib < nb; ib += 32) {
            const block_q8_1& by = vy[ib];
            float yd = __low2float(by.ds);
            const int8_t* yq = by.qs + (part << 4);
            {
                const block_q8_0& bx = x_base[(size_t)row0 * nb + ib];
                float dx = __half2float(bx.d);
                const int8_t* xq = bx.qs + (part << 4);
                int s = 0;
                #pragma unroll
                for (int u = 0; u < 16; ++u) s += (int)xq[u] * (int)yq[u];
                sum0 = fmaf(dx * yd, (float)s, sum0);
            }
            if (valid1) {
                const block_q8_0& bx = x_base[(size_t)(row0 + 1) * nb + ib];
                float dx = __half2float(bx.d);
                const int8_t* xq = bx.qs + (part << 4);
                int s = 0;
                #pragma unroll
                for (int u = 0; u < 16; ++u) s += (int)xq[u] * (int)yq[u];
                sum1 = fmaf(dx * yd, (float)s, sum1);
            }
        }

        float r0 = w64_reduce_half(sum0);
        float r1 = w64_reduce_half(sum1);
        if (lane == 0)  { s2[wave][0][0] = r0; s2[wave][1][0] = r1; }
        if (lane == 32) { s2[wave][0][1] = r0; s2[wave][1][1] = r1; }
        __syncwarp();
        if (lane == 0) dst_base[row0] = s2[wave][0][0] + s2[wave][0][1];
        if (lane == 1 && valid1) dst_base[row0 + 1] = s2[wave][1][0] + s2[wave][1][1];
    }
}

// ============================================================================
// Path 1c (ncols_dst == 1, K % 256 == 0, K >= 1024, K % 1024 != 0):
// Pipelined uint4+dp4a with overlapped vectorized tail (c4: K=1536, nb=48!)
// ============================================================================
static __global__ __launch_bounds__(256) void q8_0_pipe_u4_j1_nr2_rem_kernel(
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
    int row0 = (int)(blockIdx.x - block0) * (NWAVES * 2) + wave * 2;
    bool valid0 = (row0 < nrows_x);
    bool valid1 = (row0 + 1 < nrows_x);

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    __shared__ uint32_t sm[NWAVES][2][272];
    __shared__ float s2[NWAVES][2][2];

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if (valid0) {
        const uint8_t* rb0 = reinterpret_cast<const uint8_t*>(x_base + (size_t)row0 * nb);
        const uint8_t* rb1 = valid1 ? (rb0 + (size_t)nb * 34) : rb0;

        int kb = lane >> 1;
        int part = lane & 1;
        bool odd_blk = (kb & 1) != 0;
        int widx = (kb * 34 + 2 + part * 16) >> 2;
        int d_widx = (kb * 34) >> 2;

        bool aligned16 = ((((uintptr_t)rb0) & 15u) == 0u) && ((nb & 7) == 0);
        int nb_main = aligned16 ? (nb & ~31) : 0;
        int nb_rem  = aligned16 ? (nb & 31) : 0;
        int tail_nvec = (nb_rem * 34) >> 4; // <= 51 < 64

        auto eval_tile = [&](int k0) __attribute__((always_inline)) {
            const block_q8_1* yk = vy + (k0 + kb);
            int4 u4 = *reinterpret_cast<const int4*>(yk->qs + (part << 4));
            float yd = __low2float(yk->ds);

            {
                const uint32_t* sr = sm[wave][0];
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
                int s = dp4a_s8((int)v0, u4.x, 0);
                s = dp4a_s8((int)v1, u4.y, s);
                s = dp4a_s8((int)v2, u4.z, s);
                s = dp4a_s8((int)v3, u4.w, s);
                sum0 = fmaf(dx * yd, (float)s, sum0);
            }
            {
                const uint32_t* sr = sm[wave][1];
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
                int s = dp4a_s8((int)v0, u4.x, 0);
                s = dp4a_s8((int)v1, u4.y, s);
                s = dp4a_s8((int)v2, u4.z, s);
                s = dp4a_s8((int)v3, u4.w, s);
                sum1 = fmaf(dx * yd, (float)s, sum1);
            }
        };

        if (nb_main > 0) {
            const uint4* src0 = reinterpret_cast<const uint4*>(rb0);
            const uint4* src1 = reinterpret_cast<const uint4*>(rb1);
            uint4 g0_a = src0[lane];
            uint4 g1_a = (lane < 4) ? src0[64 + lane] : make_uint4(0, 0, 0, 0);
            uint4 g0_b = src1[lane];
            uint4 g1_b = (lane < 4) ? src1[64 + lane] : make_uint4(0, 0, 0, 0);

            for (int k0 = 0; k0 < nb_main; k0 += 32) {
                reinterpret_cast<uint4*>(sm[wave][0])[lane] = g0_a;
                if (lane < 4) reinterpret_cast<uint4*>(sm[wave][0])[64 + lane] = g1_a;
                reinterpret_cast<uint4*>(sm[wave][1])[lane] = g0_b;
                if (lane < 4) reinterpret_cast<uint4*>(sm[wave][1])[64 + lane] = g1_b;
                __syncwarp();

                int next_k0 = k0 + 32;
                if (next_k0 < nb_main) {
                    const uint4* nsrc0 = reinterpret_cast<const uint4*>(rb0 + (size_t)next_k0 * 34);
                    const uint4* nsrc1 = reinterpret_cast<const uint4*>(rb1 + (size_t)next_k0 * 34);
                    g0_a = nsrc0[lane];
                    if (lane < 4) g1_a = nsrc0[64 + lane];
                    g0_b = nsrc1[lane];
                    if (lane < 4) g1_b = nsrc1[64 + lane];
                } else if (nb_rem > 0 && lane < tail_nvec) {
                    const uint4* nsrc0 = reinterpret_cast<const uint4*>(rb0 + (size_t)next_k0 * 34);
                    const uint4* nsrc1 = reinterpret_cast<const uint4*>(rb1 + (size_t)next_k0 * 34);
                    g0_a = nsrc0[lane];
                    g0_b = nsrc1[lane];
                }
                asm volatile("" ::: "memory");

                eval_tile(k0);
            }

            if (nb_rem > 0) {
                if (lane < tail_nvec) {
                    reinterpret_cast<uint4*>(sm[wave][0])[lane] = g0_a;
                    reinterpret_cast<uint4*>(sm[wave][1])[lane] = g0_b;
                }
                __syncwarp();
                if (kb < nb_rem) {
                    eval_tile(nb_main);
                }
            }
        }

        int nb_done = aligned16 ? nb : 0;
        for (int ib = nb_done + kb; ib < nb; ib += 32) {
            const block_q8_1& by = vy[ib];
            float yd = __low2float(by.ds);
            const int8_t* yq = by.qs + (part << 4);
            {
                const block_q8_0& bx = x_base[(size_t)row0 * nb + ib];
                float dx = __half2float(bx.d);
                const int8_t* xq = bx.qs + (part << 4);
                int s = 0;
                #pragma unroll
                for (int u = 0; u < 16; ++u) s += (int)xq[u] * (int)yq[u];
                sum0 = fmaf(dx * yd, (float)s, sum0);
            }
            if (valid1) {
                const block_q8_0& bx = x_base[(size_t)(row0 + 1) * nb + ib];
                float dx = __half2float(bx.d);
                const int8_t* xq = bx.qs + (part << 4);
                int s = 0;
                #pragma unroll
                for (int u = 0; u < 16; ++u) s += (int)xq[u] * (int)yq[u];
                sum1 = fmaf(dx * yd, (float)s, sum1);
            }
        }

        float r0 = w64_reduce_half(sum0);
        float r1 = w64_reduce_half(sum1);
        if (lane == 0)  { s2[wave][0][0] = r0; s2[wave][1][0] = r1; }
        if (lane == 32) { s2[wave][0][1] = r0; s2[wave][1][1] = r1; }
        __syncwarp();
        if (lane == 0) dst_base[row0] = s2[wave][0][0] + s2[wave][0][1];
        if (lane == 1 && valid1) dst_base[row0 + 1] = s2[wave][1][0] + s2[wave][1][1];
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

// ============================================================================
// Path 4a (6 <= ncols_dst <= 16): Lean 80-MTreg 16x16 4-Wave K-Split MMA
// - KB_STEP=8, 16 threads/row (256B coalesced), 128-bit uint4 LDS writes!
// - 10,000 B WSM (6 CTAs/CU!), float4 sm_yd loads
// - Grid Split-K=4 (USE_ATOMIC=true) saturates 56 CUs on c4 (192 CTAs!)
// ============================================================================
template <bool USE_ATOMIC>
static __global__ __launch_bounds__(256) void q8_0_mma_16x16_splitk4_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int nb,
    int ncols_dst,
    int nb_per_split
) {
    constexpr int KB_STEP = 8;

    int k_start = USE_ATOMIC ? ((int)blockIdx.z * nb_per_split) : 0;
    int k_end = USE_ATOMIC ? ((k_start + nb_per_split < nb) ? (k_start + nb_per_split) : nb) : nb;
    if (k_start >= k_end) return;

    int m = 0;
    while (m < args.n_mats - 1 && blockIdx.x >= args.block_end[m]) ++m;
    uint32_t block0 = m > 0 ? args.block_end[m - 1] : 0;
    int nrows_x = (int)args.nrows[m];

    int tid = threadIdx.x;
    int wave = tid >> 6; // 0..3
    int lane = tid & 63;
    int idx16 = lane & 15;
    int grp = lane >> 4; // 0..3

    int row_cta0 = (int)(blockIdx.x - block0) * 16;

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    union SharedMem {
        struct {
            uint4    x_u4[16][19]; // 4864 B (16B-aligned -> 128-bit ds_write_b128!)
            int32_t  yq[8][16][9]; // 4608 B
            float4   yd_f4[8][4];  //  512 B (16B-aligned -> float4 loads!)
            uint8_t  mis[16];      //   16 B
        } s;                       // 10,000 B (< 10 KiB -> 6 CTAs/CU!)
        float red[3][16][16];      // 3072 B
    };
    __shared__ SharedMem sm;
    uint32_t (*sm_x)[76] = reinterpret_cast<uint32_t (*)[76]>(sm.s.x_u4);
    float (*sm_yd)[16] = reinterpret_cast<float (*)[16]>(sm.s.yd_f4);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    int r_load = tid >> 4; // 0..15
    int t_load = tid & 15; // 0..15
    int rr_load = row_cta0 + r_load;
    if (rr_load >= nrows_x) rr_load = nrows_x - 1;
    const uint8_t* rb_load = reinterpret_cast<const uint8_t*>(x_base + (size_t)rr_load * nb);

    int kb_y = tid >> 4;
    int c_y  = tid & 15;

    uint4 px0 = make_uint4(0, 0, 0, 0), px1 = make_uint4(0, 0, 0, 0);
    uint32_t pmis = 0;
    int pnvec = 0;
    int4 py0 = make_int4(0, 0, 0, 0), py1 = make_int4(0, 0, 0, 0);
    float pyd = 0.0f;

    {
        int k_cnt = (k_end - k_start < KB_STEP) ? (k_end - k_start) : KB_STEP;
        uint32_t nbytes = (uint32_t)k_cnt * 34u;
        uintptr_t addr = reinterpret_cast<uintptr_t>(rb_load + (size_t)k_start * 34);
        pmis = (uint32_t)(addr & 15u);
        const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
        pnvec = (int)((pmis + nbytes + 15u) >> 4);
        if (t_load < pnvec) px0 = src[t_load];
        if (t_load + 16 < pnvec) px1 = src[t_load + 16];

        if (tid < 128 && kb_y < k_cnt && c_y < ncols_dst) {
            const block_q8_1* yk = vy + (size_t)c_y * nb + (k_start + kb_y);
            pyd = __low2float(yk->ds);
            py0 = *reinterpret_cast<const int4*>(yk->qs);
            py1 = *reinterpret_cast<const int4*>(yk->qs + 16);
        }
    }

    int kb0 = wave * 2;
    int c_base = grp << 2;

    for (int k0 = k_start; k0 < k_end; k0 += KB_STEP) {
        int k_cnt = (k_end - k0 < KB_STEP) ? (k_end - k0) : KB_STEP;

        if (t_load == 0) sm.s.mis[r_load] = (uint8_t)pmis;
        if (t_load < pnvec) sm.s.x_u4[r_load][t_load] = px0;
        if (t_load + 16 < pnvec) sm.s.x_u4[r_load][t_load + 16] = px1;
        if (tid < 128) {
            sm_yd[kb_y][c_y] = pyd;
            int32_t* dq = sm.s.yq[kb_y][c_y];
            dq[0] = py0.x; dq[1] = py0.y; dq[2] = py0.z; dq[3] = py0.w;
            dq[4] = py1.x; dq[5] = py1.y; dq[6] = py1.z; dq[7] = py1.w;
        }

        __syncthreads();

        int next_k0 = k0 + KB_STEP;
        if (next_k0 < k_end) {
            int nk_cnt = (k_end - next_k0 < KB_STEP) ? (k_end - next_k0) : KB_STEP;
            uint32_t nbytes = (uint32_t)nk_cnt * 34u;
            uintptr_t addr = reinterpret_cast<uintptr_t>(rb_load + (size_t)next_k0 * 34);
            pmis = (uint32_t)(addr & 15u);
            const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
            pnvec = (int)((pmis + nbytes + 15u) >> 4);
            if (t_load < pnvec) px0 = src[t_load];
            if (t_load + 16 < pnvec) px1 = src[t_load + 16];

            if (tid < 128) {
                if (kb_y < nk_cnt && c_y < ncols_dst) {
                    const block_q8_1* yk = vy + (size_t)c_y * nb + (next_k0 + kb_y);
                    pyd = __low2float(yk->ds);
                    py0 = *reinterpret_cast<const int4*>(yk->qs);
                    py1 = *reinterpret_cast<const int4*>(yk->qs + 16);
                } else {
                    pyd = 0.0f;
                    py0 = make_int4(0, 0, 0, 0);
                    py1 = make_int4(0, 0, 0, 0);
                }
            }
        }
        asm volatile("" ::: "memory");

        uint32_t my_mis = (uint32_t)sm.s.mis[idx16];
        const uint32_t* sr = sm_x[idx16];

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

            float4 yda = sm.s.yd_f4[kb0][grp];
            float4 ydb = sm.s.yd_f4[kb0 + 1][grp];
            acc0 = fmaf(dx_a * yda.x, (float)sa[0], acc0);
            acc1 = fmaf(dx_a * yda.y, (float)sa[1], acc1);
            acc2 = fmaf(dx_a * yda.z, (float)sa[2], acc2);
            acc3 = fmaf(dx_a * yda.w, (float)sa[3], acc3);

            acc0 = fmaf(dx_b * ydb.x, (float)sb[0], acc0);
            acc1 = fmaf(dx_b * ydb.y, (float)sb[1], acc1);
            acc2 = fmaf(dx_b * ydb.z, (float)sb[2], acc2);
            acc3 = fmaf(dx_b * ydb.w, (float)sb[3], acc3);
        } else if (kb0 < k_cnt) {
            int32_t w0, w1;
            float dx;
            unpack_w_mma(sr, my_mis, kb0, grp, w0, w1, dx);

            v4i sa = {0, 0, 0, 0};
            sa = __builtin_mxc_mma_16x16x16i8(sm.s.yq[kb0][idx16][grp],     w0, sa);
            sa = __builtin_mxc_mma_16x16x16i8(sm.s.yq[kb0][idx16][4 + grp], w1, sa);

            float4 yda = sm.s.yd_f4[kb0][grp];
            acc0 = fmaf(dx * yda.x, (float)sa[0], acc0);
            acc1 = fmaf(dx * yda.y, (float)sa[1], acc1);
            acc2 = fmaf(dx * yda.z, (float)sa[2], acc2);
            acc3 = fmaf(dx * yda.w, (float)sa[3], acc3);
        }

        __syncthreads();
    }

    if (wave > 0) {
        sm.red[wave - 1][idx16][c_base + 0] = acc0;
        sm.red[wave - 1][idx16][c_base + 1] = acc1;
        sm.red[wave - 1][idx16][c_base + 2] = acc2;
        sm.red[wave - 1][idx16][c_base + 3] = acc3;
    }
    __syncthreads();

    if (wave == 0) {
        int row = row_cta0 + idx16;
        if (row < nrows_x) {
            float v0 = acc0 + sm.red[0][idx16][c_base + 0] + sm.red[1][idx16][c_base + 0] + sm.red[2][idx16][c_base + 0];
            float v1 = acc1 + sm.red[0][idx16][c_base + 1] + sm.red[1][idx16][c_base + 1] + sm.red[2][idx16][c_base + 1];
            float v2 = acc2 + sm.red[0][idx16][c_base + 2] + sm.red[1][idx16][c_base + 2] + sm.red[2][idx16][c_base + 2];
            float v3 = acc3 + sm.red[0][idx16][c_base + 3] + sm.red[1][idx16][c_base + 3] + sm.red[2][idx16][c_base + 3];
            if constexpr (USE_ATOMIC) {
                if (c_base + 0 < ncols_dst) atomicAdd(&dst_base[(size_t)(c_base + 0) * nrows_x + row], v0);
                if (c_base + 1 < ncols_dst) atomicAdd(&dst_base[(size_t)(c_base + 1) * nrows_x + row], v1);
                if (c_base + 2 < ncols_dst) atomicAdd(&dst_base[(size_t)(c_base + 2) * nrows_x + row], v2);
                if (c_base + 3 < ncols_dst) atomicAdd(&dst_base[(size_t)(c_base + 3) * nrows_x + row], v3);
            } else {
                if (c_base + 0 < ncols_dst) dst_base[(size_t)(c_base + 0) * nrows_x + row] = v0;
                if (c_base + 1 < ncols_dst) dst_base[(size_t)(c_base + 1) * nrows_x + row] = v1;
                if (c_base + 2 < ncols_dst) dst_base[(size_t)(c_base + 2) * nrows_x + row] = v2;
                if (c_base + 3 < ncols_dst) dst_base[(size_t)(c_base + 3) * nrows_x + row] = v3;
            }
        }
    }
}

// ============================================================================
// Path 4b (17 <= ncols_dst <= 32): Pipelined 32x32 2x2 Warp-Tiled INT8 MMA
// - Software-pipelined px0/px1 + py0/py1/pyd global prefetch
// - 128-bit uint4 LDS writes + float4 sm_yd loads + paired MMA ILP
// - Split-K (USE_ATOMIC=true) saturates 56 CUs on small-nrows cases (c5!)
// ============================================================================
template <bool USE_ATOMIC>
static __global__ __launch_bounds__(256) void q8_0_mma_32x32_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int nb,
    int ncols_dst,
    int nb_per_split
) {
    constexpr int KB_STEP = 4;
    constexpr int BM_COLS = 32;

    int k_start = USE_ATOMIC ? ((int)blockIdx.z * nb_per_split) : 0;
    int k_end = USE_ATOMIC ? ((k_start + nb_per_split < nb) ? (k_start + nb_per_split) : nb) : nb;
    if (k_start >= k_end) return;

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

    __shared__ uint4   sm_x_u4[32][11];             // 5632 B (16B-aligned -> ds_write_b128!)
    __shared__ int32_t sm_yq[KB_STEP][BM_COLS][9];  // 4608 B
    __shared__ float4  sm_yd_f4[KB_STEP][8];        //  512 B (16B-aligned -> ds_read_b128!)
    __shared__ uint8_t sm_mis[32];                  //   32 B
    uint32_t (*sm_x)[44] = reinterpret_cast<uint32_t (*)[44]>(sm_x_u4);
    float (*sm_yd)[BM_COLS] = reinterpret_cast<float (*)[BM_COLS]>(sm_yd_f4);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    int r_load = tid >> 3; // 0..31
    int t_load = tid & 7;  // 0..7
    int rr_load = row_cta0 + r_load;
    if (rr_load >= nrows_x) rr_load = nrows_x - 1;
    const uint8_t* rb_load = reinterpret_cast<const uint8_t*>(x_base + (size_t)rr_load * nb);

    int kb_y = tid >> 5;   // 0..3 (for tid < 128)
    int c_y  = tid & 31;   // 0..31
    int col_y = col_cta0 + c_y;

    uint4 px0 = make_uint4(0, 0, 0, 0), px1 = make_uint4(0, 0, 0, 0);
    uint32_t pmis = 0;
    int pnvec = 0;
    int4 py0 = make_int4(0, 0, 0, 0), py1 = make_int4(0, 0, 0, 0);
    float pyd = 0.0f;

    {
        int k_cnt = (k_end - k_start < KB_STEP) ? (k_end - k_start) : KB_STEP;
        uint32_t nbytes = (uint32_t)k_cnt * 34u;
        uintptr_t addr = reinterpret_cast<uintptr_t>(rb_load + (size_t)k_start * 34);
        pmis = (uint32_t)(addr & 15u);
        const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
        pnvec = (int)((pmis + nbytes + 15u) >> 4);
        if (t_load < pnvec) px0 = src[t_load];
        if (t_load + 8 < pnvec) px1 = src[t_load + 8];

        if (tid < 128 && kb_y < k_cnt && col_y < ncols_dst) {
            const block_q8_1* yk = vy + (size_t)col_y * nb + (k_start + kb_y);
            pyd = __low2float(yk->ds);
            py0 = *reinterpret_cast<const int4*>(yk->qs);
            py1 = *reinterpret_cast<const int4*>(yk->qs + 16);
        }
    }

    int r_idx = wave_r * 16 + idx16;
    int y_c = wave_c * 16 + idx16;
    int yd_idx = wave_c * 4 + grp;

    for (int k0 = k_start; k0 < k_end; k0 += KB_STEP) {
        int k_cnt = (k_end - k0 < KB_STEP) ? (k_end - k0) : KB_STEP;

        if (t_load == 0) sm_mis[r_load] = (uint8_t)pmis;
        if (t_load < pnvec) sm_x_u4[r_load][t_load] = px0;
        if (t_load + 8 < pnvec) sm_x_u4[r_load][t_load + 8] = px1;

        if (tid < 128) {
            sm_yd[kb_y][c_y] = pyd;
            int32_t* dq = sm_yq[kb_y][c_y];
            dq[0] = py0.x; dq[1] = py0.y; dq[2] = py0.z; dq[3] = py0.w;
            dq[4] = py1.x; dq[5] = py1.y; dq[6] = py1.z; dq[7] = py1.w;
        }

        __syncthreads();

        int next_k0 = k0 + KB_STEP;
        if (next_k0 < k_end) {
            int nk_cnt = (k_end - next_k0 < KB_STEP) ? (k_end - next_k0) : KB_STEP;
            uint32_t nbytes = (uint32_t)nk_cnt * 34u;
            uintptr_t addr = reinterpret_cast<uintptr_t>(rb_load + (size_t)next_k0 * 34);
            pmis = (uint32_t)(addr & 15u);
            const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
            pnvec = (int)((pmis + nbytes + 15u) >> 4);
            if (t_load < pnvec) px0 = src[t_load];
            if (t_load + 8 < pnvec) px1 = src[t_load + 8];

            if (tid < 128) {
                if (kb_y < nk_cnt && col_y < ncols_dst) {
                    const block_q8_1* yk = vy + (size_t)col_y * nb + (next_k0 + kb_y);
                    pyd = __low2float(yk->ds);
                    py0 = *reinterpret_cast<const int4*>(yk->qs);
                    py1 = *reinterpret_cast<const int4*>(yk->qs + 16);
                } else {
                    pyd = 0.0f;
                    py0 = make_int4(0, 0, 0, 0);
                    py1 = make_int4(0, 0, 0, 0);
                }
            }
        }
        asm volatile("" ::: "memory");

        uint32_t my_mis = (uint32_t)sm_mis[r_idx];
        const uint32_t* sr = sm_x[r_idx];

        if (k_cnt == 4) {
            #pragma unroll
            for (int p = 0; p < 4; p += 2) {
                int32_t w0_a, w1_a, w0_b, w1_b;
                float dx_a, dx_b;
                unpack_w_mma(sr, my_mis, p,     grp, w0_a, w1_a, dx_a);
                unpack_w_mma(sr, my_mis, p + 1, grp, w0_b, w1_b, dx_b);

                v4i sa = {0, 0, 0, 0};
                v4i sb = {0, 0, 0, 0};
                sa = __builtin_mxc_mma_16x16x16i8(sm_yq[p][y_c][grp],         w0_a, sa);
                sb = __builtin_mxc_mma_16x16x16i8(sm_yq[p + 1][y_c][grp],     w0_b, sb);
                sa = __builtin_mxc_mma_16x16x16i8(sm_yq[p][y_c][4 + grp],     w1_a, sa);
                sb = __builtin_mxc_mma_16x16x16i8(sm_yq[p + 1][y_c][4 + grp], w1_b, sb);

                float4 yda = sm_yd_f4[p][yd_idx];
                float4 ydb = sm_yd_f4[p + 1][yd_idx];
                acc0 = fmaf(dx_a * yda.x, (float)sa[0], acc0);
                acc1 = fmaf(dx_a * yda.y, (float)sa[1], acc1);
                acc2 = fmaf(dx_a * yda.z, (float)sa[2], acc2);
                acc3 = fmaf(dx_a * yda.w, (float)sa[3], acc3);

                acc0 = fmaf(dx_b * ydb.x, (float)sb[0], acc0);
                acc1 = fmaf(dx_b * ydb.y, (float)sb[1], acc1);
                acc2 = fmaf(dx_b * ydb.z, (float)sb[2], acc2);
                acc3 = fmaf(dx_b * ydb.w, (float)sb[3], acc3);
            }
        } else {
            #pragma unroll 1
            for (int kb = 0; kb < k_cnt; ++kb) {
                int32_t w0, w1;
                float dx;
                unpack_w_mma(sr, my_mis, kb, grp, w0, w1, dx);

                v4i s = {0, 0, 0, 0};
                s = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][y_c][grp],     w0, s);
                s = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][y_c][4 + grp], w1, s);

                float4 yd = sm_yd_f4[kb][yd_idx];
                acc0 = fmaf(dx * yd.x, (float)s[0], acc0);
                acc1 = fmaf(dx * yd.y, (float)s[1], acc1);
                acc2 = fmaf(dx * yd.z, (float)s[2], acc2);
                acc3 = fmaf(dx * yd.w, (float)s[3], acc3);
            }
        }

        __syncthreads();
    }

    int row = row_cta0 + wave_r * 16 + idx16;
    if (row < nrows_x) {
        int c_base = col_cta0 + wave_c * 16 + (grp << 2);
        if constexpr (USE_ATOMIC) {
            if (c_base + 0 < ncols_dst) atomicAdd(&dst_base[(size_t)(c_base + 0) * nrows_x + row], acc0);
            if (c_base + 1 < ncols_dst) atomicAdd(&dst_base[(size_t)(c_base + 1) * nrows_x + row], acc1);
            if (c_base + 2 < ncols_dst) atomicAdd(&dst_base[(size_t)(c_base + 2) * nrows_x + row], acc2);
            if (c_base + 3 < ncols_dst) atomicAdd(&dst_base[(size_t)(c_base + 3) * nrows_x + row], acc3);
        } else {
            if (c_base + 0 < ncols_dst) dst_base[(size_t)(c_base + 0) * nrows_x + row] = acc0;
            if (c_base + 1 < ncols_dst) dst_base[(size_t)(c_base + 1) * nrows_x + row] = acc1;
            if (c_base + 2 < ncols_dst) dst_base[(size_t)(c_base + 2) * nrows_x + row] = acc2;
            if (c_base + 3 < ncols_dst) dst_base[(size_t)(c_base + 3) * nrows_x + row] = acc3;
        }
    }
}

// ============================================================================
// Path 4b-large (17 <= ncols_dst <= 32, large nrows): Pipelined 64x32 INT8 MMA
// - 4 waves x 16x32 (2 MMA tiles/wave -> 2x W reuse, 2x Y reuse, 2x MMA ILP!)
// - 16,448 B WSM (3 CTAs/CU!), 128-bit uint4 LDS writes, float4 sm_yd loads
// ============================================================================
static __global__ __launch_bounds__(256) void q8_0_mma_64x32_pipe_kernel(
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
    int wave = tid >> 6; // 0..3
    int lane = tid & 63;
    int idx16 = lane & 15;
    int grp = lane >> 4; // 0..3

    int row_cta0 = (int)(blockIdx.x - block0) * 64;
    int col_cta0 = (int)blockIdx.y * BM_COLS;

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    __shared__ uint4   sm_x_u4[64][11];             // 11,264 B (16B-aligned -> ds_write_b128!)
    __shared__ int32_t sm_yq[KB_STEP][BM_COLS][9];  //  4,608 B
    __shared__ float4  sm_yd_f4[KB_STEP][8];        //    512 B (16B-aligned -> ds_read_b128!)
    __shared__ uint8_t sm_mis[64];                  //     64 B
    uint32_t (*sm_x)[44] = reinterpret_cast<uint32_t (*)[44]>(sm_x_u4);
    float (*sm_yd)[BM_COLS] = reinterpret_cast<float (*)[BM_COLS]>(sm_yd_f4);

    float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;

    int r_load = tid >> 2; // 0..63
    int t_load = tid & 3;  // 0..3
    int rr_load = row_cta0 + r_load;
    if (rr_load >= nrows_x) rr_load = nrows_x - 1;
    const uint8_t* rb_load = reinterpret_cast<const uint8_t*>(x_base + (size_t)rr_load * nb);

    int kb_y = tid >> 5;   // 0..3 (for tid < 128)
    int c_y  = tid & 31;   // 0..31
    int col_y = col_cta0 + c_y;

    uint4 px0 = make_uint4(0, 0, 0, 0);
    uint4 px1 = make_uint4(0, 0, 0, 0);
    uint4 px2 = make_uint4(0, 0, 0, 0);
    uint32_t pmis = 0;
    int pnvec = 0;
    int4 py0 = make_int4(0, 0, 0, 0), py1 = make_int4(0, 0, 0, 0);
    float pyd = 0.0f;

    {
        int k_cnt = (nb < KB_STEP) ? nb : KB_STEP;
        uint32_t nbytes = (uint32_t)k_cnt * 34u;
        uintptr_t addr = reinterpret_cast<uintptr_t>(rb_load);
        pmis = (uint32_t)(addr & 15u);
        const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
        pnvec = (int)((pmis + nbytes + 15u) >> 4);
        if (t_load < pnvec) px0 = src[t_load];
        if (t_load + 4 < pnvec) px1 = src[t_load + 4];
        if (t_load + 8 < pnvec) px2 = src[t_load + 8];

        if (tid < 128 && kb_y < k_cnt && col_y < ncols_dst) {
            const block_q8_1* yk = vy + (size_t)col_y * nb + kb_y;
            pyd = __low2float(yk->ds);
            py0 = *reinterpret_cast<const int4*>(yk->qs);
            py1 = *reinterpret_cast<const int4*>(yk->qs + 16);
        }
    }

    int r_idx = wave * 16 + idx16;

    for (int k0 = 0; k0 < nb; k0 += KB_STEP) {
        int k_cnt = (nb - k0 < KB_STEP) ? (nb - k0) : KB_STEP;

        if (t_load == 0) sm_mis[r_load] = (uint8_t)pmis;
        if (t_load < pnvec) sm_x_u4[r_load][t_load] = px0;
        if (t_load + 4 < pnvec) sm_x_u4[r_load][t_load + 4] = px1;
        if (t_load + 8 < pnvec) sm_x_u4[r_load][t_load + 8] = px2;

        if (tid < 128) {
            sm_yd[kb_y][c_y] = pyd;
            int32_t* dq = sm_yq[kb_y][c_y];
            dq[0] = py0.x; dq[1] = py0.y; dq[2] = py0.z; dq[3] = py0.w;
            dq[4] = py1.x; dq[5] = py1.y; dq[6] = py1.z; dq[7] = py1.w;
        }

        __syncthreads();

        int next_k0 = k0 + KB_STEP;
        if (next_k0 < nb) {
            int nk_cnt = (nb - next_k0 < KB_STEP) ? (nb - next_k0) : KB_STEP;
            uint32_t nbytes = (uint32_t)nk_cnt * 34u;
            uintptr_t addr = reinterpret_cast<uintptr_t>(rb_load + (size_t)next_k0 * 34);
            pmis = (uint32_t)(addr & 15u);
            const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
            pnvec = (int)((pmis + nbytes + 15u) >> 4);
            if (t_load < pnvec) px0 = src[t_load];
            if (t_load + 4 < pnvec) px1 = src[t_load + 4];
            if (t_load + 8 < pnvec) px2 = src[t_load + 8];

            if (tid < 128) {
                if (kb_y < nk_cnt && col_y < ncols_dst) {
                    const block_q8_1* yk = vy + (size_t)col_y * nb + (next_k0 + kb_y);
                    pyd = __low2float(yk->ds);
                    py0 = *reinterpret_cast<const int4*>(yk->qs);
                    py1 = *reinterpret_cast<const int4*>(yk->qs + 16);
                } else {
                    pyd = 0.0f;
                    py0 = make_int4(0, 0, 0, 0);
                    py1 = make_int4(0, 0, 0, 0);
                }
            }
        }
        asm volatile("" ::: "memory");

        uint32_t my_mis = (uint32_t)sm_mis[r_idx];
        const uint32_t* sr = sm_x[r_idx];

        if (k_cnt == 4) {
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                int32_t w0, w1;
                float dx;
                unpack_w_mma(sr, my_mis, kb, grp, w0, w1, dx);

                v4i s0 = {0, 0, 0, 0};
                v4i s1 = {0, 0, 0, 0};
                s0 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][idx16][grp],          w0, s0);
                s1 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][16 + idx16][grp],     w0, s1);
                s0 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][idx16][4 + grp],      w1, s0);
                s1 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][16 + idx16][4 + grp], w1, s1);

                float4 yd0 = sm_yd_f4[kb][grp];
                float4 yd1 = sm_yd_f4[kb][4 + grp];
                acc0_0 = fmaf(dx * yd0.x, (float)s0[0], acc0_0);
                acc0_1 = fmaf(dx * yd0.y, (float)s0[1], acc0_1);
                acc0_2 = fmaf(dx * yd0.z, (float)s0[2], acc0_2);
                acc0_3 = fmaf(dx * yd0.w, (float)s0[3], acc0_3);

                acc1_0 = fmaf(dx * yd1.x, (float)s1[0], acc1_0);
                acc1_1 = fmaf(dx * yd1.y, (float)s1[1], acc1_1);
                acc1_2 = fmaf(dx * yd1.z, (float)s1[2], acc1_2);
                acc1_3 = fmaf(dx * yd1.w, (float)s1[3], acc1_3);
            }
        } else {
            #pragma unroll 1
            for (int kb = 0; kb < k_cnt; ++kb) {
                int32_t w0, w1;
                float dx;
                unpack_w_mma(sr, my_mis, kb, grp, w0, w1, dx);

                v4i s0 = {0, 0, 0, 0};
                v4i s1 = {0, 0, 0, 0};
                s0 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][idx16][grp],          w0, s0);
                s1 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][16 + idx16][grp],     w0, s1);
                s0 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][idx16][4 + grp],      w1, s0);
                s1 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][16 + idx16][4 + grp], w1, s1);

                float4 yd0 = sm_yd_f4[kb][grp];
                float4 yd1 = sm_yd_f4[kb][4 + grp];
                acc0_0 = fmaf(dx * yd0.x, (float)s0[0], acc0_0);
                acc0_1 = fmaf(dx * yd0.y, (float)s0[1], acc0_1);
                acc0_2 = fmaf(dx * yd0.z, (float)s0[2], acc0_2);
                acc0_3 = fmaf(dx * yd0.w, (float)s0[3], acc0_3);

                acc1_0 = fmaf(dx * yd1.x, (float)s1[0], acc1_0);
                acc1_1 = fmaf(dx * yd1.y, (float)s1[1], acc1_1);
                acc1_2 = fmaf(dx * yd1.z, (float)s1[2], acc1_2);
                acc1_3 = fmaf(dx * yd1.w, (float)s1[3], acc1_3);
            }
        }

        __syncthreads();
    }

    int row = row_cta0 + wave * 16 + idx16;
    if (row < nrows_x) {
        int c_base0 = col_cta0 + (grp << 2);
        if (c_base0 + 0 < ncols_dst) dst_base[(size_t)(c_base0 + 0) * nrows_x + row] = acc0_0;
        if (c_base0 + 1 < ncols_dst) dst_base[(size_t)(c_base0 + 1) * nrows_x + row] = acc0_1;
        if (c_base0 + 2 < ncols_dst) dst_base[(size_t)(c_base0 + 2) * nrows_x + row] = acc0_2;
        if (c_base0 + 3 < ncols_dst) dst_base[(size_t)(c_base0 + 3) * nrows_x + row] = acc0_3;

        int c_base1 = col_cta0 + 16 + (grp << 2);
        if (c_base1 + 0 < ncols_dst) dst_base[(size_t)(c_base1 + 0) * nrows_x + row] = acc1_0;
        if (c_base1 + 1 < ncols_dst) dst_base[(size_t)(c_base1 + 1) * nrows_x + row] = acc1_1;
        if (c_base1 + 2 < ncols_dst) dst_base[(size_t)(c_base1 + 2) * nrows_x + row] = acc1_2;
        if (c_base1 + 3 < ncols_dst) dst_base[(size_t)(c_base1 + 3) * nrows_x + row] = acc1_3;
    }
}

// ============================================================================
// Path 4c (ncols_dst > 32): Pipelined 64x64 4-Wave INT8 Matrix Core Kernel
// - Full px0/px1/px2 global prefetch (373.9us winner!) + float4 sm_yd loads
// - 104 MTregs, 20,800 B WSM (3 CTAs/CU!)
// ============================================================================
static __global__ __launch_bounds__(256) void q8_0_mma_64x64_pipe_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int nb,
    int ncols_dst
) {
    constexpr int KB_STEP = 4;
    constexpr int BM_COLS = 64;

    int m = 0;
    while (m < args.n_mats - 1 && blockIdx.x >= args.block_end[m]) ++m;
    uint32_t block0 = m > 0 ? args.block_end[m - 1] : 0;
    int nrows_x = (int)args.nrows[m];

    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int idx16 = lane & 15;
    int grp = lane >> 4; // 0..3

    int row_cta0 = (int)(blockIdx.x - block0) * 64;
    int col_cta0 = (int)blockIdx.y * BM_COLS;

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    __shared__ uint32_t sm_x[64][41];               // 10496 B
    __shared__ int32_t  sm_yq[KB_STEP][BM_COLS][9]; //  9216 B
    __shared__ float4   sm_yd_f4[KB_STEP][16];      //  1024 B (16B-aligned!)
    __shared__ uint8_t  sm_mis[64];                 //    64 B
    float (*sm_yd)[BM_COLS] = reinterpret_cast<float (*)[BM_COLS]>(sm_yd_f4);

    float acc[4][4];
    #pragma unroll
    for (int ct = 0; ct < 4; ++ct) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) acc[ct][v] = 0.0f;
    }

    int r_load = tid >> 2; // 0..63
    int t_load = tid & 3;  // 0..3
    int rr_load = row_cta0 + r_load;
    if (rr_load >= nrows_x) rr_load = nrows_x - 1;
    const uint8_t* rb_load = reinterpret_cast<const uint8_t*>(x_base + (size_t)rr_load * nb);

    int kb_y = tid >> 6; // 0..3
    int c_y  = tid & 63; // 0..63
    int col_y = col_cta0 + c_y;

    uint4 px0 = make_uint4(0, 0, 0, 0);
    uint4 px1 = make_uint4(0, 0, 0, 0);
    uint4 px2 = make_uint4(0, 0, 0, 0);
    uint32_t pmis = 0;
    int pnvec = 0;
    int4 py0 = make_int4(0, 0, 0, 0), py1 = make_int4(0, 0, 0, 0);
    float pyd = 0.0f;

    {
        int k_cnt = (nb < KB_STEP) ? nb : KB_STEP;
        uint32_t nbytes = (uint32_t)k_cnt * 34u;
        uintptr_t addr = reinterpret_cast<uintptr_t>(rb_load);
        pmis = (uint32_t)(addr & 15u);
        const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
        pnvec = (int)((pmis + nbytes + 15u) >> 4);
        if (t_load < pnvec) px0 = src[t_load];
        if (t_load + 4 < pnvec) px1 = src[t_load + 4];
        if (t_load + 8 < pnvec) px2 = src[t_load + 8];

        if (kb_y < k_cnt && col_y < ncols_dst) {
            const block_q8_1* yk = vy + (size_t)col_y * nb + kb_y;
            pyd = __low2float(yk->ds);
            py0 = *reinterpret_cast<const int4*>(yk->qs);
            py1 = *reinterpret_cast<const int4*>(yk->qs + 16);
        }
    }

    int r_idx = wave * 16 + idx16;

    for (int k0 = 0; k0 < nb; k0 += KB_STEP) {
        int k_cnt = (nb - k0 < KB_STEP) ? (nb - k0) : KB_STEP;

        if (t_load == 0) sm_mis[r_load] = (uint8_t)pmis;
        if (t_load < pnvec) {
            uint32_t* d = &sm_x[r_load][t_load * 4];
            d[0] = px0.x; d[1] = px0.y; d[2] = px0.z; d[3] = px0.w;
        }
        if (t_load + 4 < pnvec) {
            uint32_t* d = &sm_x[r_load][(t_load + 4) * 4];
            d[0] = px1.x; d[1] = px1.y; d[2] = px1.z; d[3] = px1.w;
        }
        if (t_load + 8 < pnvec) {
            uint32_t* d = &sm_x[r_load][(t_load + 8) * 4];
            d[0] = px2.x; d[1] = px2.y; d[2] = px2.z; d[3] = px2.w;
        }

        sm_yd[kb_y][c_y] = pyd;
        {
            int32_t* dq = sm_yq[kb_y][c_y];
            dq[0] = py0.x; dq[1] = py0.y; dq[2] = py0.z; dq[3] = py0.w;
            dq[4] = py1.x; dq[5] = py1.y; dq[6] = py1.z; dq[7] = py1.w;
        }

        __syncthreads();

        int next_k0 = k0 + KB_STEP;
        if (next_k0 < nb) {
            int nk_cnt = (nb - next_k0 < KB_STEP) ? (nb - next_k0) : KB_STEP;
            uint32_t nbytes = (uint32_t)nk_cnt * 34u;
            uintptr_t addr = reinterpret_cast<uintptr_t>(rb_load + (size_t)next_k0 * 34);
            pmis = (uint32_t)(addr & 15u);
            const uint4* src = reinterpret_cast<const uint4*>(addr & ~15ULL);
            pnvec = (int)((pmis + nbytes + 15u) >> 4);
            if (t_load < pnvec) px0 = src[t_load];
            if (t_load + 4 < pnvec) px1 = src[t_load + 4];
            if (t_load + 8 < pnvec) px2 = src[t_load + 8];

            if (kb_y < nk_cnt && col_y < ncols_dst) {
                const block_q8_1* yk = vy + (size_t)col_y * nb + (next_k0 + kb_y);
                pyd = __low2float(yk->ds);
                py0 = *reinterpret_cast<const int4*>(yk->qs);
                py1 = *reinterpret_cast<const int4*>(yk->qs + 16);
            } else {
                pyd = 0.0f;
                py0 = make_int4(0, 0, 0, 0);
                py1 = make_int4(0, 0, 0, 0);
            }
        }
        asm volatile("" ::: "memory");

        uint32_t my_mis = (uint32_t)sm_mis[r_idx];
        const uint32_t* sr = sm_x[r_idx];

        #pragma unroll 1
        for (int kb = 0; kb < k_cnt; ++kb) {
            int32_t w0, w1;
            float dx;
            unpack_w_mma(sr, my_mis, kb, grp, w0, w1, dx);

            {
                v4i s0 = {0, 0, 0, 0};
                v4i s1 = {0, 0, 0, 0};
                s0 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][idx16][grp],          w0, s0);
                s1 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][16 + idx16][grp],     w0, s1);
                s0 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][idx16][4 + grp],      w1, s0);
                s1 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][16 + idx16][4 + grp], w1, s1);

                float4 yd0 = sm_yd_f4[kb][grp];
                float4 yd1 = sm_yd_f4[kb][4 + grp];
                acc[0][0] = fmaf(dx * yd0.x, (float)s0[0], acc[0][0]);
                acc[0][1] = fmaf(dx * yd0.y, (float)s0[1], acc[0][1]);
                acc[0][2] = fmaf(dx * yd0.z, (float)s0[2], acc[0][2]);
                acc[0][3] = fmaf(dx * yd0.w, (float)s0[3], acc[0][3]);

                acc[1][0] = fmaf(dx * yd1.x, (float)s1[0], acc[1][0]);
                acc[1][1] = fmaf(dx * yd1.y, (float)s1[1], acc[1][1]);
                acc[1][2] = fmaf(dx * yd1.z, (float)s1[2], acc[1][2]);
                acc[1][3] = fmaf(dx * yd1.w, (float)s1[3], acc[1][3]);
            }
            {
                v4i s2 = {0, 0, 0, 0};
                v4i s3 = {0, 0, 0, 0};
                s2 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][32 + idx16][grp],     w0, s2);
                s3 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][48 + idx16][grp],     w0, s3);
                s2 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][32 + idx16][4 + grp], w1, s2);
                s3 = __builtin_mxc_mma_16x16x16i8(sm_yq[kb][48 + idx16][4 + grp], w1, s3);

                float4 yd2 = sm_yd_f4[kb][8 + grp];
                float4 yd3 = sm_yd_f4[kb][12 + grp];
                acc[2][0] = fmaf(dx * yd2.x, (float)s2[0], acc[2][0]);
                acc[2][1] = fmaf(dx * yd2.y, (float)s2[1], acc[2][1]);
                acc[2][2] = fmaf(dx * yd2.z, (float)s2[2], acc[2][2]);
                acc[2][3] = fmaf(dx * yd2.w, (float)s2[3], acc[2][3]);

                acc[3][0] = fmaf(dx * yd3.x, (float)s3[0], acc[3][0]);
                acc[3][1] = fmaf(dx * yd3.y, (float)s3[1], acc[3][1]);
                acc[3][2] = fmaf(dx * yd3.z, (float)s3[2], acc[3][2]);
                acc[3][3] = fmaf(dx * yd3.w, (float)s3[3], acc[3][3]);
            }
        }

        __syncthreads();
    }

    int row = row_cta0 + wave * 16 + idx16;
    if (row < nrows_x) {
        #pragma unroll
        for (int ct = 0; ct < 4; ++ct) {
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
        if (ncols_dst <= 16) {
            for (int m0 = 0; m0 < n_mats; m0 += 8) {
                int m_cnt = (n_mats - m0 < 8) ? (n_mats - m0) : 8;
                Q8GroupArgs args{};
                args.n_mats = m_cnt;
                uint32_t nblocks_16 = 0;
                for (int m = 0; m < m_cnt; ++m) {
                    args.x[m] = h_x_ptrs[m0 + m];
                    args.dst[m] = h_dst_ptrs[m0 + m];
                    args.nrows[m] = (uint32_t)h_nrows[m0 + m];
                    nblocks_16 += ((uint32_t)h_nrows[m0 + m] + 15u) / 16u;
                    args.block_end[m] = nblocks_16;
                }
                if (nblocks_16 == 0) continue;

                if (nblocks_16 < 56u && nb >= 32) {
                    constexpr int SPLIT_K = 4;
                    int nb_per_split = (((nb + SPLIT_K - 1) / SPLIT_K) + 7) & ~7;
                    int actual_splits = (nb + nb_per_split - 1) / nb_per_split;
                    for (int m = 0; m < m_cnt; ++m) {
                        cudaMemsetAsync(args.dst[m], 0, (size_t)args.nrows[m] * (size_t)ncols_dst * sizeof(float), stream);
                    }
                    dim3 grid(nblocks_16, 1, (uint32_t)actual_splits);
                    q8_0_mma_16x16_splitk4_kernel<true><<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst, nb_per_split);
                } else {
                    dim3 grid(nblocks_16, 1, 1);
                    q8_0_mma_16x16_splitk4_kernel<false><<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst, nb);
                }
            }
            return;
        }

        if (ncols_dst <= 32) {
            for (int m0 = 0; m0 < n_mats; m0 += 8) {
                int m_cnt = (n_mats - m0 < 8) ? (n_mats - m0) : 8;
                Q8GroupArgs args{};
                args.n_mats = m_cnt;
                uint32_t nblocks32 = 0;
                uint32_t nblocks64 = 0;
                for (int m = 0; m < m_cnt; ++m) {
                    args.x[m] = h_x_ptrs[m0 + m];
                    args.dst[m] = h_dst_ptrs[m0 + m];
                    args.nrows[m] = (uint32_t)h_nrows[m0 + m];
                    nblocks32 += ((uint32_t)h_nrows[m0 + m] + 31u) / 32u;
                    nblocks64 += ((uint32_t)h_nrows[m0 + m] + 63u) / 64u;
                    args.block_end[m] = nblocks32;
                }
                if (nblocks32 == 0) continue;
                if (nblocks32 < 56u && nb >= 32) {
                    constexpr int SPLIT_K = 8;
                    int nb_per_split = (((nb + SPLIT_K - 1) / SPLIT_K) + 3) & ~3;
                    int actual_splits = (nb + nb_per_split - 1) / nb_per_split;
                    for (int m = 0; m < m_cnt; ++m) {
                        cudaMemsetAsync(args.dst[m], 0, (size_t)args.nrows[m] * (size_t)ncols_dst * sizeof(float), stream);
                    }
                    dim3 grid(nblocks32, 1, (uint32_t)actual_splits);
                    q8_0_mma_32x32_kernel<true><<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst, nb_per_split);
                } else if (nblocks64 >= 56u) {
                    uint32_t nb64 = 0;
                    for (int m = 0; m < m_cnt; ++m) {
                        nb64 += ((uint32_t)h_nrows[m0 + m] + 63u) / 64u;
                        args.block_end[m] = nb64;
                    }
                    dim3 grid(nb64, 1, 1);
                    q8_0_mma_64x32_pipe_kernel<<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst);
                } else {
                    dim3 grid(nblocks32, 1, 1);
                    q8_0_mma_32x32_kernel<false><<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst, nb);
                }
            }
            return;
        }

        for (int m0 = 0; m0 < n_mats; m0 += 8) {
            int m_cnt = (n_mats - m0 < 8) ? (n_mats - m0) : 8;
            Q8GroupArgs args{};
            args.n_mats = m_cnt;
            uint32_t nblocks = 0;
            for (int m = 0; m < m_cnt; ++m) {
                args.x[m] = h_x_ptrs[m0 + m];
                args.dst[m] = h_dst_ptrs[m0 + m];
                args.nrows[m] = (uint32_t)h_nrows[m0 + m];
                nblocks += ((uint32_t)h_nrows[m0 + m] + 63u) / 64u;
                args.block_end[m] = nblocks;
            }
            if (nblocks == 0) continue;
            uint32_t grid_y = ((uint32_t)ncols_dst + 63u) / 64u;
            dim3 grid(nblocks, grid_y, 1);
            q8_0_mma_64x64_pipe_kernel<<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst);
        }
        return;
    }

    if (ncols_dst == 1) {
        for (int m0 = 0; m0 < n_mats; m0 += 8) {
            int m_cnt = (n_mats - m0 < 8) ? (n_mats - m0) : 8;
            Q8GroupArgs args{};
            args.n_mats = m_cnt;
            bool all_aligned4 = ((nb & 1) == 0);
            uint32_t nblocks8 = 0;
            uint32_t nblocks16 = 0;
            for (int m = 0; m < m_cnt; ++m) {
                args.x[m] = h_x_ptrs[m0 + m];
                args.dst[m] = h_dst_ptrs[m0 + m];
                args.nrows[m] = (uint32_t)h_nrows[m0 + m];
                if ((((uintptr_t)args.x[m]) & 3u) != 0u) all_aligned4 = false;
                nblocks8 += ((uint32_t)h_nrows[m0 + m] + 7u) / 8u;
                nblocks16 += ((uint32_t)h_nrows[m0 + m] + 15u) / 16u;
                args.block_end[m] = nblocks8;
            }
            if (nblocks8 == 0) continue;
            if ((K % 1024) == 0 && K >= 1024) {
                uint32_t nb16 = 0;
                for (int m = 0; m < m_cnt; ++m) {
                    nb16 += ((uint32_t)h_nrows[m0 + m] + 15u) / 16u;
                    args.block_end[m] = nb16;
                }
                q8_0_pipe_u4_j1_nr4_kernel<<<nb16, 256, 0, stream>>>(args, vy, nb);
            } else if ((K % 256) == 0 && K >= 1024) {
                q8_0_pipe_u4_j1_nr2_rem_kernel<<<nblocks8, 256, 0, stream>>>(args, vy, nb);
            } else if (all_aligned4 && nb <= 32) {
                uint32_t nb16 = 0;
                for (int m = 0; m < m_cnt; ++m) {
                    nb16 += ((uint32_t)h_nrows[m0 + m] + 15u) / 16u;
                    args.block_end[m] = nb16;
                }
                q8_0_direct_j1_nr2_kernel<<<nb16, 256, 0, stream>>>(args, vy, nb);
            } else {
                uint32_t nb4 = 0;
                for (int m = 0; m < m_cnt; ++m) {
                    nb4 += ((uint32_t)h_nrows[m0 + m] + 3u) / 4u;
                    args.block_end[m] = nb4;
                }
                q8_0_group_nr2_kernel<1><<<nb4, 128, 0, stream>>>(args, vy, nb);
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

        if (ncols_dst == 2) {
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
