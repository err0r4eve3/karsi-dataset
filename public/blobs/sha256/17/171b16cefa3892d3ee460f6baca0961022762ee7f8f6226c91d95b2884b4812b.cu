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

static __device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return c + (int)pa[0]*pb[0] + (int)pa[1]*pb[1] + (int)pa[2]*pb[2] + (int)pa[3]*pb[3];
}

static __device__ __forceinline__ float w64_reduce_half(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// ============================================================================
// Path 1 (ncols_dst == 1): Software-pipelined coalesced uint4 Wave64 kernel
// NROWS=1, NWAVES=4, 128-bit int4 vy load -> 62 MTregs, 8 warps/PEU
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
                int4 u4 = *reinterpret_cast<const int4*>(yk->qs + part * 16);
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
            const int8_t* xq = bx.qs + part * 16;
            const int8_t* yq = by.qs + part * 16;
            int s = 0;
            #pragma unroll
            for (int u = 0; u < 16; ++u) s += (int)xq[u] * (int)yq[u];
            sum = fmaf(dx * yd, (float)s, sum);
        }
    }

    float v = w64_reduce_half(sum);
    if (lane == 0)  s2[wave][0] = v;
    if (lane == 32) s2[wave][1] = v;
    __syncthreads();
    if (valid && lane == 0) {
        dst_base[row] = s2[wave][0] + s2[wave][1];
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

    __shared__ uint32_t sm[NWAVES][NROWS][272];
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
        bool odd_blk = (kb & 1) != 0;
        int widx = (kb * 34 + 2 + part * 16) >> 2;
        int d_widx = (kb * 34) >> 2;

        bool aligned16 = ((((uintptr_t)rb[0]) & 15u) == 0u) && ((nb & 7) == 0);
        int nb_main = aligned16 ? (nb & ~31) : 0;

        for (int k0 = 0; k0 < nb_main; k0 += 32) {
            #pragma unroll
            for (int r = 0; r < NROWS; ++r) {
                const uint4* src = reinterpret_cast<const uint4*>(rb[r] + (size_t)k0 * 34);
                reinterpret_cast<uint4*>(sm[wave][r])[lane] = src[lane];
                if (lane < 4) reinterpret_cast<uint4*>(sm[wave][r])[64 + lane] = src[64 + lane];
            }
            __syncwarp();
            int4 u4[J];
            float yd[J];
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                const block_q8_1* yk = vy + (size_t)j * nb + (k0 + kb);
                u4[j] = *reinterpret_cast<const int4*>(yk->qs + part * 16);
                yd[j] = __low2float(yk->ds);
            }
            #pragma unroll
            for (int r = 0; r < NROWS; ++r) {
                const uint32_t* sr = sm[wave][r];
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

        for (int ib = nb_main + kb; ib < nb; ib += 32) {
            #pragma unroll
            for (int r = 0; r < NROWS; ++r) {
                int rr = (row0 + r < nrows_x) ? (row0 + r) : (nrows_x - 1);
                const block_q8_0& bx = x_base[(size_t)rr * nb + ib];
                float dx = __half2float(bx.d);
                const int8_t* xq = bx.qs + part * 16;
                #pragma unroll
                for (int j = 0; j < J; ++j) {
                    const block_q8_1& by = vy[(size_t)j * nb + ib];
                    float yd = __low2float(by.ds);
                    const int8_t* yq = by.qs + part * 16;
                    int s = 0;
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) s += (int)xq[u] * (int)yq[u];
                    sum[r][j] = fmaf(dx * yd, (float)s, sum[r][j]);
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
// Path 3 (ncols_dst >= 4): Cooperative SMEM-Y + Coalesced uint4 Wave64 kernel
// NWAVES=4 (4 rows/CTA) share sm_yq[J][64] and sm_yd[J][32] (4x vy reuse!)
// J=3 (grid_y=2) for ncols=6 (zero waste, 5 warps/PEU); J=4 for all other >=4
// ============================================================================
template <int J>
static __global__ __launch_bounds__(256) void q8_0_smem_y_tile_kernel(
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

    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int row = (int)(blockIdx.x - block0) * NWAVES + wave;
    int j0 = (int)blockIdx.y * J;
    int j_rem = ncols_dst - j0;
    if (j_rem > J) j_rem = J;
    bool valid = (row < nrows_x) && (j_rem > 0);

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    alignas(16) __shared__ uint32_t sm_x[NWAVES][272];
    alignas(16) __shared__ int4 sm_yq[J][64];
    __shared__ float sm_yd[J][32];
    __shared__ float s2[NWAVES][J][2];

    float sum[J];
    #pragma unroll
    for (int j = 0; j < J; ++j) sum[j] = 0.0f;

    int kb = lane >> 1;
    int part = lane & 1;
    bool odd_blk = (kb & 1) != 0;
    int widx = (kb * 34 + 2 + part * 16) >> 2;
    int d_widx = (kb * 34) >> 2;

    bool aligned16 = ((((uintptr_t)x_base) & 15u) == 0u) && ((nb & 7) == 0);
    int nb_main = aligned16 ? (nb & ~31) : 0;
    const uint8_t* rb = valid ? reinterpret_cast<const uint8_t*>(x_base + (size_t)row * nb) : nullptr;

    for (int k0 = 0; k0 < nb_main; k0 += 32) {
        #pragma unroll
        for (int idx = tid; idx < J * 64; idx += 256) {
            int yj = idx >> 6;
            int ylane = idx & 63;
            int ykb = ylane >> 1;
            int ypart = ylane & 1;
            if (j0 + yj < ncols_dst) {
                const block_q8_1* yk = vy + (size_t)(j0 + yj) * nb + (k0 + ykb);
                sm_yq[yj][ylane] = *reinterpret_cast<const int4*>(yk->qs + ypart * 16);
                if (ypart == 0) sm_yd[yj][ykb] = __low2float(yk->ds);
            } else {
                sm_yq[yj][ylane] = make_int4(0, 0, 0, 0);
                if (ypart == 0) sm_yd[yj][ykb] = 0.0f;
            }
        }

        if (valid) {
            const uint4* src = reinterpret_cast<const uint4*>(rb + (size_t)k0 * 34);
            reinterpret_cast<uint4*>(sm_x[wave])[lane] = src[lane];
            if (lane < 4) reinterpret_cast<uint4*>(sm_x[wave])[64 + lane] = src[64 + lane];
        }
        __syncthreads();

        if (valid) {
            const uint32_t* sr = sm_x[wave];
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

            #pragma unroll
            for (int j = 0; j < J; ++j) {
                int4 u4 = sm_yq[j][lane];
                float yd = sm_yd[j][kb];
                int s = dp4a_s8((int)v0, u4.x, 0);
                s = dp4a_s8((int)v1, u4.y, s);
                s = dp4a_s8((int)v2, u4.z, s);
                s = dp4a_s8((int)v3, u4.w, s);
                sum[j] = fmaf(dx * yd, (float)s, sum[j]);
            }
        }
        __syncthreads();
    }

    if (valid) {
        for (int ib = nb_main + kb; ib < nb; ib += 32) {
            const block_q8_0& bx = x_base[(size_t)row * nb + ib];
            float dx = __half2float(bx.d);
            const int8_t* xq = bx.qs + part * 16;
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                if (j < j_rem) {
                    const block_q8_1& by = vy[(size_t)(j0 + j) * nb + ib];
                    float yd = __low2float(by.ds);
                    const int8_t* yq = by.qs + part * 16;
                    int s = 0;
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) s += (int)xq[u] * (int)yq[u];
                    sum[j] = fmaf(dx * yd, (float)s, sum[j]);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < J; ++j) {
        float v = w64_reduce_half(sum[j]);
        if (lane == 0)  s2[wave][j][0] = v;
        if (lane == 32) s2[wave][j][1] = v;
    }
    __syncthreads();
    if (valid && lane < j_rem) {
        dst_base[(size_t)(j0 + lane) * nrows_x + row] = s2[wave][lane][0] + s2[wave][lane][1];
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
        } else if (ncols_dst == 6) {
            dim3 grid(nblocks, 2, 1);
            q8_0_smem_y_tile_kernel<3><<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst);
        } else {
            uint32_t grid_y = ((uint32_t)ncols_dst + 3u) / 4u;
            dim3 grid(nblocks, grid_y, 1);
            q8_0_smem_y_tile_kernel<4><<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst);
        }
    }
}
