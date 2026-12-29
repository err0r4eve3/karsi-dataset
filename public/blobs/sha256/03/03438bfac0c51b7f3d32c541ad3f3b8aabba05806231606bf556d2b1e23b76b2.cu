#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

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
// Path A1 (ncols_dst == 1): Software-pipelined coalesced uint4 Wave64 kernel
// NROWS = 1, NWAVES = 4 -> 62 MTregs, 8 warps/PEU, HBM-prefetched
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

                const uint32_t* yp = reinterpret_cast<const uint32_t*>(vy + (k0 + kb));
                float yd = __low2float(*reinterpret_cast<const half2*>(yp));
                const uint32_t* yq = yp + 1 + part * 4;
                int s = dp4a_s8((int)v0, (int)yq[0], 0);
                s = dp4a_s8((int)v1, (int)yq[1], s);
                s = dp4a_s8((int)v2, (int)yq[2], s);
                s = dp4a_s8((int)v3, (int)yq[3], s);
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
// Path A2 (ncols_dst == 2, 3): NROWS=2 per wave reusing Y across 2 rows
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
            uint32_t yq[J][4];
            float yd[J];
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                const uint32_t* yp = reinterpret_cast<const uint32_t*>(vy + (size_t)j * nb + (k0 + kb));
                yd[j] = __low2float(*reinterpret_cast<const half2*>(yp));
                yq[j][0] = yp[1 + part * 4 + 0];
                yq[j][1] = yp[1 + part * 4 + 1];
                yq[j][2] = yp[1 + part * 4 + 2];
                yq[j][3] = yp[1 + part * 4 + 3];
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
                    int s = dp4a_s8((int)v0, (int)yq[j][0], 0);
                    s = dp4a_s8((int)v1, (int)yq[j][1], s);
                    s = dp4a_s8((int)v2, (int)yq[j][2], s);
                    s = dp4a_s8((int)v3, (int)yq[j][3], s);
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
                    const int8_t* yq_p = by.qs + part * 16;
                    int s = 0;
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) s += (int)xq[u] * (int)yq_p[u];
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
// Path B (ncols_dst >= 4): Hardware FP16 Matrix Core (wmma 16x16x16f16 -> FP32)
// Exact for int8 [-128,127] inputs and 32-element dot products in FP32 accum!
// 4 Wave64s/CTA (64 rows/CTA), 16 cols/tile, K_TILE=2 blocks, ~14.6 KiB SMEM
// ============================================================================
static __device__ __forceinline__ void unpack_i8x4_to_half(uint32_t w, half* out) {
    int8_t b0 = (int8_t)(w & 0xFFu);
    int8_t b1 = (int8_t)((w >> 8) & 0xFFu);
    int8_t b2 = (int8_t)((w >> 16) & 0xFFu);
    int8_t b3 = (int8_t)((w >> 24) & 0xFFu);
    out[0] = __float2half((float)b0);
    out[1] = __float2half((float)b1);
    out[2] = __float2half((float)b2);
    out[3] = __float2half((float)b3);
}

static __global__ __launch_bounds__(256) void q8_0_wmma_f16_kernel(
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

    int row_cta = (int)(blockIdx.x - block0) * (NWAVES * 16);
    int row_wave = row_cta + wave * 16;
    int j0 = (int)blockIdx.y * 16;

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    alignas(16) __shared__ half sm_Y[2][16][32];
    __shared__ float sm_dy[2][16];
    alignas(16) __shared__ half sm_X[NWAVES][2][16][32];
    __shared__ float sm_dx[NWAVES][2][16];
    alignas(16) __shared__ float sm_C[NWAVES][16][16];

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int y_blk = tid >> 7;          // 0..1
    int y_col = (tid >> 3) & 15;   // 0..15
    int y_seg = tid & 7;           // 0..7 (4 elements each)

    int x_r = lane >> 2;           // 0..15
    int x_blk = (lane >> 1) & 1;   // 0..1
    int x_half = lane & 1;         // 0..1 (16 elements each)

    for (int ib0 = 0; ib0 < nb; ib0 += 2) {
        int n_cur = (nb - ib0 < 2) ? (nb - ib0) : 2;

        // 1. Cooperatively load 2 blocks x 16 cols of Y into sm_Y
        half* dst_y = &sm_Y[y_blk][y_col][y_seg * 4];
        if (y_blk < n_cur && (j0 + y_col) < ncols_dst) {
            const uint32_t* yp = reinterpret_cast<const uint32_t*>(vy + (size_t)(j0 + y_col) * nb + (ib0 + y_blk));
            if (y_seg == 0) sm_dy[y_blk][y_col] = __low2float(*reinterpret_cast<const half2*>(yp));
            unpack_i8x4_to_half(yp[1 + y_seg], dst_y);
        } else {
            if (y_seg == 0) sm_dy[y_blk][y_col] = 0.0f;
            uint32_t* dy32 = reinterpret_cast<uint32_t*>(dst_y);
            dy32[0] = 0u;
            dy32[1] = 0u;
        }

        // 2. Each wave loads its own 2 blocks x 16 rows of X into sm_X[wave]
        half* dst_x = &sm_X[wave][x_blk][x_r][x_half * 16];
        if (x_blk < n_cur && (row_wave + x_r) < nrows_x) {
            const block_q8_0* bx = x_base + (size_t)(row_wave + x_r) * nb + (ib0 + x_blk);
            if (x_half == 0) sm_dx[wave][x_blk][x_r] = __half2float(bx->d);
            uintptr_t qs_addr = reinterpret_cast<uintptr_t>(bx->qs + x_half * 16);
            if ((qs_addr & 3u) == 0u) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(qs_addr);
                #pragma unroll
                for (int w = 0; w < 4; ++w) unpack_i8x4_to_half(xp[w], dst_x + w * 4);
            } else if ((qs_addr & 1u) == 0u) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(qs_addr - 2u);
                uint32_t prev = xp[0];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t cur = xp[w + 1];
                    uint32_t packed = __builtin_mxc_byte_perm(cur, prev, 0x05040302);
                    unpack_i8x4_to_half(packed, dst_x + w * 4);
                    prev = cur;
                }
            } else {
                const int8_t* qp = bx->qs + x_half * 16;
                #pragma unroll
                for (int u = 0; u < 16; ++u) dst_x[u] = __float2half((float)qp[u]);
            }
        } else {
            if (x_half == 0) sm_dx[wave][x_blk][x_r] = 0.0f;
            uint32_t* dx32 = reinterpret_cast<uint32_t*>(dst_x);
            #pragma unroll
            for (int w = 0; w < 8; ++w) dx32[w] = 0u;
        }

        __syncthreads();

        // 3. Execute 2x wmma 16x16x16f16 -> FP32 per block
        for (int blk = 0; blk < n_cur; ++blk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);

            wmma::load_matrix_sync(a0, &sm_X[wave][blk][0][0], 32);
            wmma::load_matrix_sync(b0, &sm_Y[blk][0][0], 32);
            wmma::mma_sync(c_frag, a0, b0, c_frag);

            wmma::load_matrix_sync(a1, &sm_X[wave][blk][0][16], 32);
            wmma::load_matrix_sync(b1, &sm_Y[blk][0][16], 32);
            wmma::mma_sync(c_frag, a1, b1, c_frag);

            wmma::store_matrix_sync(&sm_C[wave][0][0], c_frag, 16, wmma::mem_row_major);
            __syncwarp();

            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int idx = lane + t * 64;
                int r = idx >> 4;
                int c = idx & 15;
                acc[t] = fmaf(sm_dx[wave][blk][r] * sm_dy[blk][c], sm_C[wave][r][c], acc[t]);
            }
            __syncwarp();
        }

        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        int idx = lane + t * 64;
        int r = idx >> 4;
        int c = idx & 15;
        if ((row_wave + r) < nrows_x && (j0 + c) < ncols_dst) {
            dst_base[(size_t)(j0 + c) * nrows_x + (row_wave + r)] = acc[t];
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

    if (ncols_dst <= 3) {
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
            if (ncols_dst == 1) q8_0_pipe_u4_j1_kernel<<<nblocks, 256, 0, stream>>>(args, vy, nb);
            else if (ncols_dst == 2) q8_0_group_nr2_kernel<2><<<nblocks, 128, 0, stream>>>(args, vy, nb);
            else q8_0_group_nr2_kernel<3><<<nblocks, 128, 0, stream>>>(args, vy, nb);
        }
        return;
    }

    // ncols_dst >= 4: Hardware FP16 Matrix Core path (bit-exact for int8)
    constexpr uint32_t ROWS_PER_CTA = 64;
    uint32_t grid_y = ((uint32_t)ncols_dst + 15u) / 16u;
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
        dim3 grid(nblocks, grid_y, 1);
        q8_0_wmma_f16_kernel<<<grid, 256, 0, stream>>>(args, vy, nb, ncols_dst);
    }
}
