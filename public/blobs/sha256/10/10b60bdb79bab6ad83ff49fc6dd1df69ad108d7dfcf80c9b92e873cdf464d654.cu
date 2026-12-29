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

template <int J>
static __global__ __launch_bounds__(256) void q8_0_pipe_u4_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int nb,
    int j_offset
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
    __shared__ float s2[NWAVES][J][2];

    float sum[J];
    #pragma unroll
    for (int j = 0; j < J; ++j) sum[j] = 0.0f;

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

                // Prefetch next 32-block tile into registers while computing current tile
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

                #pragma unroll
                for (int j = 0; j < J; ++j) {
                    const uint32_t* yp = reinterpret_cast<const uint32_t*>(vy + (size_t)j * nb + (k0 + kb));
                    float yd = __low2float(*reinterpret_cast<const half2*>(yp));
                    const uint32_t* yq = yp + 1 + part * 4;
                    int s = dp4a_s8((int)v0, (int)yq[0], 0);
                    s = dp4a_s8((int)v1, (int)yq[1], s);
                    s = dp4a_s8((int)v2, (int)yq[2], s);
                    s = dp4a_s8((int)v3, (int)yq[3], s);
                    sum[j] = fmaf(dx * yd, (float)s, sum[j]);
                }
            }
        }

        // Tail blocks (< 32) or unaligned rows
        for (int ib = nb_main + kb; ib < nb; ib += 32) {
            const block_q8_0& bx = x_base[(size_t)row * nb + ib];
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
                sum[j] = fmaf(dx * yd, (float)s, sum[j]);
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
    if (valid && lane < J) {
        dst_base[(size_t)(j_offset + lane) * nrows_x + row] = s2[wave][lane][0] + s2[wave][lane][1];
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

        int j0 = 0;
        while (j0 < ncols_dst) {
            int rem = ncols_dst - j0;
            const block_q8_1* vy_j = vy + (size_t)j0 * nb;
            if (rem >= 8) {
                q8_0_pipe_u4_kernel<8><<<nblocks, 256, 0, stream>>>(args, vy_j, nb, j0);
                j0 += 8;
            } else if (rem == 6) {
                q8_0_pipe_u4_kernel<6><<<nblocks, 256, 0, stream>>>(args, vy_j, nb, j0);
                j0 += 6;
            } else if (rem >= 4) {
                q8_0_pipe_u4_kernel<4><<<nblocks, 256, 0, stream>>>(args, vy_j, nb, j0);
                j0 += 4;
            } else if (rem == 3) {
                q8_0_pipe_u4_kernel<3><<<nblocks, 256, 0, stream>>>(args, vy_j, nb, j0);
                j0 += 3;
            } else if (rem == 2) {
                q8_0_pipe_u4_kernel<2><<<nblocks, 256, 0, stream>>>(args, vy_j, nb, j0);
                j0 += 2;
            } else {
                q8_0_pipe_u4_kernel<1><<<nblocks, 256, 0, stream>>>(args, vy_j, nb, j0);
                j0 += 1;
            }
        }
    }
}
