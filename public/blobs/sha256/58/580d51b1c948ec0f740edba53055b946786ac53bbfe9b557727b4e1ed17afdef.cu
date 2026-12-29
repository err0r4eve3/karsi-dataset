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

static __device__ __forceinline__ float w16_reduce(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

template <int J, int NWAVES>
static __global__ __launch_bounds__(NWAVES * 64) void q8_0_direct_dp4a_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int nb,
    int j_offset
) {
    constexpr int ROWS_PER_CTA = NWAVES * 4; // 16 lanes per row -> 4 rows per Wave64
    int m = 0;
    while (m < args.n_mats - 1 && blockIdx.x >= args.block_end[m]) ++m;
    uint32_t block0 = m > 0 ? args.block_end[m - 1] : 0;
    int nrows_x = (int)args.nrows[m];

    int tid = threadIdx.x;
    int row_in_cta = tid >> 4;
    int lane16 = tid & 15;
    int row = (int)(blockIdx.x - block0) * ROWS_PER_CTA + row_in_cta;
    bool valid = (row < nrows_x);

    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    float sum[J];
    #pragma unroll
    for (int j = 0; j < J; ++j) sum[j] = 0.0f;

    if (valid) {
        const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(x_base + (size_t)row * nb);
        if ((nb & 1) == 0 && ((((uintptr_t)row_ptr) & 3u) == 0u)) {
            int npairs = nb >> 1;
            const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(row_ptr);
            for (int p = lane16; p < npairs; p += 16) {
                const uint32_t* bp = row_u32 + (size_t)p * 17;
                // Even block: 2*p
                uint32_t w0 = bp[0];
                uint32_t w1 = bp[1];
                uint32_t w2 = bp[2];
                uint32_t w3 = bp[3];
                uint32_t w4 = bp[4];
                uint32_t w5 = bp[5];
                uint32_t w6 = bp[6];
                uint32_t w7 = bp[7];
                uint32_t w8 = bp[8];

                uint16_t d0_bits = (uint16_t)(w0 & 0xFFFFu);
                float dx0 = __half2float(*reinterpret_cast<const half*>(&d0_bits));

                int v0 = (int)__builtin_mxc_byte_perm(w1, w0, 0x05040302);
                int v1 = (int)__builtin_mxc_byte_perm(w2, w1, 0x05040302);
                int v2 = (int)__builtin_mxc_byte_perm(w3, w2, 0x05040302);
                int v3 = (int)__builtin_mxc_byte_perm(w4, w3, 0x05040302);
                int v4 = (int)__builtin_mxc_byte_perm(w5, w4, 0x05040302);
                int v5 = (int)__builtin_mxc_byte_perm(w6, w5, 0x05040302);
                int v6 = (int)__builtin_mxc_byte_perm(w7, w6, 0x05040302);
                int v7 = (int)__builtin_mxc_byte_perm(w8, w7, 0x05040302);

                int ib0 = p << 1;
                #pragma unroll
                for (int j = 0; j < J; ++j) {
                    const uint32_t* yp = reinterpret_cast<const uint32_t*>(vy + (size_t)j * nb + ib0);
                    float dy = __low2float(*reinterpret_cast<const half2*>(yp));
                    int s = dp4a_s8(v0, (int)yp[1], 0);
                    s = dp4a_s8(v1, (int)yp[2], s);
                    s = dp4a_s8(v2, (int)yp[3], s);
                    s = dp4a_s8(v3, (int)yp[4], s);
                    s = dp4a_s8(v4, (int)yp[5], s);
                    s = dp4a_s8(v5, (int)yp[6], s);
                    s = dp4a_s8(v6, (int)yp[7], s);
                    s = dp4a_s8(v7, (int)yp[8], s);
                    sum[j] = fmaf(dx0 * dy, (float)s, sum[j]);
                }

                // Odd block: 2*p + 1 (qs already 4-byte aligned at bp[9..16])
                uint16_t d1_bits = (uint16_t)(w8 >> 16);
                float dx1 = __half2float(*reinterpret_cast<const half*>(&d1_bits));
                int u0 = (int)bp[9];
                int u1 = (int)bp[10];
                int u2 = (int)bp[11];
                int u3 = (int)bp[12];
                int u4 = (int)bp[13];
                int u5 = (int)bp[14];
                int u6 = (int)bp[15];
                int u7 = (int)bp[16];

                int ib1 = ib0 + 1;
                #pragma unroll
                for (int j = 0; j < J; ++j) {
                    const uint32_t* yp = reinterpret_cast<const uint32_t*>(vy + (size_t)j * nb + ib1);
                    float dy = __low2float(*reinterpret_cast<const half2*>(yp));
                    int s = dp4a_s8(u0, (int)yp[1], 0);
                    s = dp4a_s8(u1, (int)yp[2], s);
                    s = dp4a_s8(u2, (int)yp[3], s);
                    s = dp4a_s8(u3, (int)yp[4], s);
                    s = dp4a_s8(u4, (int)yp[5], s);
                    s = dp4a_s8(u5, (int)yp[6], s);
                    s = dp4a_s8(u6, (int)yp[7], s);
                    s = dp4a_s8(u7, (int)yp[8], s);
                    sum[j] = fmaf(dx1 * dy, (float)s, sum[j]);
                }
            }
        } else {
            for (int ib = lane16; ib < nb; ib += 16) {
                const block_q8_0& bx = x_base[(size_t)row * nb + ib];
                float dx = __half2float(bx.d);
                #pragma unroll
                for (int j = 0; j < J; ++j) {
                    const block_q8_1& by = vy[(size_t)j * nb + ib];
                    float dy = __low2float(by.ds);
                    int s = 0;
                    #pragma unroll
                    for (int u = 0; u < 32; ++u) s += (int)bx.qs[u] * (int)by.qs[u];
                    sum[j] = fmaf(dx * dy, (float)s, sum[j]);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < J; ++j) {
        float v = w16_reduce(sum[j]);
        if (valid && lane16 == 0) {
            dst_base[(size_t)(j_offset + j) * nrows_x + row] = v;
        }
    }
}

template <int J>
static void dispatch_j(const Q8GroupArgs& args, const block_q8_1* vy, int nb, int j_offset, uint32_t nblocks, cudaStream_t stream) {
    constexpr int NWAVES = 4;
    q8_0_direct_dp4a_kernel<J, NWAVES><<<nblocks, NWAVES * 64, 0, stream>>>(args, vy, nb, j_offset);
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
    constexpr int ROWS_PER_CTA = 16;

    for (int m0 = 0; m0 < n_mats; m0 += 8) {
        int m_cnt = (n_mats - m0 < 8) ? (n_mats - m0) : 8;
        Q8GroupArgs args{};
        args.n_mats = m_cnt;
        uint32_t nblocks = 0;
        for (int m = 0; m < m_cnt; ++m) {
            args.x[m] = h_x_ptrs[m0 + m];
            args.dst[m] = h_dst_ptrs[m0 + m];
            args.nrows[m] = (uint32_t)h_nrows[m0 + m];
            nblocks += ((uint32_t)h_nrows[m0 + m] + (ROWS_PER_CTA - 1u)) / (uint32_t)ROWS_PER_CTA;
            args.block_end[m] = nblocks;
        }
        if (nblocks == 0) continue;

        int j0 = 0;
        while (j0 < ncols_dst) {
            int rem = ncols_dst - j0;
            const block_q8_1* vy_j = vy + (size_t)j0 * nb;
            if (rem >= 16) {
                dispatch_j<16>(args, vy_j, nb, j0, nblocks, stream);
                j0 += 16;
            } else if (rem >= 8) {
                dispatch_j<8>(args, vy_j, nb, j0, nblocks, stream);
                j0 += 8;
            } else if (rem == 6) {
                dispatch_j<6>(args, vy_j, nb, j0, nblocks, stream);
                j0 += 6;
            } else if (rem >= 4) {
                dispatch_j<4>(args, vy_j, nb, j0, nblocks, stream);
                j0 += 4;
            } else if (rem == 3) {
                dispatch_j<3>(args, vy_j, nb, j0, nblocks, stream);
                j0 += 3;
            } else if (rem == 2) {
                dispatch_j<2>(args, vy_j, nb, j0, nblocks, stream);
                j0 += 2;
            } else {
                dispatch_j<1>(args, vy_j, nb, j0, nblocks, stream);
                j0 += 1;
            }
        }
    }
}
