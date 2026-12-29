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
    const void* x[4];
    float* dst[4];
    uint32_t nrows[4];
    uint32_t block_end[4];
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

// Exact replica of current llama-worktree xcore_mmvq_q8_0_group_kernel<J> (only active for J <= 4!)
template <int J>
static __global__ void baseline_xcore_q8_0_group_kernel(
    Q8GroupArgs args,
    const block_q8_1* __restrict__ vy,
    int K
) {
    constexpr int NWAVES = 2;
    constexpr int NROWS = 2;
    int m = 0;
    while (m < args.n_mats - 1 && blockIdx.x >= args.block_end[m]) ++m;
    uint32_t block0 = m > 0 ? args.block_end[m - 1] : 0;
    int nrows_x = (int)args.nrows[m];
    int wave = threadIdx.y;
    int lane = threadIdx.x;
    int row0 = (int)(blockIdx.x - block0) * (NWAVES * NROWS) + wave * NROWS;
    if (row0 >= nrows_x) return;

    int nb = K / 32;
    const block_q8_0* x_base = reinterpret_cast<const block_q8_0*>(args.x[m]);
    float* dst_base = args.dst[m];

    __shared__ uint32_t sm[NWAVES][NROWS][272];
    const uint8_t* rb[NROWS];
    for (int r = 0; r < NROWS; ++r) {
        int rr = (row0 + r < nrows_x) ? (row0 + r) : (nrows_x - 1);
        rb[r] = reinterpret_cast<const uint8_t*>(x_base + (size_t)rr * nb);
    }
    float sum[NROWS][J];
    for (int r = 0; r < NROWS; ++r)
        for (int j = 0; j < J; ++j) sum[r][j] = 0.0f;

    int nb_main = nb & ~31;
    int kb = lane >> 1;
    int part = lane & 1;
    bool odd_blk = (kb & 1) != 0;
    int widx = (kb * 34 + 2 + part * 16) >> 2;
    int d_widx = (kb * 34) >> 2;

    for (int k0 = 0; k0 < nb_main; k0 += 32) {
        for (int r = 0; r < NROWS; ++r) {
            const uint4* src = reinterpret_cast<const uint4*>(rb[r] + (size_t)k0 * 34);
            reinterpret_cast<uint4*>(sm[wave][r])[lane] = src[lane];
            if (lane < 4) reinterpret_cast<uint4*>(sm[wave][r])[64 + lane] = src[64 + lane];
        }
        __syncwarp();
        int4 u4[J]; float yd[J];
        for (int j = 0; j < J; ++j) {
            const block_q8_1* yk = vy + (size_t)j * nb + (k0 + kb);
            u4[j] = *reinterpret_cast<const int4*>(yk->qs + part * 16);
            yd[j] = __low2float(yk->ds);
        }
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
            for (int j = 0; j < J; ++j) {
                int s = dp4a_s8((int)v0, u4[j].x, 0);
                s = dp4a_s8((int)v1, u4[j].y, s);
                s = dp4a_s8((int)v2, u4[j].z, s);
                s = dp4a_s8((int)v3, u4[j].w, s);
                sum[r][j] = fmaf(dx * yd[j], (float)s, sum[r][j]);
            }
        }
    }

    // Handle remaining tail blocks (< 32)
    for (int ib = nb_main + kb; ib < nb; ib += 32) {
        for (int r = 0; r < NROWS; ++r) {
            int rr = (row0 + r < nrows_x) ? (row0 + r) : (nrows_x - 1);
            const block_q8_0& bx = x_base[(size_t)rr * nb + ib];
            float dx = __half2float(bx.d);
            int4 xv = *reinterpret_cast<const int4*>(bx.qs + part * 16);
            for (int j = 0; j < J; ++j) {
                const block_q8_1& by = vy[(size_t)j * nb + ib];
                int4 yv = *reinterpret_cast<const int4*>(by.qs + part * 16);
                int s = dp4a_s8(xv.x, yv.x, 0);
                s = dp4a_s8(xv.y, yv.y, s);
                s = dp4a_s8(xv.z, yv.z, s);
                s = dp4a_s8(xv.w, yv.w, s);
                sum[r][j] = fmaf(dx * __low2float(by.ds), (float)s, sum[r][j]);
            }
        }
    }

    __shared__ float s2[NWAVES][NROWS][J][2];
    for (int r = 0; r < NROWS; ++r) {
        for (int j = 0; j < J; ++j) {
            float v = w64_reduce_half(sum[r][j]);
            if (lane == 0)  s2[wave][r][j][0] = v;
            if (lane == 32) s2[wave][r][j][1] = v;
        }
    }
    __syncthreads();
    if (lane < NROWS * J) {
        int r = lane / J, j = lane % J;
        if (row0 + r < nrows_x) dst_base[(size_t)j * nrows_x + row0 + r] = s2[wave][r][j][0] + s2[wave][r][j][1];
    }
}

// Generic ungrouped fallback used by llama-worktree whenever ncols_dst > 4 (pp6, pp8, pp16!)
static __global__ void baseline_fallback_mmvq_q8_0(
    const block_q8_0* __restrict__ vx,
    const block_q8_1* __restrict__ vy,
    float* __restrict__ dst,
    int nb, int nrows_x, int ncols_dst
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int tid = threadIdx.x; // 0..31
    if (row >= nrows_x) return;
    for (int j = 0; j < ncols_dst; ++j) {
        float acc = 0.0f;
        for (int ib = tid; ib < nb; ib += 32) {
            const block_q8_0& bx = vx[(size_t)row * nb + ib];
            const block_q8_1& by = vy[(size_t)j * nb + ib];
            float d = __half2float(bx.d) * __low2float(by.ds);
            int isum = 0;
            #pragma unroll
            for (int u = 0; u < 32; ++u) isum += (int)bx.qs[u] * (int)by.qs[u];
            acc += d * (float)isum;
        }
        acc = w64_reduce_half(acc);
        if (tid == 0) dst[(size_t)j * nrows_x + row] = acc;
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
    const block_q8_1* vy = reinterpret_cast<const block_q8_1*>(vy_q8_1);
    int nb = K / 32;
    if (ncols_dst >= 1 && ncols_dst <= 4 && (K % 512) == 0) {
        Q8GroupArgs args{};
        args.n_mats = n_mats;
        uint32_t nblocks = 0;
        for (int m = 0; m < n_mats; ++m) {
            args.x[m] = h_x_ptrs[m];
            args.dst[m] = h_dst_ptrs[m];
            args.nrows[m] = (uint32_t)h_nrows[m];
            nblocks += ((uint32_t)h_nrows[m] + 3u) / 4u;
            args.block_end[m] = nblocks;
        }
        dim3 grid(nblocks, 1, 1), block(64, 2, 1);
        if (ncols_dst == 1) baseline_xcore_q8_0_group_kernel<1><<<grid, block, 0, stream>>>(args, vy, K);
        else if (ncols_dst == 2) baseline_xcore_q8_0_group_kernel<2><<<grid, block, 0, stream>>>(args, vy, K);
        else if (ncols_dst == 3) baseline_xcore_q8_0_group_kernel<3><<<grid, block, 0, stream>>>(args, vy, K);
        else baseline_xcore_q8_0_group_kernel<4><<<grid, block, 0, stream>>>(args, vy, K);
        return;
    }
    for (int m = 0; m < n_mats; ++m) {
        int nr = h_nrows[m];
        baseline_fallback_mmvq_q8_0<<<(nr + 3) / 4, dim3(32, 4), 0, stream>>>(
            reinterpret_cast<const block_q8_0*>(h_x_ptrs[m]), vy, h_dst_ptrs[m], nb, nr, ncols_dst
        );
    }
}
