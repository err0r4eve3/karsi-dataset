#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ int32_t dot4_i8(int32_t a, int32_t b) {
    int32_t a0 = (a << 24) >> 24, b0 = (b << 24) >> 24;
    int32_t a1 = (a << 16) >> 24, b1 = (b << 16) >> 24;
    int32_t a2 = (a <<  8) >> 24, b2 = (b <<  8) >> 24;
    int32_t a3 = (a      ) >> 24, b3 = (b      ) >> 24;
    return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

template <int MAX_M>
__global__ void __launch_bounds__(256) block_scaled_mm_wave64_gemv_kernel(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_scale,
    const int8_t* __restrict__ B_q,
    const float* __restrict__ B_scale,
    float* __restrict__ C,
    int M, int N, int K
) {
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    const int kb_cnt = K >> 7;
    const int total_int4 = K >> 4;
    const int4* B4 = reinterpret_cast<const int4*>(B_q + (size_t)n * K);
    const float* B_sc_row = B_scale + (size_t)(n >> 7) * kb_cnt;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int idx = lane; idx < total_int4; idx += 64) {
        const int kb = idx >> 3;
        const int4 bv = B4[idx];
        const float b_sc = B_sc_row[kb];

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const int4* A4 = reinterpret_cast<const int4*>(A_q + (size_t)m * K);
                const int4 av = A4[idx];
                int32_t d = dot4_i8(av.x, bv.x) + dot4_i8(av.y, bv.y)
                          + dot4_i8(av.z, bv.z) + dot4_i8(av.w, bv.w);

                d += __shfl_xor_sync(0xffffffffffffffffULL, d, 1);
                d += __shfl_xor_sync(0xffffffffffffffffULL, d, 2);
                d += __shfl_xor_sync(0xffffffffffffffffULL, d, 4);

                float p = ((lane & 7) == 0) ? ((float)d * (A_scale[(size_t)m * kb_cnt + kb] * b_sc)) : 0.0f;
                acc[m] += p;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 16);
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, 32);
            if (lane == 0) {
                C[(size_t)m * N + n] = v;
            }
        }
    }
}

template <int BM, int BN, int TM, int TN, int UNROLL_K>
__global__ void __launch_bounds__(256) block_scaled_mm_wsm_hiocc_kernel(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_scale,
    const int8_t* __restrict__ B_q,
    const float* __restrict__ B_scale,
    float* __restrict__ C,
    int M, int N, int K
) {
    __shared__ int32_t smem_A[BM][33];
    __shared__ int32_t smem_B[BN][33];

    const int m_base = blockIdx.y * BM;
    const int n_base = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int kb_cnt = K >> 7;
    const int K4 = K >> 4;

    const int4* A4 = reinterpret_cast<const int4*>(A_q);
    const int4* B4 = reinterpret_cast<const int4*>(B_q);

    const int tm_id = tid / (BN / TN);
    const int tn_id = tid % (BN / TN);

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    for (int kb = 0; kb < kb_cnt; ++kb) {
        const int k4_off = kb << 3;

        for (int idx = tid; idx < BM * 8; idx += 256) {
            int r = idx >> 3;
            int c4 = idx & 7;
            int gm = m_base + r;
            int4 v = (gm < M) ? A4[(size_t)gm * K4 + k4_off + c4] : make_int4(0, 0, 0, 0);
            smem_A[r][(c4 << 2) + 0] = v.x;
            smem_A[r][(c4 << 2) + 1] = v.y;
            smem_A[r][(c4 << 2) + 2] = v.z;
            smem_A[r][(c4 << 2) + 3] = v.w;
        }

        for (int idx = tid; idx < BN * 8; idx += 256) {
            int r = idx >> 3;
            int c4 = idx & 7;
            int gn = n_base + r;
            int4 v = (gn < N) ? B4[(size_t)gn * K4 + k4_off + c4] : make_int4(0, 0, 0, 0);
            smem_B[r][(c4 << 2) + 0] = v.x;
            smem_B[r][(c4 << 2) + 1] = v.y;
            smem_B[r][(c4 << 2) + 2] = v.z;
            smem_B[r][(c4 << 2) + 3] = v.w;
        }

        __syncthreads();

        int32_t isum[TM][TN];
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                isum[i][j] = 0;

        #pragma unroll UNROLL_K
        for (int k = 0; k < 32; ++k) {
            int32_t av[TM];
            int32_t bv[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) av[i] = smem_A[tm_id * TM + i][k];
            #pragma unroll
            for (int j = 0; j < TN; ++j) bv[j] = smem_B[tn_id * TN + j][k];

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    isum[i][j] += dot4_i8(av[i], bv[j]);
                }
            }
        }

        const float b_sc = B_scale[(size_t)(n_base >> 7) * kb_cnt + kb];
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            int gm = m_base + tm_id * TM + i;
            float sc = (gm < M) ? (A_scale[(size_t)gm * kb_cnt + kb] * b_sc) : 0.0f;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                acc[i][j] += (float)isum[i][j] * sc;
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int gm = m_base + tm_id * TM + i;
        if (gm < M) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int gn = n_base + tn_id * TN + j;
                if (gn < N) {
                    C[(size_t)gm * N + gn] = acc[i][j];
                }
            }
        }
    }
}

void launch_block_scaled_mm(
    const int8_t* A_q, const float* A_scale, const int8_t* B_q, const float* B_scale,
    float* C, int M, int N, int K, cudaStream_t stream
) {
    if (M == 1) {
        int blocks = (N + 3) >> 2;
        block_scaled_mm_wave64_gemv_kernel<1><<<blocks, 256, 0, stream>>>(
            A_q, A_scale, B_q, B_scale, C, M, N, K);
        return;
    }
    if (M <= 4) {
        int blocks = (N + 3) >> 2;
        block_scaled_mm_wave64_gemv_kernel<4><<<blocks, 256, 0, stream>>>(
            A_q, A_scale, B_q, B_scale, C, M, N, K);
        return;
    }
    if (M <= 8) {
        int blocks = (N + 3) >> 2;
        block_scaled_mm_wave64_gemv_kernel<8><<<blocks, 256, 0, stream>>>(
            A_q, A_scale, B_q, B_scale, C, M, N, K);
        return;
    }
    if (M < 32) {
        dim3 grid((N + 31) >> 5, (M + 15) >> 4);
        block_scaled_mm_wsm_hiocc_kernel<16, 32, 2, 1, 2><<<grid, 256, 0, stream>>>(
            A_q, A_scale, B_q, B_scale, C, M, N, K);
        return;
    }
    if (M < 256) {
        dim3 grid((N + 63) >> 6, (M + 15) >> 4);
        block_scaled_mm_wsm_hiocc_kernel<16, 64, 2, 2, 2><<<grid, 256, 0, stream>>>(
            A_q, A_scale, B_q, B_scale, C, M, N, K);
        return;
    }
    dim3 grid((N + 63) >> 6, (M + 31) >> 5);
    block_scaled_mm_wsm_hiocc_kernel<32, 64, 4, 2, 4><<<grid, 256, 0, stream>>>(
        A_q, A_scale, B_q, B_scale, C, M, N, K);
}
