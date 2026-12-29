#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ int32_t dot4_i8(int32_t a, int32_t b) {
    int32_t a0 = (a << 24) >> 24, b0 = (b << 24) >> 24;
    int32_t a1 = (a << 16) >> 24, b1 = (b << 16) >> 24;
    int32_t a2 = (a <<  8) >> 24, b2 = (b <<  8) >> 24;
    int32_t a3 = (a      ) >> 24, b3 = (b      ) >> 24;
    return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

// Wave64 cooperative GEMV for small M <= 8:
// Each wave64 (64 lanes) handles 1 output column n across all M rows, reusing B_q[n, :] across M.
// Lanes 0..63 split each 1024-byte chunk as 16 bytes (int4) per lane -> 100% coalesced!
template <int MAX_M>
__global__ void __launch_bounds__(256) block_scaled_mm_wave64_gemv_kernel(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_scale,
    const int8_t* __restrict__ B_q,
    const float* __restrict__ B_scale,
    float* __restrict__ C,
    int M, int N, int K
) {
    const int warp_id = threadIdx.x >> 6; // 0..3
    const int lane = threadIdx.x & 63;    // 0..63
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
        const int kb = idx >> 3; // 8 int4s per 128-element block
        const int4 bv = B4[idx];
        const float b_sc = B_sc_row[kb];

        for (int m = 0; m < M; ++m) {
            const int4* A4 = reinterpret_cast<const int4*>(A_q + (size_t)m * K);
            const int4 av = A4[idx];
            int32_t d = dot4_i8(av.x, bv.x) + dot4_i8(av.y, bv.y)
                      + dot4_i8(av.z, bv.z) + dot4_i8(av.w, bv.w);

            // Exact int32_t reduction within the 8-lane sub-group (one 128-element kb block)
            d += __shfl_xor_sync(0xffffffffffffffffULL, d, 1);
            d += __shfl_xor_sync(0xffffffffffffffffULL, d, 2);
            d += __shfl_xor_sync(0xffffffffffffffffULL, d, 4);

            float p = ((lane & 7) == 0) ? ((float)d * (A_scale[(size_t)m * kb_cnt + kb] * b_sc)) : 0.0f;
            acc[m] += p;
        }
    }

    // Reduce the 8 kb-block partials across lanes 0, 8, 16, ..., 56 using wave64 shuffles
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
        v += __shfl_xor_sync(0xffffffffffffffffULL, v, 16);
        v += __shfl_xor_sync(0xffffffffffffffffULL, v, 32);
        if (lane == 0) {
            C[(size_t)m * N + n] = v;
        }
    }
}

__global__ void block_scaled_mm_int4_kernel(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_scale,
    const int8_t* __restrict__ B_q,
    const float* __restrict__ B_scale,
    float* __restrict__ C,
    int M, int N, int K
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || n >= N) return;

    const int kb_cnt = K >> 7;
    const int4* A4 = reinterpret_cast<const int4*>(A_q + (size_t)m * K);
    const int4* B4 = reinterpret_cast<const int4*>(B_q + (size_t)n * K);
    const float* A_sc_row = A_scale + (size_t)m * kb_cnt;
    const float* B_sc_row = B_scale + (size_t)(n >> 7) * kb_cnt;

    float acc = 0.0f;
    for (int kb = 0; kb < kb_cnt; ++kb) {
        int base = kb << 3;
        int32_t isum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int4 av = A4[base + j];
            int4 bv = B4[base + j];
            isum += dot4_i8(av.x, bv.x) + dot4_i8(av.y, bv.y)
                  + dot4_i8(av.z, bv.z) + dot4_i8(av.w, bv.w);
        }
        float sc = A_sc_row[kb] * B_sc_row[kb];
        acc += (float)isum * sc;
    }
    C[(size_t)m * N + n] = acc;
}

void launch_block_scaled_mm(
    const int8_t* A_q, const float* A_scale, const int8_t* B_q, const float* B_scale,
    float* C, int M, int N, int K, cudaStream_t stream
) {
    if (M <= 8) {
        int blocks = (N + 3) >> 2;
        block_scaled_mm_wave64_gemv_kernel<8><<<blocks, 256, 0, stream>>>(
            A_q, A_scale, B_q, B_scale, C, M, N, K);
        return;
    }
    dim3 grid((N + 255) / 256, M);
    block_scaled_mm_int4_kernel<<<grid, 256, 0, stream>>>(A_q, A_scale, B_q, B_scale, C, M, N, K);
}
