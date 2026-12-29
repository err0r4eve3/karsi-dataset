#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ int32_t dot4_i8(int32_t a, int32_t b) {
    int32_t a0 = (a << 24) >> 24, b0 = (b << 24) >> 24;
    int32_t a1 = (a << 16) >> 24, b1 = (b << 16) >> 24;
    int32_t a2 = (a <<  8) >> 24, b2 = (b <<  8) >> 24;
    int32_t a3 = (a      ) >> 24, b3 = (b      ) >> 24;
    return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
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
        int base = kb << 3; // 8 x int4 = 128 x int8_t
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
    dim3 grid((N + 255) / 256, M);
    block_scaled_mm_int4_kernel<<<grid, 256, 0, stream>>>(A_q, A_scale, B_q, B_scale, C, M, N, K);
}
