#include <cuda_runtime.h>
#include <stdint.h>

__global__ void block_scaled_mm_naive_kernel(
    const int8_t* A_q, const float* A_scale, const int8_t* B_q, const float* B_scale,
    float* C, int M, int N, int K
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || n >= N) return;
    int kb_cnt = K / 128;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int kb = k / 128;
        float sc = A_scale[m * kb_cnt + kb] * B_scale[(n / 128) * kb_cnt + kb];
        acc += (float)((int)A_q[(size_t)m * K + k] * (int)B_q[(size_t)n * K + k]) * sc;
    }
    C[(size_t)m * N + n] = acc;
}

void launch_block_scaled_mm(
    const int8_t* A_q, const float* A_scale, const int8_t* B_q, const float* B_scale,
    float* C, int M, int N, int K, cudaStream_t stream
) {
    dim3 grid((N + 255) / 256, M);
    block_scaled_mm_naive_kernel<<<grid, 256, 0, stream>>>(A_q, A_scale, B_q, B_scale, C, M, N, K);
}
