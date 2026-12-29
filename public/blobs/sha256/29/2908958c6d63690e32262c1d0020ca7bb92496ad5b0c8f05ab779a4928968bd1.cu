#include <cuda_runtime.h>
#include <stdint.h>

__global__ void block_scaled_mm_hoist_kernel(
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

    const int kb_cnt = K / 128;
    const int8_t* A_row = A_q + (size_t)m * K;
    const int8_t* B_row = B_q + (size_t)n * K;
    const float* A_sc_row = A_scale + (size_t)m * kb_cnt;
    const float* B_sc_row = B_scale + (size_t)(n >> 7) * kb_cnt;

    float acc = 0.0f;
    for (int kb = 0; kb < kb_cnt; ++kb) {
        int k0 = kb << 7;
        int32_t isum = 0;
        for (int i = 0; i < 128; ++i) {
            isum += (int32_t)A_row[k0 + i] * (int32_t)B_row[k0 + i];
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
    block_scaled_mm_hoist_kernel<<<grid, 256, 0, stream>>>(A_q, A_scale, B_q, B_scale, C, M, N, K);
}
