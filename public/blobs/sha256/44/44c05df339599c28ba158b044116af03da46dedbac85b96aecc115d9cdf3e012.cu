// op2_ssm_conv1d_silu: NemoChonk (Mistral-5) Causal Depthwise Conv1D + SiLU baseline
// Exact dims: d_conv=4, C=16896 (ssm_conv1d.weight [4, 16896])
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__global__ void op2_ssm_conv1d_control_kernel(
    const float* __restrict__ x, // [C, n_tok + d_conv - 1]
    const float* __restrict__ w, // [C, d_conv]
    float* __restrict__ y,       // [n_tok, C]
    int C, int n_tok, int d_conv
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;

    const int stride_x = n_tok + d_conv - 1;
    const float* x_row = x + (size_t)ch * stride_x;
    const float* w_row = w + (size_t)ch * d_conv;

    float w0 = w_row[0], w1 = w_row[1], w2 = w_row[2], w3 = w_row[3];
    for (int t = 0; t < n_tok; ++t) {
        float acc = x_row[t] * w0 + x_row[t + 1] * w1 + x_row[t + 2] * w2 + x_row[t + 3] * w3;
        float s = acc / (1.0f + expf(-acc));
        y[(size_t)t * C + ch] = s;
    }
}

void launch_op2_ssm_conv1d(
    const float* x, const float* w, float* y,
    int C, int n_tok, int d_conv, cudaStream_t stream
) {
    int threads = 256;
    int blocks = (C + threads - 1) / threads;
    op2_ssm_conv1d_control_kernel<<<blocks, threads, 0, stream>>>(x, w, y, C, n_tok, d_conv);
}
