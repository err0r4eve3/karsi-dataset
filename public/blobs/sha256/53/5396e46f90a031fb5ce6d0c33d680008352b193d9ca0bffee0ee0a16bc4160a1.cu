#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__global__ void __launch_bounds__(256) op2_ssm_conv1d_step1_kernel(
    const float* __restrict__ x, // [C, n_tok + d_conv - 1]
    const float* __restrict__ w, // [C, d_conv]
    float* __restrict__ y,       // [n_tok, C]
    int C, int n_tok, int d_conv, int t_chunk
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;

    const int t_start = blockIdx.y * t_chunk;
    if (t_start >= n_tok) return;
    int t_end = t_start + t_chunk;
    if (t_end > n_tok) t_end = n_tok;

    const int stride_x = n_tok + d_conv - 1;
    const float* x_row = x + (size_t)ch * stride_x;

    float4 wv = reinterpret_cast<const float4*>(w)[ch];
    float w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;

    float x0 = x_row[t_start];
    float x1 = x_row[t_start + 1];
    float x2 = x_row[t_start + 2];

    for (int t = t_start; t < t_end; ++t) {
        float x3 = x_row[t + 3];
        float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        float s = acc / (1.0f + expf(-acc));
        y[(size_t)t * C + ch] = s;
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
}

__global__ void op2_ssm_conv1d_generic_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int C, int n_tok, int d_conv
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    const int stride_x = n_tok + d_conv - 1;
    const float* x_row = x + (size_t)ch * stride_x;
    const float* w_row = w + (size_t)ch * d_conv;
    for (int t = 0; t < n_tok; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < d_conv; ++k) acc += x_row[t + k] * w_row[k];
        y[(size_t)t * C + ch] = acc / (1.0f + expf(-acc));
    }
}

void launch_op2_ssm_conv1d(
    const float* x, const float* w, float* y,
    int C, int n_tok, int d_conv, cudaStream_t stream
) {
    int threads = 256;
    if (d_conv != 4) {
        int blocks = (C + threads - 1) / threads;
        op2_ssm_conv1d_generic_kernel<<<blocks, threads, 0, stream>>>(x, w, y, C, n_tok, d_conv);
        return;
    }
    int t_chunk = (n_tok >= 64) ? 32 : n_tok;
    if (t_chunk < 1) t_chunk = 1;
    dim3 grid((C + threads - 1) / threads, (n_tok + t_chunk - 1) / t_chunk);
    op2_ssm_conv1d_step1_kernel<<<grid, threads, 0, stream>>>(x, w, y, C, n_tok, d_conv, t_chunk);
}
