#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

__global__ void residual_add_kernel(const float* x, const float* residual, float* sum_out, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        sum_out[idx] = x[idx] + residual[idx];
    }
}

__global__ void rms_norm_unfused_kernel(const float* sum_out, const float* weight, float* norm_out, int n_tok, int D, float eps) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;
    const float* row = sum_out + (size_t)t * D;
    float* out_row = norm_out + (size_t)t * D;
    float sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = row[d];
        sq += v * v;
    }
    __shared__ float smem[256];
    smem[tid] = sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)D + eps);
    for (int d = tid; d < D; d += blockDim.x) {
        out_row[d] = row[d] * inv * weight[d];
    }
}

void launch_fused_add_rms_norm(
    const float* x, const float* residual, const float* weight,
    float* sum_out, float* norm_out,
    int n_tok, int D, float eps, cudaStream_t stream
) {
    size_t n = (size_t)n_tok * D;
    residual_add_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(x, residual, sum_out, n);
    rms_norm_unfused_kernel<<<n_tok, 256, 0, stream>>>(sum_out, weight, norm_out, n_tok, D, eps);
}
