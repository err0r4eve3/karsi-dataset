// Step 1: Fuse residual_add_kernel and rms_norm_unfused_kernel into a single
// block-per-row kernel writing sum_out and norm_out without a 2nd kernel launch.
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

__global__ void fused_add_rms_norm_scalar_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ sum_out,
    float* __restrict__ norm_out,
    int n_tok, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;

    const float* x_row = x + (size_t)t * D;
    const float* r_row = residual + (size_t)t * D;
    float* s_row = sum_out + (size_t)t * D;
    float* o_row = norm_out + (size_t)t * D;

    double sq = 0.0;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = x_row[d] + r_row[d];
        s_row[d] = v;
        sq += (double)v * (double)v;
    }

    __shared__ double smem[256];
    smem[tid] = sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    double inv = 1.0 / sqrt(smem[0] / (double)D + (double)eps);

    for (int d = tid; d < D; d += blockDim.x) {
        o_row[d] = (float)((double)s_row[d] * inv * (double)weight[d]);
    }
}

void launch_fused_add_rms_norm(
    const float* x, const float* residual, const float* weight,
    float* sum_out, float* norm_out,
    int n_tok, int D, float eps, cudaStream_t stream
) {
    if (n_tok <= 0 || D <= 0) return;
    fused_add_rms_norm_scalar_kernel<<<n_tok, 256, 0, stream>>>(
        x, residual, weight, sum_out, norm_out, n_tok, D, eps
    );
}
