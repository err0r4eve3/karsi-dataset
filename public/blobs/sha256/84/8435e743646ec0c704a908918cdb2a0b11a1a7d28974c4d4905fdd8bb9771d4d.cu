// op6_hc_rmsnorm_mix: NemoChonk (Mistral-5) Hyper-Connection (hc=3) + RMSNorm(3072) baseline
// Baseline intentionally launches 2 separate kernels (stream mix -> RMSNorm) to test fusion & launch floor.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__global__ void op6_hc_mix_kernel(
    const float* __restrict__ residual, // [n_tok, H_hc, D]
    const float* __restrict__ read_w,   // [H_hc]
    float* __restrict__ mixed,          // [n_tok, D]
    int n_tok, int H_hc, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_tok * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    float s = 0.0f;
    for (int h = 0; h < H_hc; ++h) {
        s += residual[((size_t)t * H_hc + h) * D + d] * read_w[h];
    }
    mixed[idx] = s;
}

__global__ void op6_rmsnorm_kernel(
    const float* __restrict__ x,      // [n_tok, D]
    const float* __restrict__ gamma,  // [D]
    float* __restrict__ out,          // [n_tok, D]
    int n_tok, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)t * D;
    float* yr = out + (size_t)t * D;
    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = xr[d];
        sum_sq += v * v;
    }
    __shared__ float smem[256];
    smem[tid] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / (float)D + eps);
    for (int d = tid; d < D; d += blockDim.x) {
        yr[d] = xr[d] * inv_rms * gamma[d];
    }
}

void launch_op6_hc_rmsnorm(
    const float* residual, const float* read_w, const float* gamma,
    float* mixed, float* out,
    int n_tok, int H_hc, int D, float eps, cudaStream_t stream
) {
    size_t total = (size_t)n_tok * D;
    op6_hc_mix_kernel<<<(int)((total + 255) / 256), 256, 0, stream>>>(residual, read_w, mixed, n_tok, H_hc, D);
    op6_rmsnorm_kernel<<<n_tok, 256, 0, stream>>>(mixed, gamma, out, n_tok, D, eps);
}
