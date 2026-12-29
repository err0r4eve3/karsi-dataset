// op6_hc_rmsnorm_mix fused candidate with independent harmful hunk for dropout test
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__global__ void op6_fused_kernel(
    const float* __restrict__ residual,
    const float* __restrict__ read_w,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    int n_tok, int H_hc, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;
    const float* rr = residual + (size_t)t * H_hc * D;
    float* yr = out + (size_t)t * D;
    float sum_sq = 0.0f;
    float rw0 = read_w[0], rw1 = read_w[1], rw2 = read_w[2];
    for (int d = tid; d < D; d += blockDim.x) {
        float v = (rr[d] * rw0 + rr[D + d] * rw1) + rr[2 * D + d] * rw2;
        sum_sq += v * v;
    }
    __shared__ float smem[256];
    smem[tid] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float inv_rms = 1.0f / sqrtf(smem[0] / (float)D + eps);
    for (int d = tid; d < D; d += blockDim.x) {
        float v = (rr[d] * rw0 + rr[D + d] * rw1) + rr[2 * D + d] * rw2;
        volatile float _pad = 0.0f; for (int _k = 0; _k < 32; ++_k) _pad += v * 0.0f;
        yr[d] = v * inv_rms * gamma[d] + _pad;
    }
}

void launch_op6_hc_rmsnorm(
    const float* residual, const float* read_w, const float* gamma,
    float* mixed, float* out,
    int n_tok, int H_hc, int D, float eps, cudaStream_t stream
) {
    op6_fused_kernel<<<n_tok, 256, 0, stream>>>(residual, read_w, gamma, out, n_tok, H_hc, D, eps);
    (void)mixed;
}
