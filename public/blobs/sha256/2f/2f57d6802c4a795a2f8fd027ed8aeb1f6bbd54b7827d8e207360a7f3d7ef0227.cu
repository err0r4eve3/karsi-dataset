// Step 1: Fuse op6_hc_mix_kernel + op6_rmsnorm_kernel into a single block-per-row kernel
// Eliminates global `mixed` HBM roundtrip (stores mixed row in WSM when D <= 4096) and 2nd kernel launch.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__global__ void op6_fused_hc_rmsnorm_smem_kernel(
    const float* __restrict__ residual, // [n_tok, H_hc, D]
    const float* __restrict__ read_w,   // [H_hc]
    const float* __restrict__ gamma,    // [D]
    float* __restrict__ out,            // [n_tok, D]
    int n_tok, int H_hc, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;

    __shared__ float s_w[32];
    for (int h = tid; h < H_hc && h < 32; h += blockDim.x) {
        s_w[h] = read_w[h];
    }
    __syncthreads();

    __shared__ float s_row[4096];
    const float* res_t = residual + (size_t)t * H_hc * D;
    float* yr = out + (size_t)t * D;

    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float s = 0.0f;
        if (H_hc <= 32) {
            for (int h = 0; h < H_hc; ++h) {
                s += res_t[(size_t)h * D + d] * s_w[h];
            }
        } else {
            for (int h = 0; h < H_hc; ++h) {
                s += res_t[(size_t)h * D + d] * read_w[h];
            }
        }
        if (d < 4096) {
            s_row[d] = s;
        }
        sum_sq += s * s;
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
        float s;
        if (d < 4096) {
            s = s_row[d];
        } else {
            s = 0.0f;
            for (int h = 0; h < H_hc; ++h) {
                s += res_t[(size_t)h * D + d] * read_w[h];
            }
        }
        yr[d] = s * inv_rms * gamma[d];
    }
}

void launch_op6_hc_rmsnorm(
    const float* residual, const float* read_w, const float* gamma,
    float* mixed, float* out,
    int n_tok, int H_hc, int D, float eps, cudaStream_t stream
) {
    (void)mixed;
    if (n_tok <= 0 || D <= 0) return;
    op6_fused_hc_rmsnorm_smem_kernel<<<n_tok, 256, 0, stream>>>(
        residual, read_w, gamma, out, n_tok, H_hc, D, eps
    );
}
