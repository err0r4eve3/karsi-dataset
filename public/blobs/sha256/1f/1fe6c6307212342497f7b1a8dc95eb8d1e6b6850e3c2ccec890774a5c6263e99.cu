// Step 3 (failure_recovery from s0002): Keep inv_rms in FP64 across final multiplication
// to eliminate shared single-row radial ULP bias on small n_tok (case 1), while retaining
// float4 register caching and zero WSM row buffer.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

template <int MAX_CHUNKS>
__global__ void op6_fused_vec4_reg_kernel(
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

    const int D4 = D >> 2;
    const float4* res4 = reinterpret_cast<const float4*>(residual + (size_t)t * H_hc * D);
    const float4* gamma4 = reinterpret_cast<const float4*>(gamma);
    float4* out4 = reinterpret_cast<float4*>(out + (size_t)t * D);

    float4 reg_s[MAX_CHUNKS];
    double sum_sq = 0.0;

    #pragma unroll
    for (int i = 0; i < MAX_CHUNKS; ++i) {
        int idx4 = tid + i * 256;
        if (idx4 < D4) {
            float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
            if (H_hc == 3) {
                float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2];
                float4 r0 = res4[idx4];
                float4 r1 = res4[(size_t)D4 + idx4];
                float4 r2 = res4[(size_t)2 * D4 + idx4];
                sx = r0.x * w0 + r1.x * w1 + r2.x * w2;
                sy = r0.y * w0 + r1.y * w1 + r2.y * w2;
                sz = r0.z * w0 + r1.z * w1 + r2.z * w2;
                sw = r0.w * w0 + r1.w * w1 + r2.w * w2;
            } else {
                for (int h = 0; h < H_hc; ++h) {
                    float w = (h < 32) ? s_w[h] : read_w[h];
                    float4 r = res4[(size_t)h * D4 + idx4];
                    sx += r.x * w;
                    sy += r.y * w;
                    sz += r.z * w;
                    sw += r.w * w;
                }
            }
            reg_s[i] = make_float4(sx, sy, sz, sw);
            sum_sq += (double)sx * (double)sx + (double)sy * (double)sy +
                      (double)sz * (double)sz + (double)sw * (double)sw;
        }
    }

    __shared__ double smem[256];
    smem[tid] = sum_sq;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    double inv_rms = 1.0 / sqrt(smem[0] / (double)D + (double)eps);

    #pragma unroll
    for (int i = 0; i < MAX_CHUNKS; ++i) {
        int idx4 = tid + i * 256;
        if (idx4 < D4) {
            float4 g = gamma4[idx4];
            float4 s = reg_s[i];
            out4[idx4] = make_float4(
                (float)((double)s.x * inv_rms * (double)g.x),
                (float)((double)s.y * inv_rms * (double)g.y),
                (float)((double)s.z * inv_rms * (double)g.z),
                (float)((double)s.w * inv_rms * (double)g.w)
            );
        }
    }
}

__global__ void op6_fused_scalar_fallback_kernel(
    const float* __restrict__ residual,
    const float* __restrict__ read_w,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    int n_tok, int H_hc, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;
    const float* res_t = residual + (size_t)t * H_hc * D;
    float* yr = out + (size_t)t * D;

    double sum_sq = 0.0;
    for (int d = tid; d < D; d += blockDim.x) {
        float s = 0.0f;
        for (int h = 0; h < H_hc; ++h) {
            s += res_t[(size_t)h * D + d] * read_w[h];
        }
        sum_sq += (double)s * (double)s;
    }

    __shared__ double smem[256];
    smem[tid] = sum_sq;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    double inv_rms = 1.0 / sqrt(smem[0] / (double)D + (double)eps);

    for (int d = tid; d < D; d += blockDim.x) {
        float s = 0.0f;
        for (int h = 0; h < H_hc; ++h) {
            s += res_t[(size_t)h * D + d] * read_w[h];
        }
        yr[d] = (float)((double)s * inv_rms * (double)gamma[d]);
    }
}

void launch_op6_hc_rmsnorm(
    const float* residual, const float* read_w, const float* gamma,
    float* mixed, float* out,
    int n_tok, int H_hc, int D, float eps, cudaStream_t stream
) {
    (void)mixed;
    if (n_tok <= 0 || D <= 0) return;
    bool aligned = (((uintptr_t)residual | (uintptr_t)gamma | (uintptr_t)out) & 15) == 0;
    if (aligned && (D & 3) == 0 && D <= 3072) {
        op6_fused_vec4_reg_kernel<3><<<n_tok, 256, 0, stream>>>(
            residual, read_w, gamma, out, n_tok, H_hc, D, eps
        );
    } else if (aligned && (D & 3) == 0 && D <= 8192) {
        op6_fused_vec4_reg_kernel<8><<<n_tok, 256, 0, stream>>>(
            residual, read_w, gamma, out, n_tok, H_hc, D, eps
        );
    } else {
        op6_fused_scalar_fallback_kernel<<<n_tok, 256, 0, stream>>>(
            residual, read_w, gamma, out, n_tok, H_hc, D, eps
        );
    }
}
