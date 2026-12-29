// Step 7: Failure recovery from s0007 (single-wave64 starved latency on case 1).
// Use 384 threads (6 wave64 warps, 2 float4/thread -> lower reg pressure, 6 warps/AP)
// for small n_tok <= 8, and keep the optimal 256-thread 4-wave64 path for n_tok > 8.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ double wave64_sum_f64(double v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        int hi = __shfl_xor_sync(0xffffffffffffffffULL, __double2hiint(v), off);
        int lo = __shfl_xor_sync(0xffffffffffffffffULL, __double2loint(v), off);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

__global__ __launch_bounds__(384) void op6_vec4_wave64_384t_d3072_hc3_kernel(
    const float* __restrict__ residual,
    const float* __restrict__ read_w,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    int n_tok, float eps
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;
    int lane = tid & 63;
    int wid = tid >> 6;

    constexpr int D = 3072;
    constexpr int D4 = 768;
    const float4* res4 = reinterpret_cast<const float4*>(residual + (size_t)t * 3 * D);
    const float4* gamma4 = reinterpret_cast<const float4*>(gamma);
    float4* out4 = reinterpret_cast<float4*>(out + (size_t)t * D);

    float w0 = read_w[0];
    float w1 = read_w[1];
    float w2 = read_w[2];

    float4 reg_s[2];
    double sum_sq = 0.0;

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx4 = tid + i * 384;
        float4 r0 = res4[idx4];
        float4 r1 = res4[D4 + idx4];
        float4 r2 = res4[2 * D4 + idx4];
        float sx = r0.x * w0 + r1.x * w1 + r2.x * w2;
        float sy = r0.y * w0 + r1.y * w1 + r2.y * w2;
        float sz = r0.z * w0 + r1.z * w1 + r2.z * w2;
        float sw = r0.w * w0 + r1.w * w1 + r2.w * w2;
        reg_s[i] = make_float4(sx, sy, sz, sw);
        sum_sq += (double)sx * (double)sx + (double)sy * (double)sy +
                  (double)sz * (double)sz + (double)sw * (double)sw;
    }

    sum_sq = wave64_sum_f64(sum_sq);
    __shared__ double warp_sums[6];
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    double total_sq = warp_sums[0] + warp_sums[1] + warp_sums[2] +
                      warp_sums[3] + warp_sums[4] + warp_sums[5];
    double inv_rms = 1.0 / sqrt(total_sq / (double)D + (double)eps);

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx4 = tid + i * 384;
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

template <int MAX_CHUNKS>
__global__ __launch_bounds__(256) void op6_fused_vec4_wave64_kernel(
    const float* __restrict__ residual,
    const float* __restrict__ read_w,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    int n_tok, int H_hc, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;
    int lane = tid & 63;
    int wid = tid >> 6;

    const int D4 = D >> 2;
    const float4* res4 = reinterpret_cast<const float4*>(residual + (size_t)t * H_hc * D);
    const float4* gamma4 = reinterpret_cast<const float4*>(gamma);
    float4* out4 = reinterpret_cast<float4*>(out + (size_t)t * D);

    float4 reg_s[MAX_CHUNKS];
    double sum_sq = 0.0;

    if (H_hc == 3) {
        float w0 = read_w[0];
        float w1 = read_w[1];
        float w2 = read_w[2];
        #pragma unroll
        for (int i = 0; i < MAX_CHUNKS; ++i) {
            int idx4 = tid + i * 256;
            if (idx4 < D4) {
                float4 r0 = res4[idx4];
                float4 r1 = res4[(size_t)D4 + idx4];
                float4 r2 = res4[(size_t)2 * D4 + idx4];
                float sx = r0.x * w0 + r1.x * w1 + r2.x * w2;
                float sy = r0.y * w0 + r1.y * w1 + r2.y * w2;
                float sz = r0.z * w0 + r1.z * w1 + r2.z * w2;
                float sw = r0.w * w0 + r1.w * w1 + r2.w * w2;
                reg_s[i] = make_float4(sx, sy, sz, sw);
                sum_sq += (double)sx * (double)sx + (double)sy * (double)sy +
                          (double)sz * (double)sz + (double)sw * (double)sw;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < MAX_CHUNKS; ++i) {
            int idx4 = tid + i * 256;
            if (idx4 < D4) {
                float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
                for (int h = 0; h < H_hc; ++h) {
                    float w = read_w[h];
                    float4 r = res4[(size_t)h * D4 + idx4];
                    sx += r.x * w;
                    sy += r.y * w;
                    sz += r.z * w;
                    sw += r.w * w;
                }
                reg_s[i] = make_float4(sx, sy, sz, sw);
                sum_sq += (double)sx * (double)sx + (double)sy * (double)sy +
                          (double)sz * (double)sz + (double)sw * (double)sw;
            }
        }
    }

    sum_sq = wave64_sum_f64(sum_sq);
    __shared__ double warp_sums[4];
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    double total_sq = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    double inv_rms = 1.0 / sqrt(total_sq / (double)D + (double)eps);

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

__global__ __launch_bounds__(256) void op6_fused_scalar_fallback_kernel(
    const float* __restrict__ residual,
    const float* __restrict__ read_w,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    int n_tok, int H_hc, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;
    int lane = tid & 63;
    int wid = tid >> 6;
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

    sum_sq = wave64_sum_f64(sum_sq);
    __shared__ double warp_sums[4];
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();
    double inv_rms = 1.0 / sqrt((warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3]) / (double)D + (double)eps);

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
    if (aligned && n_tok <= 8 && H_hc == 3 && D == 3072) {
        op6_vec4_wave64_384t_d3072_hc3_kernel<<<n_tok, 384, 0, stream>>>(
            residual, read_w, gamma, out, n_tok, eps
        );
    } else if (aligned && (D & 3) == 0 && D <= 3072) {
        op6_fused_vec4_wave64_kernel<3><<<n_tok, 256, 0, stream>>>(
            residual, read_w, gamma, out, n_tok, H_hc, D, eps
        );
    } else if (aligned && (D & 3) == 0 && D <= 8192) {
        op6_fused_vec4_wave64_kernel<8><<<n_tok, 256, 0, stream>>>(
            residual, read_w, gamma, out, n_tok, H_hc, D, eps
        );
    } else {
        op6_fused_scalar_fallback_kernel<<<n_tok, 256, 0, stream>>>(
            residual, read_w, gamma, out, n_tok, H_hc, D, eps
        );
    }
}
