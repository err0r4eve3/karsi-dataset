// Step 6: Remove __launch_bounds__(256) so mxcc targets 8 warps/PEU (<=64 MTregs) instead
// of relaxing to 88 MTregs (5 warps/PEU), restoring 2-CTA/PEU occupancy on large n_tok while
// keeping wave64 shuffle reduction; also use 384 threads (6 warps) for small n_tok <= 8.
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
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

__global__ void fused_add_rms_norm_vec4_wave64_384t_kernel(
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
    int lane = tid & 63;
    int wid = tid >> 6;

    const int D4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t * D);
    const float4* r4 = reinterpret_cast<const float4*>(residual + (size_t)t * D);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* s4 = reinterpret_cast<float4*>(sum_out + (size_t)t * D);
    float4* o4 = reinterpret_cast<float4*>(norm_out + (size_t)t * D);

    float4 reg_s[5];
    double sq = 0.0;

    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int idx4 = tid + i * 384;
        if (idx4 < D4) {
            float4 xv = x4[idx4];
            float4 rv = r4[idx4];
            float sx = xv.x + rv.x;
            float sy = xv.y + rv.y;
            float sz = xv.z + rv.z;
            float sw = xv.w + rv.w;
            float4 sv = make_float4(sx, sy, sz, sw);
            reg_s[i] = sv;
            s4[idx4] = sv;
            sq += (double)sx * (double)sx + (double)sy * (double)sy +
                  (double)sz * (double)sz + (double)sw * (double)sw;
        }
    }

    sq = wave64_sum_f64(sq);
    __shared__ double warp_sums[6];
    if (lane == 0) warp_sums[wid] = sq;
    __syncthreads();

    double total_sq = warp_sums[0] + warp_sums[1] + warp_sums[2] +
                      warp_sums[3] + warp_sums[4] + warp_sums[5];
    double inv = 1.0 / sqrt(total_sq / (double)D + (double)eps);

    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int idx4 = tid + i * 384;
        if (idx4 < D4) {
            float4 wv = w4[idx4];
            float4 sv = reg_s[i];
            o4[idx4] = make_float4(
                (float)((double)sv.x * inv * (double)wv.x),
                (float)((double)sv.y * inv * (double)wv.y),
                (float)((double)sv.z * inv * (double)wv.z),
                (float)((double)sv.w * inv * (double)wv.w)
            );
        }
    }
}

template <int MAX_CHUNKS>
__global__ void fused_add_rms_norm_vec4_wave64_kernel(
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
    int lane = tid & 63;
    int wid = tid >> 6;

    const int D4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t * D);
    const float4* r4 = reinterpret_cast<const float4*>(residual + (size_t)t * D);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* s4 = reinterpret_cast<float4*>(sum_out + (size_t)t * D);
    float4* o4 = reinterpret_cast<float4*>(norm_out + (size_t)t * D);

    float4 reg_s[MAX_CHUNKS];
    double sq = 0.0;

    #pragma unroll
    for (int i = 0; i < MAX_CHUNKS; ++i) {
        int idx4 = tid + i * 256;
        if (idx4 < D4) {
            float4 xv = x4[idx4];
            float4 rv = r4[idx4];
            float sx = xv.x + rv.x;
            float sy = xv.y + rv.y;
            float sz = xv.z + rv.z;
            float sw = xv.w + rv.w;
            float4 sv = make_float4(sx, sy, sz, sw);
            reg_s[i] = sv;
            s4[idx4] = sv;
            sq += (double)sx * (double)sx + (double)sy * (double)sy +
                  (double)sz * (double)sz + (double)sw * (double)sw;
        }
    }

    sq = wave64_sum_f64(sq);
    __shared__ double warp_sums[4];
    if (lane == 0) warp_sums[wid] = sq;
    __syncthreads();

    double total_sq = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    double inv = 1.0 / sqrt(total_sq / (double)D + (double)eps);

    #pragma unroll
    for (int i = 0; i < MAX_CHUNKS; ++i) {
        int idx4 = tid + i * 256;
        if (idx4 < D4) {
            float4 wv = w4[idx4];
            float4 sv = reg_s[i];
            o4[idx4] = make_float4(
                (float)((double)sv.x * inv * (double)wv.x),
                (float)((double)sv.y * inv * (double)wv.y),
                (float)((double)sv.z * inv * (double)wv.z),
                (float)((double)sv.w * inv * (double)wv.w)
            );
        }
    }
}

__global__ void fused_add_rms_norm_scalar_fallback_kernel(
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
    int lane = tid & 63;
    int wid = tid >> 6;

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

    sq = wave64_sum_f64(sq);
    __shared__ double warp_sums[4];
    if (lane == 0) warp_sums[wid] = sq;
    __syncthreads();
    double inv = 1.0 / sqrt((warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3]) / (double)D + (double)eps);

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
    bool aligned = (((uintptr_t)x | (uintptr_t)residual | (uintptr_t)weight | (uintptr_t)sum_out | (uintptr_t)norm_out) & 15) == 0;
    if (aligned && n_tok <= 8 && (D & 3) == 0 && D <= 7680) {
        fused_add_rms_norm_vec4_wave64_384t_kernel<<<n_tok, 384, 0, stream>>>(
            x, residual, weight, sum_out, norm_out, n_tok, D, eps
        );
    } else if (aligned && (D & 3) == 0 && D <= 7168) {
        fused_add_rms_norm_vec4_wave64_kernel<7><<<n_tok, 256, 0, stream>>>(
            x, residual, weight, sum_out, norm_out, n_tok, D, eps
        );
    } else if (aligned && (D & 3) == 0 && D <= 16384) {
        fused_add_rms_norm_vec4_wave64_kernel<16><<<n_tok, 256, 0, stream>>>(
            x, residual, weight, sum_out, norm_out, n_tok, D, eps
        );
    } else {
        fused_add_rms_norm_scalar_fallback_kernel<<<n_tok, 256, 0, stream>>>(
            x, residual, weight, sum_out, norm_out, n_tok, D, eps
        );
    }
}
