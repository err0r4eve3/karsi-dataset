#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

__device__ __forceinline__ float wave64_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 32);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 16);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* warp_sums) {
    int tid = threadIdx.x;
    int lane = tid & 63;
    int wid = tid >> 6;

    v = wave64_reduce_sum(v);
    if (lane == 0) {
        warp_sums[wid] = v;
    }
    __syncthreads();

    float total = 0.0f;
    if (tid < 64) {
        // blockDim.x == 256 -> 4 warps
        total = (tid < 4) ? warp_sums[tid] : 0.0f;
        total = wave64_reduce_sum(total);
    }
    if (tid == 0) {
        warp_sums[0] = total;
    }
    __syncthreads();
    return warp_sums[0];
}

// Fast path: D % 4 == 0, aligned pointers, and D/4 <= MAX_V4 * 256.
// Sum values stay in registers, avoiding both reread of sum_out and shared row storage.
template <int MAX_V4>
__global__ void fused_add_rms_norm_vec_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ sum_out,
    float* __restrict__ norm_out,
    int n_tok,
    int D,
    float eps
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;

    int tid = threadIdx.x;
    int nvec = D >> 2;

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t * D);
    const float4* r4 = reinterpret_cast<const float4*>(residual + (size_t)t * D);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* sum4 = reinterpret_cast<float4*>(sum_out + (size_t)t * D);
    float4* out4 = reinterpret_cast<float4*>(norm_out + (size_t)t * D);

    __shared__ float warp_sums[32];

    float4 vals[MAX_V4];
    float sq = 0.0f;

    #pragma unroll
    for (int k = 0; k < MAX_V4; ++k) {
        int idx = tid + k * 256;
        if (idx < nvec) {
            float4 a = x4[idx];
            float4 b = r4[idx];
            float4 s;
            s.x = a.x + b.x;
            s.y = a.y + b.y;
            s.z = a.z + b.z;
            s.w = a.w + b.w;
            sq += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
            sum4[idx] = s;
            vals[k] = s;
        }
    }

    float total = block_reduce_sum_256(sq, warp_sums);
    float inv = rsqrtf(total / (float)D + eps);

    #pragma unroll
    for (int k = 0; k < MAX_V4; ++k) {
        int idx = tid + k * 256;
        if (idx < nvec) {
            float4 s = vals[k];
            float4 w = w4[idx];
            float4 o;
            o.x = s.x * inv * w.x;
            o.y = s.y * inv * w.y;
            o.z = s.z * inv * w.z;
            o.w = s.w * inv * w.w;
            out4[idx] = o;
        }
    }
}

// Vectorized fallback for D > 8192: writes sum_out in pass 1 and re-reads it from L2.
__global__ void fused_add_rms_norm_vec_large_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ sum_out,
    float* __restrict__ norm_out,
    int n_tok,
    int D,
    float eps
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;

    int tid = threadIdx.x;
    int nvec = D >> 2;

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t * D);
    const float4* r4 = reinterpret_cast<const float4*>(residual + (size_t)t * D);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* sum4 = reinterpret_cast<float4*>(sum_out + (size_t)t * D);
    float4* out4 = reinterpret_cast<float4*>(norm_out + (size_t)t * D);

    __shared__ float warp_sums[32];

    float sq = 0.0f;
    for (int idx = tid; idx < nvec; idx += 256) {
        float4 a = x4[idx];
        float4 b = r4[idx];
        float4 s;
        s.x = a.x + b.x;
        s.y = a.y + b.y;
        s.z = a.z + b.z;
        s.w = a.w + b.w;
        sq += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
        sum4[idx] = s;
    }

    float total = block_reduce_sum_256(sq, warp_sums);
    float inv = rsqrtf(total / (float)D + eps);

    for (int idx = tid; idx < nvec; idx += 256) {
        float4 s = sum4[idx];
        float4 w = w4[idx];
        float4 o;
        o.x = s.x * inv * w.x;
        o.y = s.y * inv * w.y;
        o.z = s.z * inv * w.z;
        o.w = s.w * inv * w.w;
        out4[idx] = o;
    }
}

// Generic scalar fallback for unaligned pointers or D not divisible by 4.
__global__ void fused_add_rms_norm_scalar_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ sum_out,
    float* __restrict__ norm_out,
    int n_tok,
    int D,
    float eps
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;

    int tid = threadIdx.x;
    const float* xr = x + (size_t)t * D;
    const float* rr = residual + (size_t)t * D;
    float* sr = sum_out + (size_t)t * D;
    float* orow = norm_out + (size_t)t * D;

    __shared__ float warp_sums[32];

    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float s = xr[d] + rr[d];
        sr[d] = s;
        sq += s * s;
    }

    float total = block_reduce_sum_256(sq, warp_sums);
    float inv = rsqrtf(total / (float)D + eps);

    for (int d = tid; d < D; d += 256) {
        float s = sr[d];
        orow[d] = s * inv * weight[d];
    }
}

void launch_fused_add_rms_norm(
    const float* x, const float* residual, const float* weight,
    float* sum_out, float* norm_out,
    int n_tok, int D, float eps, cudaStream_t stream
) {
    if (n_tok <= 0 || D <= 0) return;

    bool aligned16 =
        (((uintptr_t)x | (uintptr_t)residual | (uintptr_t)weight |
          (uintptr_t)sum_out | (uintptr_t)norm_out) & (uintptr_t)15) == 0;

    if (aligned16 && ((D & 3) == 0)) {
        int nvec = D >> 2;
        if (nvec <= 256) {
            fused_add_rms_norm_vec_kernel<1><<<n_tok, 256, 0, stream>>>(
                x, residual, weight, sum_out, norm_out, n_tok, D, eps);
        } else if (nvec <= 512) {
            fused_add_rms_norm_vec_kernel<2><<<n_tok, 256, 0, stream>>>(
                x, residual, weight, sum_out, norm_out, n_tok, D, eps);
        } else if (nvec <= 1024) {
            fused_add_rms_norm_vec_kernel<4><<<n_tok, 256, 0, stream>>>(
                x, residual, weight, sum_out, norm_out, n_tok, D, eps);
        } else if (nvec <= 2048) {
            fused_add_rms_norm_vec_kernel<8><<<n_tok, 256, 0, stream>>>(
                x, residual, weight, sum_out, norm_out, n_tok, D, eps);
        } else {
            fused_add_rms_norm_vec_large_kernel<<<n_tok, 256, 0, stream>>>(
                x, residual, weight, sum_out, norm_out, n_tok, D, eps);
        }
    } else {
        fused_add_rms_norm_scalar_kernel<<<n_tok, 256, 0, stream>>>(
            x, residual, weight, sum_out, norm_out, n_tok, D, eps);
    }
}
