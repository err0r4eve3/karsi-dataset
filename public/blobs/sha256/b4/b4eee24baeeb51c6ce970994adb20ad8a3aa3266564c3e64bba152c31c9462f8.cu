#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define TILE_C 64
#define TILE_T 61

// Fast path for n_tok == 1: x is [C, 4], w is [C, 4], y is [1, C]
__global__ void __launch_bounds__(128) op2_ssm_conv1d_ntok1_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int C
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float4 xv = reinterpret_cast<const float4*>(x)[ch];
    float4 wv = reinterpret_cast<const float4*>(w)[ch];
    float acc = xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    y[ch] = acc / (1.0f + expf(-acc));
}

// Fast path for 2 <= n_tok <= 16: single wave64 per block (264 blocks across 56 CUs), 1D coalesced x load
__global__ void __launch_bounds__(64) op2_ssm_conv1d_small_t_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int C, int n_tok
) {
    __shared__ float smem_x[TILE_C][20]; // max stride_x = 16 + 3 = 19, padded to 20
    const int ch_base = blockIdx.x * TILE_C;
    const int lane = threadIdx.x; // 0..63
    const int stride_x = n_tok + 3;

    int c_count = C - ch_base;
    if (c_count > TILE_C) c_count = TILE_C;

    const int total = c_count * stride_x;
    const float* x_ptr = x + (size_t)ch_base * stride_x;
    for (int idx = lane; idx < total; idx += 64) {
        int c = idx / stride_x;
        int t = idx - c * stride_x;
        smem_x[c][t] = x_ptr[idx];
    }

    __syncthreads();

    if (lane < c_count) {
        const int ch = ch_base + lane;
        float4 wv = reinterpret_cast<const float4*>(w)[ch];
        float w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;

        float x0 = smem_x[lane][0];
        float x1 = smem_x[lane][1];
        float x2 = smem_x[lane][2];
        for (int t = 0; t < n_tok; ++t) {
            float x3 = smem_x[lane][t + 3];
            float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            y[(size_t)t * C + ch] = acc / (1.0f + expf(-acc));
            x0 = x1;
            x1 = x2;
            x2 = x3;
        }
    }
}

// General path for n_tok > 16: coalesced WSM transpose + sliding-register per-warp t slices
__global__ void __launch_bounds__(256) op2_ssm_conv1d_wsm_slide_kernel(
    const float* __restrict__ x, // [C, n_tok + 3]
    const float* __restrict__ w, // [C, 4]
    float* __restrict__ y,       // [n_tok, C]
    int C, int n_tok
) {
    __shared__ float smem_x[TILE_C][65];
    __shared__ float smem_w[TILE_C][5];

    const int ch_base = blockIdx.x * TILE_C;
    const int t_base = blockIdx.y * TILE_T;
    const int tid = threadIdx.x;
    const int stride_x = n_tok + 3;

    int c_count = C - ch_base;
    if (c_count > TILE_C) c_count = TILE_C;
    int t_count = n_tok - t_base;
    if (t_count > TILE_T) t_count = TILE_T;

    // 1. Coalesced load of w[ch_base .. ch_base + c_count, 4]
    {
        int c = tid >> 2;
        int k = tid & 3;
        if (c < c_count) {
            smem_w[c][k] = w[(size_t)(ch_base + c) * 4 + k];
        }
    }

    // 2. Coalesced load of x[ch_base .. ch_base + c_count, t_base .. t_base + t_count + 3]
    const int x_cols = t_count + 3;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    for (int c_off = 0; c_off < c_count; c_off += 4) {
        int c = c_off + warp_id;
        if (c < c_count && lane < x_cols) {
            smem_x[c][lane] = x[(size_t)(ch_base + c) * stride_x + (t_base + lane)];
        }
    }

    __syncthreads();

    // 3. Contiguous t slice per warp with sliding-window register taps
    const int t_slice = (t_count + 3) >> 2;
    const int t_lo = warp_id * t_slice;
    int t_hi = t_lo + t_slice;
    if (t_hi > t_count) t_hi = t_count;

    if (lane < c_count && t_lo < t_hi) {
        const float w0 = smem_w[lane][0];
        const float w1 = smem_w[lane][1];
        const float w2 = smem_w[lane][2];
        const float w3 = smem_w[lane][3];
        const int ch = ch_base + lane;

        float x0 = smem_x[lane][t_lo];
        float x1 = smem_x[lane][t_lo + 1];
        float x2 = smem_x[lane][t_lo + 2];

        for (int t = t_lo; t < t_hi; ++t) {
            float x3 = smem_x[lane][t + 3];
            float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            y[(size_t)(t_base + t) * C + ch] = acc / (1.0f + expf(-acc));
            x0 = x1;
            x1 = x2;
            x2 = x3;
        }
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
    if (d_conv != 4) {
        int threads = 256;
        int blocks = (C + threads - 1) / threads;
        op2_ssm_conv1d_generic_kernel<<<blocks, threads, 0, stream>>>(x, w, y, C, n_tok, d_conv);
        return;
    }
    if (n_tok == 1) {
        int blocks = (C + 127) / 128;
        op2_ssm_conv1d_ntok1_kernel<<<blocks, 128, 0, stream>>>(x, w, y, C);
        return;
    }
    if (n_tok <= 16) {
        int blocks = (C + TILE_C - 1) / TILE_C;
        op2_ssm_conv1d_small_t_kernel<<<blocks, 64, 0, stream>>>(x, w, y, C, n_tok);
        return;
    }
    dim3 grid((C + TILE_C - 1) / TILE_C, (n_tok + TILE_T - 1) / TILE_T);
    op2_ssm_conv1d_wsm_slide_kernel<<<grid, 256, 0, stream>>>(x, w, y, C, n_tok);
}
