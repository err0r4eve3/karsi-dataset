#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define TILE_C 64
#define TILE_T_MED 29
#define TILE_T_LRG 61

// Fast path for n_tok == 1: 64 threads/block -> 264 blocks across 56 CUs (balanced occupancy)
__global__ void __launch_bounds__(64) op2_ssm_conv1d_ntok1_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int C
) {
    const int ch = blockIdx.x * 64 + threadIdx.x;
    if (ch >= C) return;
    float4 xv = reinterpret_cast<const float4*>(x)[ch];
    float4 wv = reinterpret_cast<const float4*>(w)[ch];
    float acc = xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    y[ch] = acc / (1.0f + expf(-acc));
}

// Fast path for 2 <= n_tok <= 16: single wave64 per block (264 blocks across 56 CUs)
__global__ void __launch_bounds__(64) op2_ssm_conv1d_small_t_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int C, int n_tok
) {
    __shared__ float smem_x[TILE_C][20];
    const int ch_base = blockIdx.x * TILE_C;
    const int lane = threadIdx.x;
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

// Medium n_tok (17..256): TILE_C=64, TILE_T=29, WSM=8448B, 128 threads (8 warps/PEU)
__global__ void __launch_bounds__(128) op2_ssm_conv1d_wsm_med_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int C, int n_tok
) {
    __shared__ float smem_x[TILE_C][33];

    const int ch_base = blockIdx.x * TILE_C;
    const int t_base = blockIdx.y * TILE_T_MED;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int stride_x = n_tok + 3;

    int c_count = C - ch_base;
    if (c_count > TILE_C) c_count = TILE_C;
    int t_count = n_tok - t_base;
    if (t_count > TILE_T_MED) t_count = TILE_T_MED;
    const int x_cols = t_count + 3;

    const int sub_r = lane >> 5;
    const int sub_c = lane & 31;
    const float* x_tile = x + (size_t)ch_base * stride_x + t_base;
    for (int c_off = 0; c_off < c_count; c_off += 4) {
        int c = c_off + (warp_id << 1) + sub_r;
        if (c < c_count && sub_c < x_cols) {
            smem_x[c][sub_c] = x_tile[(size_t)c * stride_x + sub_c];
        }
    }

    __syncthreads();

    const int t_slice = (t_count + 1) >> 1;
    const int t_lo = warp_id * t_slice;
    int t_hi = t_lo + t_slice;
    if (t_hi > t_count) t_hi = t_count;

    if (lane < c_count && t_lo < t_hi) {
        const int ch = ch_base + lane;
        const float4 wv = reinterpret_cast<const float4*>(w)[ch];
        const float w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;

        float x0 = smem_x[lane][t_lo];
        float x1 = smem_x[lane][t_lo + 1];
        float x2 = smem_x[lane][t_lo + 2];

        float* y_ptr = y + (size_t)(t_base + t_lo) * C + ch;
        const int steps = t_hi - t_lo;
        for (int s = 0; s < steps; ++s) {
            float x3 = smem_x[lane][t_lo + s + 3];
            float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            y_ptr[(size_t)s * C] = acc / (1.0f + expf(-acc));
            x0 = x1;
            x1 = x2;
            x2 = x3;
        }
    }
}

// Large n_tok (>256): TILE_C=64, TILE_T=61 (x_cols<=64), WSM=16640B, 128 threads, no smem_w
__global__ void __launch_bounds__(128) op2_ssm_conv1d_wsm_lrg_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int C, int n_tok
) {
    __shared__ float smem_x[TILE_C][65];

    const int ch_base = blockIdx.x * TILE_C;
    const int t_base = blockIdx.y * TILE_T_LRG;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int stride_x = n_tok + 3;

    int c_count = C - ch_base;
    if (c_count > TILE_C) c_count = TILE_C;
    int t_count = n_tok - t_base;
    if (t_count > TILE_T_LRG) t_count = TILE_T_LRG;
    const int x_cols = t_count + 3;

    const float* x_tile = x + (size_t)ch_base * stride_x + t_base;
    for (int c_off = 0; c_off < c_count; c_off += 2) {
        int c = c_off + warp_id;
        if (c < c_count && lane < x_cols) {
            smem_x[c][lane] = x_tile[(size_t)c * stride_x + lane];
        }
    }

    __syncthreads();

    const int t_slice = (t_count + 1) >> 1;
    const int t_lo = warp_id * t_slice;
    int t_hi = t_lo + t_slice;
    if (t_hi > t_count) t_hi = t_count;

    if (lane < c_count && t_lo < t_hi) {
        const int ch = ch_base + lane;
        const float4 wv = reinterpret_cast<const float4*>(w)[ch];
        const float w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;

        float x0 = smem_x[lane][t_lo];
        float x1 = smem_x[lane][t_lo + 1];
        float x2 = smem_x[lane][t_lo + 2];

        float* y_ptr = y + (size_t)(t_base + t_lo) * C + ch;
        const int steps = t_hi - t_lo;
        for (int s = 0; s < steps; ++s) {
            float x3 = smem_x[lane][t_lo + s + 3];
            float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            y_ptr[(size_t)s * C] = acc / (1.0f + expf(-acc));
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
        int blocks = (C + 63) / 64;
        op2_ssm_conv1d_ntok1_kernel<<<blocks, 64, 0, stream>>>(x, w, y, C);
        return;
    }
    if (n_tok <= 16) {
        int blocks = (C + TILE_C - 1) / TILE_C;
        op2_ssm_conv1d_small_t_kernel<<<blocks, 64, 0, stream>>>(x, w, y, C, n_tok);
        return;
    }
    if (n_tok <= 256) {
        dim3 grid((C + TILE_C - 1) / TILE_C, (n_tok + TILE_T_MED - 1) / TILE_T_MED);
        op2_ssm_conv1d_wsm_med_kernel<<<grid, 128, 0, stream>>>(x, w, y, C, n_tok);
        return;
    }
    dim3 grid((C + TILE_C - 1) / TILE_C, (n_tok + TILE_T_LRG - 1) / TILE_T_LRG);
    op2_ssm_conv1d_wsm_lrg_kernel<<<grid, 128, 0, stream>>>(x, w, y, C, n_tok);
}
