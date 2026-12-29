// op2_ssm_conv1d_silu: Hardware SFU fast_silu (__expf + __frcp_rn) + optimized small-n_tok (<=12 / <=32) & tiled56 float4 kernels
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float fast_silu(float x) {
    return x * __frcp_rn(1.0f + __expf(-x));
}

__global__ void op2_ssm_conv1d_control_kernel(
    const float* __restrict__ x, // [C, n_tok + d_conv - 1]
    const float* __restrict__ w, // [C, d_conv]
    float* __restrict__ y,       // [n_tok, C]
    int C, int n_tok, int d_conv
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;

    const int stride_x = n_tok + d_conv - 1;
    const float* x_row = x + (size_t)ch * stride_x;
    const float* w_row = w + (size_t)ch * d_conv;

    for (int t = 0; t < n_tok; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < d_conv; ++k) {
            acc += x_row[t + k] * w_row[k];
        }
        y[(size_t)t * C + ch] = fast_silu(acc);
    }
}

__global__ __launch_bounds__(64)
void op2_ssm_conv1d_ntok1_d4_kernel(
    const float* __restrict__ x, // [C, 4]
    const float* __restrict__ w, // [C, 4]
    float* __restrict__ y,       // [1, C]
    int C
) {
    const int ch = blockIdx.x * 64 + threadIdx.x;
    if (ch >= C) return;

    const float4 xv = reinterpret_cast<const float4*>(x)[ch];
    const float4 wv = reinterpret_cast<const float4*>(w)[ch];
    const float acc = xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    y[ch] = fast_silu(acc);
}

// Fast path for tiny n_tok (2 <= n_tok <= 12): 256 threads, 16x16 load (4 steps), 4.35 KiB SMEM -> 8 warps/PEU
template <bool W_ALIGNED>
__global__ __launch_bounds__(256)
void op2_ssm_conv1d_tiny_d4_kernel(
    const float* __restrict__ x, // [C, n_tok + 3]
    const float* __restrict__ w, // [C, 4]
    float* __restrict__ y,       // [n_tok, C]
    int C, int n_tok
) {
    constexpr int BLOCK_C = 64;
    constexpr int PAD_T = 17; // odd >= 15 -> 0 LDS bank conflicts

    __shared__ float s_x[BLOCK_C][PAD_T]; // 4352 B

    const int c0 = blockIdx.x * BLOCK_C;
    const int valid_C = min(BLOCK_C, C - c0);
    const int valid_in = n_tok + 3; // <= 15
    const int stride_x = valid_in;

    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4; // 0..15 -> 16 rows/step, only 4 steps
    if (tx < valid_in) {
        for (int r = ty; r < valid_C; r += 16) {
            s_x[r][tx] = x[(size_t)(c0 + r) * stride_x + tx];
        }
    }

    __syncthreads();

    const int cx = tid & 63;
    if (cx < valid_C) {
        const int wy = tid >> 6; // 0..3
        if (wy < n_tok) {
            const float* w_ptr = w + (size_t)(c0 + cx) * 4;
            float w0, w1, w2, w3;
            if constexpr (W_ALIGNED) {
                const float4 wv = *reinterpret_cast<const float4*>(w_ptr);
                w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
            } else {
                w0 = w_ptr[0]; w1 = w_ptr[1]; w2 = w_ptr[2]; w3 = w_ptr[3];
            }

            float* y_ptr = y + (size_t)wy * C + (c0 + cx);
            const size_t y_step = (size_t)4 * C;
            for (int t = wy; t < n_tok; t += 4) {
                const float acc = s_x[cx][t] * w0 + s_x[cx][t + 1] * w1 + s_x[cx][t + 2] * w2 + s_x[cx][t + 3] * w3;
                *y_ptr = fast_silu(acc);
                y_ptr += y_step;
            }
        }
    }
}

// Fast path for small n_tok (13 <= n_tok <= 32): 256 threads, 5.38 KiB SMEM -> 8 warps/PEU
template <bool W_ALIGNED>
__global__ __launch_bounds__(256)
void op2_ssm_conv1d_small_d4_kernel(
    const float* __restrict__ x, // [C, n_tok + 3]
    const float* __restrict__ w, // [C, 4]
    float* __restrict__ y,       // [n_tok, C]
    int C, int n_tok
) {
    constexpr int BLOCK_C = 64;
    constexpr int BLOCK_T = 16;
    constexpr int PAD_T = 21; // odd >= 19 -> 0 LDS bank conflicts

    __shared__ float s_x[BLOCK_C][PAD_T]; // 5376 B

    const int c0 = blockIdx.x * BLOCK_C;
    const int t0 = blockIdx.y * BLOCK_T;
    const int valid_C = min(BLOCK_C, C - c0);
    const int valid_T = min(BLOCK_T, n_tok - t0);
    const int valid_in = valid_T + 3;
    const int stride_x = n_tok + 3;

    const int tid = threadIdx.x;
    const int tx = tid & 31;
    const int ty = tid >> 5;
    if (tx < valid_in) {
        for (int r = ty; r < valid_C; r += 8) {
            s_x[r][tx] = x[(size_t)(c0 + r) * stride_x + (t0 + tx)];
        }
    }

    __syncthreads();

    const int cx = tid & 63;
    if (cx < valid_C) {
        const int wy = tid >> 6; // 0..3
        const int t_start = wy * 4;
        const int t_end = min(t_start + 4, valid_T);
        if (t_start < t_end) {
            const float* w_ptr = w + (size_t)(c0 + cx) * 4;
            float w0, w1, w2, w3;
            if constexpr (W_ALIGNED) {
                const float4 wv = *reinterpret_cast<const float4*>(w_ptr);
                w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
            } else {
                w0 = w_ptr[0]; w1 = w_ptr[1]; w2 = w_ptr[2]; w3 = w_ptr[3];
            }

            float x0 = s_x[cx][t_start];
            float x1 = s_x[cx][t_start + 1];
            float x2 = s_x[cx][t_start + 2];
            float* y_ptr = y + (size_t)(t0 + t_start) * C + (c0 + cx);
            for (int t = t_start; t < t_end; ++t) {
                const float x3 = s_x[cx][t + 3];
                const float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
                *y_ptr = fast_silu(acc);
                y_ptr += C;
                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
        }
    }
}

// Main path for n_tok > 32: 512 threads (8 warps), 16128 B SMEM (<= 16 KiB -> 8 warps/PEU), float4 global loads
template <bool W_ALIGNED>
__global__ __launch_bounds__(512)
void op2_ssm_conv1d_tiled56_d4_kernel(
    const float* __restrict__ x, // [C, n_tok + 3]
    const float* __restrict__ w, // [C, 4]
    float* __restrict__ y,       // [n_tok, C]
    int C, int n_tok
) {
    constexpr int BLOCK_C = 64;
    constexpr int BLOCK_T = 56;
    constexpr int PAD_T = 63; // odd >= 59 -> 0 LDS bank conflicts along C

    __shared__ float s_x[BLOCK_C][PAD_T]; // 64 * 63 * 4 = 16128 B

    const int c0 = blockIdx.x * BLOCK_C;
    const int t0 = blockIdx.y * BLOCK_T;
    const int valid_C = min(BLOCK_C, C - c0);
    const int valid_T = min(BLOCK_T, n_tok - t0);
    const int valid_in = valid_T + 3; // <= 59
    const int stride_x = n_tok + 3;
    const size_t total_x = (size_t)C * stride_x;

    const int tid = threadIdx.x;

    // 1. Vectorized 128-bit aligned load of x into s_x: 32 rows/step * 16 float4/row = 512 threads
    const int j = tid & 15;
    const int r0 = tid >> 4; // 0..31
    for (int r = r0; r < valid_C; r += 32) {
        const size_t idx0 = (size_t)(c0 + r) * stride_x + t0;
        const float* row_ptr = x + idx0;
        const int align_miss = (int)(((uintptr_t)row_ptr & 15ULL) >> 2);
        if (idx0 >= (size_t)align_miss && idx0 + 64 <= total_x) {
            const float4 v = reinterpret_cast<const float4*>(row_ptr - align_miss)[j];
            const int base = (j << 2) - align_miss;
            if (base >= 0 && base < valid_in) s_x[r][base] = v.x;
            if (base + 1 >= 0 && base + 1 < valid_in) s_x[r][base + 1] = v.y;
            if (base + 2 >= 0 && base + 2 < valid_in) s_x[r][base + 2] = v.z;
            if (base + 3 >= 0 && base + 3 < valid_in) s_x[r][base + 3] = v.w;
        } else {
            for (int pos = j; pos < valid_in; pos += 16) {
                s_x[r][pos] = row_ptr[pos];
            }
        }
    }

    __syncthreads();

    // 2. 8 waves x 64 channels: 7 tokens per wave with 3-tap register shift + coalesced stores
    const int cx = tid & 63;
    if (cx < valid_C) {
        const int wy = tid >> 6; // 0..7
        const int t_start = wy * 7;
        const int t_end = min(t_start + 7, valid_T);
        if (t_start < t_end) {
            const float* w_ptr = w + (size_t)(c0 + cx) * 4;
            float w0, w1, w2, w3;
            if constexpr (W_ALIGNED) {
                const float4 wv = *reinterpret_cast<const float4*>(w_ptr);
                w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
            } else {
                w0 = w_ptr[0]; w1 = w_ptr[1]; w2 = w_ptr[2]; w3 = w_ptr[3];
            }

            float x0 = s_x[cx][t_start];
            float x1 = s_x[cx][t_start + 1];
            float x2 = s_x[cx][t_start + 2];

            float* y_ptr = y + (size_t)(t0 + t_start) * C + (c0 + cx);
            for (int t = t_start; t < t_end; ++t) {
                const float x3 = s_x[cx][t + 3];
                const float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
                *y_ptr = fast_silu(acc);
                y_ptr += C;
                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
        }
    }
}

void launch_op2_ssm_conv1d(
    const float* x, const float* w, float* y,
    int C, int n_tok, int d_conv, cudaStream_t stream
) {
    if (C <= 0 || n_tok <= 0) return;

    if (d_conv == 4) {
        const bool w_aligned = (((uintptr_t)w & 15ULL) == 0);
        if (n_tok == 1 && w_aligned && (((uintptr_t)x & 15ULL) == 0)) {
            int threads = 64;
            int blocks = (C + threads - 1) / threads;
            op2_ssm_conv1d_ntok1_d4_kernel<<<blocks, threads, 0, stream>>>(x, w, y, C);
            return;
        }
        if (n_tok <= 12) {
            dim3 block(256);
            dim3 grid((C + 63) / 64);
            if (w_aligned) {
                op2_ssm_conv1d_tiny_d4_kernel<true><<<grid, block, 0, stream>>>(x, w, y, C, n_tok);
            } else {
                op2_ssm_conv1d_tiny_d4_kernel<false><<<grid, block, 0, stream>>>(x, w, y, C, n_tok);
            }
            return;
        }
        if (n_tok <= 32) {
            dim3 block(256);
            dim3 grid((C + 63) / 64, (n_tok + 15) / 16);
            if (w_aligned) {
                op2_ssm_conv1d_small_d4_kernel<true><<<grid, block, 0, stream>>>(x, w, y, C, n_tok);
            } else {
                op2_ssm_conv1d_small_d4_kernel<false><<<grid, block, 0, stream>>>(x, w, y, C, n_tok);
            }
            return;
        }
        dim3 block(512);
        dim3 grid((C + 63) / 64, (n_tok + 55) / 56);
        if (w_aligned) {
            op2_ssm_conv1d_tiled56_d4_kernel<true><<<grid, block, 0, stream>>>(x, w, y, C, n_tok);
        } else {
            op2_ssm_conv1d_tiled56_d4_kernel<false><<<grid, block, 0, stream>>>(x, w, y, C, n_tok);
        }
        return;
    }

    int threads = 256;
    int blocks = (C + threads - 1) / threads;
    op2_ssm_conv1d_control_kernel<<<blocks, threads, 0, stream>>>(x, w, y, C, n_tok, d_conv);
}
