#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define TILE_C 64
#define TILE_T 61

__global__ void __launch_bounds__(256) op2_ssm_conv1d_wsm_transpose_kernel(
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
    if (n_tok <= 8) {
        // Total elements <= 64 * 11 = 704, stride_x <= 11: 1D coalesced along [c, t]
        const int total = c_count * stride_x;
        const float* x_ptr = x + (size_t)ch_base * stride_x;
        for (int idx = tid; idx < total; idx += 256) {
            int c = idx / stride_x;
            int t = idx - c * stride_x;
            smem_x[c][t] = x_ptr[idx];
        }
    } else {
        // Each of the 4 wave64s loads one channel row coalesced along t (64 lanes -> 64 contiguous floats)
        const int warp_id = tid >> 6;
        const int lane = tid & 63;
        for (int c_off = 0; c_off < c_count; c_off += 4) {
            int c = c_off + warp_id;
            if (c < c_count && lane < x_cols) {
                smem_x[c][lane] = x[(size_t)(ch_base + c) * stride_x + (t_base + lane)];
            }
        }
    }

    __syncthreads();

    // 3. Compute & coalesced store of y[t_base .. t_base + t_count, ch_base .. ch_base + c_count]
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    if (lane < c_count) {
        float w0 = smem_w[lane][0];
        float w1 = smem_w[lane][1];
        float w2 = smem_w[lane][2];
        float w3 = smem_w[lane][3];
        const int ch = ch_base + lane;

        for (int t = warp_id; t < t_count; t += 4) {
            float x0 = smem_x[lane][t];
            float x1 = smem_x[lane][t + 1];
            float x2 = smem_x[lane][t + 2];
            float x3 = smem_x[lane][t + 3];
            float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            float s = acc / (1.0f + expf(-acc));
            y[(size_t)(t_base + t) * C + ch] = s;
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
    dim3 grid((C + TILE_C - 1) / TILE_C, (n_tok + TILE_T - 1) / TILE_T);
    op2_ssm_conv1d_wsm_transpose_kernel<<<grid, 256, 0, stream>>>(x, w, y, C, n_tok);
}
