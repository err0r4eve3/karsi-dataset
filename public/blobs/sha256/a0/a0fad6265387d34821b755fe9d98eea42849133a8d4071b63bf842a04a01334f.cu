// op2_ssm_conv1d_silu: 2D tiled shared-memory transpose for coalesced x loads & y stores
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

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
        float s = acc / (1.0f + expf(-acc));
        y[(size_t)t * C + ch] = s;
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
    y[ch] = acc / (1.0f + expf(-acc));
}

__global__ __launch_bounds__(256)
void op2_ssm_conv1d_tiled_d4_kernel(
    const float* __restrict__ x, // [C, n_tok + 3]
    const float* __restrict__ w, // [C, 4]
    float* __restrict__ y,       // [n_tok, C]
    int C, int n_tok
) {
    // Tile: 64 channels x 60 output tokens (63 input tokens)
    constexpr int BLOCK_C = 64;
    constexpr int BLOCK_T = 60;
    constexpr int PAD_T = 65; // odd stride >= 63 to eliminate 32/64-bank LDS conflicts along C

    __shared__ float s_x[BLOCK_C][PAD_T];
    __shared__ float s_w[BLOCK_C][4];

    const int c0 = blockIdx.x * BLOCK_C;
    const int t0 = blockIdx.y * BLOCK_T;
    const int valid_C = min(BLOCK_C, C - c0);
    const int valid_T = min(BLOCK_T, n_tok - t0);
    const int valid_in = valid_T + 3;
    const int stride_x = n_tok + 3;

    const int tid = threadIdx.x;

    // 1. Coalesced load of w[c0..c0+valid_C, 0..3]
    {
        const int cw = tid >> 2;
        const int kw = tid & 3;
        if (cw < valid_C) {
            s_w[cw][kw] = w[(size_t)(c0 + cw) * 4 + kw];
        }
    }

    // 2. Coalesced load of x[c0..c0+valid_C, t0..t0+valid_in] along contiguous t
    {
        const int tx = tid & 63;
        const int ty = tid >> 6;
        if (tx < valid_in) {
            for (int r = ty; r < valid_C; r += 4) {
                s_x[r][tx] = x[(size_t)(c0 + r) * stride_x + (t0 + tx)];
            }
        }
    }

    __syncthreads();

    // 3. Coalesced compute + store y[t0..t0+valid_T, c0..c0+valid_C] along contiguous C
    const int cx = tid & 63;
    if (cx < valid_C) {
        const int wy = tid >> 6; // 0..3
        const int t_start = wy * 15;
        const int t_end = min(t_start + 15, valid_T);
        if (t_start < t_end) {
            const float w0 = s_w[cx][0];
            const float w1 = s_w[cx][1];
            const float w2 = s_w[cx][2];
            const float w3 = s_w[cx][3];

            float x0 = s_x[cx][t_start];
            float x1 = s_x[cx][t_start + 1];
            float x2 = s_x[cx][t_start + 2];

            float* y_ptr = y + (size_t)(t0 + t_start) * C + (c0 + cx);
            for (int t = t_start; t < t_end; ++t) {
                const float x3 = s_x[cx][t + 3];
                const float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
                const float s = acc / (1.0f + expf(-acc));
                *y_ptr = s;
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
        if (n_tok == 1 && ((((uintptr_t)x | (uintptr_t)w) & 15) == 0)) {
            int threads = 64;
            int blocks = (C + threads - 1) / threads;
            op2_ssm_conv1d_ntok1_d4_kernel<<<blocks, threads, 0, stream>>>(x, w, y, C);
            return;
        }
        dim3 block(256);
        dim3 grid((C + 63) / 64, (n_tok + 59) / 60);
        op2_ssm_conv1d_tiled_d4_kernel<<<grid, block, 0, stream>>>(x, w, y, C, n_tok);
        return;
    }

    int threads = 256;
    int blocks = (C + threads - 1) / threads;
    op2_ssm_conv1d_control_kernel<<<blocks, threads, 0, stream>>>(x, w, y, C, n_tok, d_conv);
}
