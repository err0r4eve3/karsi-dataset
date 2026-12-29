#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

// Fused SiLU-and-mul, 2D schedule:
//   blockIdx.x * blockDim.x + threadIdx.x -> float4 lane within a row (coalesced)
//   blockIdx.y                            -> token row, strided by gridDim.y
// No per-element 64-bit div/mod; identical arithmetic to baseline (IEEE expf,
// FP32 div) so signed ULP bias is unchanged.
__global__ void silu_mul_vec4_rows(const float* __restrict__ gate_up,
                                   float* __restrict__ out,
                                   int n_tok, int D) {
    const int Dv = D >> 2;
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= Dv) return;

    const size_t lane = (size_t)(v << 2);
    const size_t row_gate = (size_t)(D << 1);
    const size_t row_out = (size_t)D;

    for (int t = blockIdx.y; t < n_tok; t += gridDim.y) {
        const size_t src = (size_t)t * row_gate + lane;
        const float4 g = *reinterpret_cast<const float4*>(gate_up + src);
        const float4 u = *reinterpret_cast<const float4*>(gate_up + src + row_out);

        float4 o;
        o.x = g.x / (1.0f + expf(-g.x)) * u.x;
        o.y = g.y / (1.0f + expf(-g.y)) * u.y;
        o.z = g.z / (1.0f + expf(-g.z)) * u.z;
        o.w = g.w / (1.0f + expf(-g.w)) * u.w;

        *reinterpret_cast<float4*>(out + (size_t)t * row_out + lane) = o;
    }
}

// Scalar fallback (D % 4 != 0): fused single pass, 2D schedule as well.
__global__ void silu_mul_scalar_rows(const float* __restrict__ gate_up,
                                     float* __restrict__ out,
                                     int n_tok, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;

    const size_t row_gate = (size_t)(D << 1);
    const size_t row_out = (size_t)D;

    for (int t = blockIdx.y; t < n_tok; t += gridDim.y) {
        const size_t src = (size_t)t * row_gate + (size_t)d;
        const float g = gate_up[src];
        out[(size_t)t * row_out + (size_t)d] =
            g / (1.0f + expf(-g)) * gate_up[src + row_out];
    }
}

void launch_silu_and_mul(
    const float* gate_up, float* workspace, float* out,
    int n_tok, int D, cudaStream_t stream
) {
    if (n_tok <= 0 || D <= 0) return;

    // Row-lane grid: enough blocks to cover 56 CUs many times over, then the
    // blockIdx.y loop strides remaining rows.
    const unsigned int yblks = (unsigned int)(n_tok < 8192 ? n_tok : 8192);
    dim3 grid;

    if ((D & 3) == 0) {
        grid.x = (unsigned int)(((D >> 2) + 255) / 256);
        grid.y = yblks;
        silu_mul_vec4_rows<<<grid, 256, 0, stream>>>(gate_up, out, n_tok, D);
    } else {
        grid.x = (unsigned int)((D + 255) / 256);
        grid.y = yblks;
        silu_mul_scalar_rows<<<grid, 256, 0, stream>>>(gate_up, out, n_tok, D);
    }
}
