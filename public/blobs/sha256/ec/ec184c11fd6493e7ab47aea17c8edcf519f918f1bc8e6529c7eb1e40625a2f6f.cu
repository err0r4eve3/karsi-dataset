#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

__global__ void silu_mul_vec4_kernel(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int n_tok,
    int D
) {
    int D4 = D >> 2;
    int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (d4 >= D4) return;

    for (int t = blockIdx.y; t < n_tok; t += gridDim.y) {
        const float4* base = reinterpret_cast<const float4*>(gate_up + (size_t)t * 2 * (size_t)D);
        float4 g = base[d4];
        float4 u = base[D4 + d4];

        float4 r;
        r.x = (g.x / (1.0f + expf(-g.x))) * u.x;
        r.y = (g.y / (1.0f + expf(-g.y))) * u.y;
        r.z = (g.z / (1.0f + expf(-g.z))) * u.z;
        r.w = (g.w / (1.0f + expf(-g.w))) * u.w;

        reinterpret_cast<float4*>(out + (size_t)t * (size_t)D)[d4] = r;
    }
}

__global__ void silu_mul_scalar_kernel(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int n_tok,
    int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;

    for (int t = blockIdx.y; t < n_tok; t += gridDim.y) {
        float x = gate_up[(size_t)t * 2 * (size_t)D + (size_t)d];
        float u = gate_up[(size_t)t * 2 * (size_t)D + (size_t)D + (size_t)d];
        out[(size_t)t * (size_t)D + (size_t)d] = (x / (1.0f + expf(-x))) * u;
    }
}

void launch_silu_and_mul(
    const float* gate_up, float* workspace, float* out,
    int n_tok, int D, cudaStream_t stream
) {
    (void)workspace;
    if (n_tok <= 0 || D <= 0) return;

    const int block = 256;
    int gy = (n_tok < 65535) ? n_tok : 65535;

    bool aligned =
        ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0);

    if ((D & 3) == 0 && aligned) {
        int D4 = D >> 2;
        int gx = (D4 + block - 1) / block;
        dim3 grid(gx, gy);
        silu_mul_vec4_kernel<<<grid, block, 0, stream>>>(gate_up, out, n_tok, D);
    } else {
        int gx = (D + block - 1) / block;
        dim3 grid(gx, gy);
        silu_mul_scalar_kernel<<<grid, block, 0, stream>>>(gate_up, out, n_tok, D);
    }
}
