#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

// Fused SiLU-and-mul: each thread handles 4 consecutive hidden elements via
// float4 vectorized loads/stores. Assumes D % 4 == 0 (checked on host), which
// also guarantees 16B alignment of every row (row stride 2*D floats).
__global__ void silu_mul_fused_vec4(const float* __restrict__ gate_up,
                                    float* __restrict__ out,
                                    int n_tok, int D) {
    const int Dv = D >> 2;                 // vec4 chunks per row
    const size_t total = (size_t)n_tok * (size_t)Dv;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int t = (int)(idx / (size_t)Dv);
    const int v = (int)(idx - (size_t)t * (size_t)Dv);

    const size_t src = (size_t)t * (size_t)(2 * D) + (size_t)(v << 2);
    const float4 g = *reinterpret_cast<const float4*>(gate_up + src);
    const float4 u = *reinterpret_cast<const float4*>(gate_up + src + (size_t)D);

    // Identical arithmetic expression to baseline (IEEE expf, FP32 div) so the
    // signed ULP bias is unchanged; only the memory schedule is different.
    float4 o;
    o.x = g.x / (1.0f + expf(-g.x)) * u.x;
    o.y = g.y / (1.0f + expf(-g.y)) * u.y;
    o.z = g.z / (1.0f + expf(-g.z)) * u.z;
    o.w = g.w / (1.0f + expf(-g.w)) * u.w;

    *reinterpret_cast<float4*>(out + (size_t)t * (size_t)D + (size_t)(v << 2)) = o;
}

// Scalar fallback (D % 4 != 0 or tiny D): still fused (single pass), so DRAM
// traffic drops from 20B/elem to 12B/elem regardless of alignment.
__global__ void silu_mul_fused_scalar(const float* __restrict__ gate_up,
                                      float* __restrict__ out,
                                      int n_tok, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_tok * (size_t)D;
    if (idx >= total) return;
    const int t = (int)(idx / (size_t)D);
    const int d = (int)(idx - (size_t)t * (size_t)D);
    const size_t src = (size_t)t * (size_t)(2 * D) + (size_t)d;
    const float g = gate_up[src];
    out[idx] = g / (1.0f + expf(-g)) * gate_up[src + (size_t)D];
}

void launch_silu_and_mul(
    const float* gate_up, float* workspace, float* out,
    int n_tok, int D, cudaStream_t stream
) {
    if (D > 0 && (D & 3) == 0) {
        const size_t total = (size_t)n_tok * (size_t)(D >> 2);
        const int blocks = (int)((total + 255) / 256);
        silu_mul_fused_vec4<<<blocks, 256, 0, stream>>>(gate_up, out, n_tok, D);
    } else {
        const size_t total = (size_t)n_tok * (size_t)D;
        const int blocks = (int)((total + 255) / 256);
        silu_mul_fused_scalar<<<blocks, 256, 0, stream>>>(gate_up, out, n_tok, D);
    }
}
