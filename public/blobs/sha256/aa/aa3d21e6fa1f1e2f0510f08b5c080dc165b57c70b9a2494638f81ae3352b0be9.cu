#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

__global__ void silu_stage_kernel(const float* gate_up, float* ws, int n_tok, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_tok * D;
    if (idx >= total) return;
    int t = (int)(idx / (size_t)D);
    int d = (int)(idx % (size_t)D);
    float x = gate_up[(size_t)t * 2 * D + d];
    ws[idx] = x / (1.0f + expf(-x));
}

__global__ void mul_stage_kernel(const float* ws, const float* gate_up, float* out, int n_tok, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_tok * D;
    if (idx >= total) return;
    int t = (int)(idx / (size_t)D);
    int d = (int)(idx % (size_t)D);
    out[idx] = ws[idx] * gate_up[(size_t)t * 2 * D + D + d];
}

void launch_silu_and_mul(
    const float* gate_up, float* workspace, float* out,
    int n_tok, int D, cudaStream_t stream
) {
    size_t total = (size_t)n_tok * D;
    int blocks = (int)((total + 255) / 256);
    silu_stage_kernel<<<blocks, 256, 0, stream>>>(gate_up, workspace, n_tok, D);
    mul_stage_kernel<<<blocks, 256, 0, stream>>>(workspace, gate_up, out, n_tok, D);
}
