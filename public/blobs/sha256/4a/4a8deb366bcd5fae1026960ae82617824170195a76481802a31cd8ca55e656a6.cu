#include <cuda_runtime.h>
#include <stddef.h>

__global__ void zero_state_kernel(float* state_ws, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) state_ws[i] = 0.0f;
}

__global__ void delta_rule_global_state_kernel(
    const float* q, const float* k, const float* v, const float* beta,
    float* state_ws, float* out, int BH, int T, int D, float scale
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;
    int dv = threadIdx.x;
    if (dv >= D) return;
    float* S = state_ws + (size_t)bh * D * D;
    for (int t = 0; t < T; ++t) {
        size_t base = ((size_t)bh * T + t) * D;
        const float* qt = q + base;
        const float* kt = k + base;
        const float* vt = v + base;
        float bt = beta[(size_t)bh * T + t];
        float pred = 0.0f;
        for (int dk = 0; dk < D; ++dk) {
            pred += S[dk * D + dv] * kt[dk];
        }
        float delta = bt * (vt[dv] - pred);
        for (int dk = 0; dk < D; ++dk) {
            S[dk * D + dv] += kt[dk] * delta;
        }
        __syncthreads();
        float oacc = 0.0f;
        for (int dk = 0; dk < D; ++dk) {
            oacc += S[dk * D + dv] * (qt[dk] * scale);
        }
        out[base + dv] = oacc;
        __syncthreads();
    }
}

void launch_chunk_delta_rule_output(
    const float* q, const float* k, const float* v, const float* beta,
    float* state_ws, float* out,
    int B, int H, int n_chunks, int chunk_size, int D, float scale, cudaStream_t stream
) {
    int BH = B * H;
    int T = n_chunks * chunk_size;
    size_t sn = (size_t)BH * D * D;
    zero_state_kernel<<<(int)((sn + 255) / 256), 256, 0, stream>>>(state_ws, sn);
    delta_rule_global_state_kernel<<<BH, 64, 0, stream>>>(q, k, v, beta, state_ws, out, BH, T, D, scale);
}
