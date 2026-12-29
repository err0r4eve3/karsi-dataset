// Step 2: Stage qt[64] and kt[64] into WSM once per timestep via coalesced 64-lane load
#include <cuda_runtime.h>
#include <stddef.h>

__global__ void __launch_bounds__(64) delta_rule_wsm_qk_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int BH, int T, int D, float scale
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;
    int dv = threadIdx.x;
    if (dv >= 64) return;

    __shared__ float S[64][65];
    __shared__ float sk[64];
    __shared__ float sq[64];

    for (int dk = 0; dk < 64; ++dk) {
        S[dk][dv] = 0.0f;
    }
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        size_t base = ((size_t)bh * T + t) * 64;
        sk[dv] = k[base + dv];
        sq[dv] = q[base + dv] * scale;
        float vt_dv = v[base + dv];
        float bt = beta[(size_t)bh * T + t];
        __syncthreads();

        float pred = 0.0f;
        #pragma unroll 8
        for (int dk = 0; dk < 64; ++dk) {
            pred += S[dk][dv] * sk[dk];
        }
        float delta = bt * (vt_dv - pred);
        float oacc = 0.0f;
        #pragma unroll 8
        for (int dk = 0; dk < 64; ++dk) {
            float s_new = S[dk][dv] + sk[dk] * delta;
            S[dk][dv] = s_new;
            oacc += s_new * sq[dk];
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
    (void)state_ws;
    (void)D;
    int BH = B * H;
    int T = n_chunks * chunk_size;
    delta_rule_wsm_qk_kernel<<<BH, 64, 0, stream>>>(q, k, v, beta, out, BH, T, D, scale);
}
