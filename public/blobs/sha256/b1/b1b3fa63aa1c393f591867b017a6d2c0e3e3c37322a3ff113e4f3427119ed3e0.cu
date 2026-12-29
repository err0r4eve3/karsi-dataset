// Step 4: Exploit D=64 == warpSize(64) on xcore1020!
// 1 wave64 warp per (b,h) head; lane dv=0..63 holds entire s_col[64] in registers.
// Broadcast kt[dk] and qt[dk] via __shfl_sync(0xffffffffffffffffULL, ..., dk, 64) after 1 coalesced load/step.
// Zero shared memory traffic and zero __syncthreads() per step!
#include <cuda_runtime.h>
#include <stddef.h>

__global__ void __launch_bounds__(64) delta_rule_wave64_reg_kernel(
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

    float s_col[64];
    #pragma unroll
    for (int dk = 0; dk < 64; ++dk) {
        s_col[dk] = 0.0f;
    }

    for (int t = 0; t < T; ++t) {
        size_t base = ((size_t)bh * T + t) * 64;
        float k_lane = k[base + dv];
        float q_lane = q[base + dv] * scale;
        float v_lane = v[base + dv];
        float bt = beta[(size_t)bh * T + t];

        float pred = 0.0f;
        #pragma unroll
        for (int dk = 0; dk < 64; ++dk) {
            float kk = __shfl_sync(0xffffffffffffffffULL, k_lane, dk, 64);
            pred += s_col[dk] * kk;
        }

        float delta = bt * (v_lane - pred);
        float oacc = 0.0f;
        #pragma unroll
        for (int dk = 0; dk < 64; ++dk) {
            float kk = __shfl_sync(0xffffffffffffffffULL, k_lane, dk, 64);
            float qq = __shfl_sync(0xffffffffffffffffULL, q_lane, dk, 64);
            float s_new = s_col[dk] + kk * delta;
            s_col[dk] = s_new;
            oacc += s_new * qq;
        }
        out[base + dv] = oacc;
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
    delta_rule_wave64_reg_kernel<<<BH, 64, 0, stream>>>(q, k, v, beta, out, BH, T, D, scale);
}
