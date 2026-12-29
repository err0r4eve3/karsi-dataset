#include <cuda_runtime.h>
#include <stddef.h>

template <int D>
__global__ void fused_delta_rule_reg_kernel(
    const float* q,
    const float* k,
    const float* v,
    const float* beta,
    float* state_ws,
    float* out,
    int BH,
    int T,
    float scale
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;

    int dv = threadIdx.x; // blockDim.x == D

    float S[D];
    #pragma unroll
    for (int i = 0; i < D; ++i) S[i] = 0.0f;

    __shared__ float sk[D];
    __shared__ float sq[D];

    size_t bhT = (size_t)bh * (size_t)T;
    size_t seq_base = (size_t)bh * (size_t)T * (size_t)D;
    const float* betab = beta + bhT;

    for (int t = 0; t < T; ++t) {
        size_t base = seq_base + (size_t)t * (size_t)D;

        sk[dv] = k[base + (size_t)dv];
        sq[dv] = q[base + (size_t)dv];
        float vt = v[base + (size_t)dv];
        float bt = betab[t];

        __syncthreads();

        float pred = 0.0f;
        #pragma unroll
        for (int dk = 0; dk < D; ++dk) {
            pred += S[dk] * sk[dk];
        }

        float delta = bt * (vt - pred);

        #pragma unroll
        for (int dk = 0; dk < D; ++dk) {
            S[dk] += sk[dk] * delta;
        }

        float oacc = 0.0f;
        #pragma unroll
        for (int dk = 0; dk < D; ++dk) {
            oacc += S[dk] * (sq[dk] * scale);
        }

        out[base + (size_t)dv] = oacc;

        __syncthreads();
    }

    float* Sg = state_ws + (size_t)bh * (size_t)D * (size_t)D;
    #pragma unroll
    for (int dk = 0; dk < D; ++dk) {
        Sg[(size_t)dk * (size_t)D + (size_t)dv] = S[dk];
    }
}

__global__ void fused_delta_rule_shared_kernel(
    const float* q,
    const float* k,
    const float* v,
    const float* beta,
    float* state_ws,
    float* out,
    int BH,
    int T,
    int D,
    float scale
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;

    int dv = threadIdx.x; // blockDim.x == D
    extern __shared__ float Scol[];

    for (int dk = 0; dk < D; ++dk) {
        Scol[(size_t)dk * (size_t)D + (size_t)dv] = 0.0f;
    }

    size_t bhT = (size_t)bh * (size_t)T;
    size_t seq_base = (size_t)bh * (size_t)T * (size_t)D;

    for (int t = 0; t < T; ++t) {
        size_t base = seq_base + (size_t)t * (size_t)D;
        const float* qt = q + base;
        const float* kt = k + base;
        const float* vt = v + base;
        float bt = beta[bhT + (size_t)t];

        float pred = 0.0f;
        for (int dk = 0; dk < D; ++dk) {
            pred += Scol[(size_t)dk * (size_t)D + (size_t)dv] * kt[dk];
        }

        float delta = bt * (vt[dv] - pred);

        for (int dk = 0; dk < D; ++dk) {
            Scol[(size_t)dk * (size_t)D + (size_t)dv] += kt[dk] * delta;
        }

        float oacc = 0.0f;
        for (int dk = 0; dk < D; ++dk) {
            oacc += Scol[(size_t)dk * (size_t)D + (size_t)dv] * (qt[dk] * scale);
        }

        out[base + (size_t)dv] = oacc;
    }

    float* Sg = state_ws + (size_t)bh * (size_t)D * (size_t)D;
    for (int dk = 0; dk < D; ++dk) {
        Sg[(size_t)dk * (size_t)D + (size_t)dv] =
            Scol[(size_t)dk * (size_t)D + (size_t)dv];
    }
}

void launch_chunk_delta_rule_output(
    const float* q, const float* k, const float* v, const float* beta,
    float* state_ws, float* out,
    int B, int H, int n_chunks, int chunk_size, int D, float scale, cudaStream_t stream
) {
    int BH = B * H;
    int T = n_chunks * chunk_size;
    if (BH <= 0 || D <= 0) return;

    if (D == 64) {
        fused_delta_rule_reg_kernel<64><<<BH, 64, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else if (D == 48) {
        fused_delta_rule_reg_kernel<48><<<BH, 48, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else if (D == 32) {
        fused_delta_rule_reg_kernel<32><<<BH, 32, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else if (D == 24) {
        fused_delta_rule_reg_kernel<24><<<BH, 24, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else if (D == 16) {
        fused_delta_rule_reg_kernel<16><<<BH, 16, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else if (D == 8) {
        fused_delta_rule_reg_kernel<8><<<BH, 8, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else if (D == 4) {
        fused_delta_rule_reg_kernel<4><<<BH, 4, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else {
        size_t smem = (size_t)D * (size_t)D * sizeof(float);
        fused_delta_rule_shared_kernel<<<BH, D, smem, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, D, scale);
    }
}
