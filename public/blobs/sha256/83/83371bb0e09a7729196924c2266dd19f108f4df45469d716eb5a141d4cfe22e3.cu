#include <cuda_runtime.h>
#include <stddef.h>

template <int D>
__global__ void __launch_bounds__(D) fused_delta_rule_v2_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    float* __restrict__ state_ws,
    float* __restrict__ out,
    int BH,
    int T,
    float scale
) {
    const int bh = blockIdx.x;
    if (bh >= BH) return;

    const int dv = threadIdx.x;

    float S[D];
    #pragma unroll
    for (int i = 0; i < D; ++i) S[i] = 0.0f;

    __shared__ __align__(16) float sk[2][D];
    __shared__ __align__(16) float sq[2][D];

    size_t seq_base = (size_t)bh * (size_t)T * (size_t)D;
    const float* kt = k + seq_base;
    const float* qt = q + seq_base;
    const float* vt_ptr = v + seq_base;
    const float* bt_ptr = beta + (size_t)bh * (size_t)T;
    float* ot = out + seq_base;

    constexpr int N4 = D / 4;

    for (int t = 0; t < T; ++t) {
        const int buf = t & 1;

        float kv = kt[dv];
        float qv = qt[dv];
        float vv = vt_ptr[dv];
        float bt = *bt_ptr;

        sk[buf][dv] = kv;
        sq[buf][dv] = qv * scale;
        __syncthreads();

        const float4* sk4 = reinterpret_cast<const float4*>(&sk[buf][0]);
        const float4* sq4 = reinterpret_cast<const float4*>(&sq[buf][0]);

        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < N4; ++i) {
            float4 kk = sk4[i];
            p0 = fmaf(S[4 * i + 0], kk.x, p0);
            p1 = fmaf(S[4 * i + 1], kk.y, p1);
            p2 = fmaf(S[4 * i + 2], kk.z, p2);
            p3 = fmaf(S[4 * i + 3], kk.w, p3);
        }
        float pred = (p0 + p1) + (p2 + p3);
        float delta = bt * (vv - pred);

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < N4; ++i) {
            float4 kk = sk4[i];
            float4 qq = sq4[i];
            S[4 * i + 0] = fmaf(kk.x, delta, S[4 * i + 0]);
            S[4 * i + 1] = fmaf(kk.y, delta, S[4 * i + 1]);
            S[4 * i + 2] = fmaf(kk.z, delta, S[4 * i + 2]);
            S[4 * i + 3] = fmaf(kk.w, delta, S[4 * i + 3]);
            o0 = fmaf(S[4 * i + 0], qq.x, o0);
            o1 = fmaf(S[4 * i + 1], qq.y, o1);
            o2 = fmaf(S[4 * i + 2], qq.z, o2);
            o3 = fmaf(S[4 * i + 3], qq.w, o3);
        }
        float oacc = (o0 + o1) + (o2 + o3);
        ot[dv] = oacc;

        kt += D;
        qt += D;
        vt_ptr += D;
        ot += D;
        bt_ptr += 1;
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
        fused_delta_rule_v2_kernel<64><<<BH, 64, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else if (D == 48) {
        fused_delta_rule_v2_kernel<48><<<BH, 48, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else if (D == 32) {
        fused_delta_rule_v2_kernel<32><<<BH, 32, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else if (D == 24) {
        fused_delta_rule_v2_kernel<24><<<BH, 24, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else if (D == 16) {
        fused_delta_rule_v2_kernel<16><<<BH, 16, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else if (D == 8) {
        fused_delta_rule_v2_kernel<8><<<BH, 8, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else if (D == 4) {
        fused_delta_rule_v2_kernel<4><<<BH, 4, 0, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, scale);
    } else {
        size_t smem = (size_t)D * (size_t)D * sizeof(float);
        fused_delta_rule_shared_kernel<<<BH, D, smem, stream>>>(
            q, k, v, beta, state_ws, out, BH, T, D, scale);
    }
}
