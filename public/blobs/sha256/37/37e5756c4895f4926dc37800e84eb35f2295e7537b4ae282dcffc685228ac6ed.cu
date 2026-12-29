#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

__global__ void __launch_bounds__(256) ce_fused_vec4_step2_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ out_loss,
    int B, int V, float smoothing
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)b * V;
    const int V4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    float m = -1e30f;
    float se = 0.0f;
    float sl = 0.0f;

    for (int j = tid; j < V4; j += blockDim.x) {
        float4 v = row4[j];
        sl += (v.x + v.y) + (v.z + v.w);
        float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        if (m4 > m) {
            se *= expf(m - m4);
            m = m4;
        }
        se += (expf(v.x - m) + expf(v.y - m)) + (expf(v.z - m) + expf(v.w - m));
    }

    for (int j = (V4 << 2) + tid; j < V; j += blockDim.x) {
        float v = row[j];
        sl += v;
        if (v > m) {
            se *= expf(m - v);
            m = v;
        }
        se += expf(v - m);
    }

    __shared__ float s_m[256];
    __shared__ double s_se[256];
    __shared__ double s_sl[256];

    s_m[tid] = m;
    s_se[tid] = (double)se;
    s_sl[tid] = (double)sl;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float m0 = s_m[tid];
            float m1 = s_m[tid + s];
            float nm = fmaxf(m0, m1);
            s_se[tid] = s_se[tid] * (double)expf(m0 - nm) + s_se[tid + s] * (double)expf(m1 - nm);
            s_m[tid] = nm;
            s_sl[tid] += s_sl[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        double lse = (double)s_m[0] + log(s_se[0]);
        double mean_l = s_sl[0] / (double)V;
        double tgt_l = (double)row[targets[b]];
        out_loss[b] = (float)(lse - (1.0 - (double)smoothing) * tgt_l - (double)smoothing * mean_l);
    }
}

void launch_label_smoothing_ce(
    const float* logits, const int* targets, float* workspace, float* out_loss,
    int B, int V, float smoothing, cudaStream_t stream
) {
    (void)workspace;
    ce_fused_vec4_step2_kernel<<<B, 256, 0, stream>>>(logits, targets, out_loss, B, V, smoothing);
}
