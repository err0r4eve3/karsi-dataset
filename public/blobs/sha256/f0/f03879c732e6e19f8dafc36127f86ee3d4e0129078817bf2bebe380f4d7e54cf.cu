#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

__global__ void ce_fused_online_step1_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ out_loss,
    int B, int V, float smoothing
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)b * V;

    float m = -INFINITY;
    double se = 0.0;
    double sl = 0.0;

    for (int j = tid; j < V; j += blockDim.x) {
        float v = row[j];
        sl += (double)v;
        if (v > m) {
            if (m > -INFINITY) {
                se = se * (double)expf(m - v) + 1.0;
            } else {
                se = 1.0;
            }
            m = v;
        } else {
            se += (double)expf(v - m);
        }
    }

    __shared__ float s_m[256];
    __shared__ double s_se[256];
    __shared__ double s_sl[256];

    s_m[tid] = m;
    s_se[tid] = se;
    s_sl[tid] = sl;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float m0 = s_m[tid];
            float m1 = s_m[tid + s];
            float nm = fmaxf(m0, m1);
            double nse = 0.0;
            if (m0 > -INFINITY) nse += s_se[tid] * (double)expf(m0 - nm);
            if (m1 > -INFINITY) nse += s_se[tid + s] * (double)expf(m1 - nm);
            s_m[tid] = nm;
            s_se[tid] = nse;
            s_sl[tid] += s_sl[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float lse = s_m[0] + logf((float)s_se[0]);
        float mean_l = (float)(s_sl[0] / (double)V);
        float tgt_l = row[targets[b]];
        out_loss[b] = lse - (1.0f - smoothing) * tgt_l - smoothing * mean_l;
    }
}

void launch_label_smoothing_ce(
    const float* logits, const int* targets, float* workspace, float* out_loss,
    int B, int V, float smoothing, cudaStream_t stream
) {
    (void)workspace;
    ce_fused_online_step1_kernel<<<B, 256, 0, stream>>>(logits, targets, out_loss, B, V, smoothing);
}
