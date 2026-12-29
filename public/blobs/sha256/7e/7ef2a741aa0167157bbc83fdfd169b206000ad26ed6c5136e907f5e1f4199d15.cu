#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

__global__ void ce_row_max_kernel(const float* logits, float* row_max_out, int B, int V) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)b * V;
    float m = -1e30f;
    for (int j = tid; j < V; j += blockDim.x) m = fmaxf(m, row[j]);
    __shared__ float smem[256];
    smem[tid] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    if (tid == 0) row_max_out[b] = smem[0];
}

__global__ void ce_row_sums_kernel(const float* logits, const float* row_max_in, float* sum_exp_out, float* sum_lin_out, int B, int V) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)b * V;
    float m = row_max_in[b];
    float se = 0.0f, sl = 0.0f;
    for (int j = tid; j < V; j += blockDim.x) {
        float v = row[j];
        se += expf(v - m);
        sl += v;
    }
    __shared__ float s_exp[256], s_lin[256];
    s_exp[tid] = se; s_lin[tid] = sl;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_exp[tid] += s_exp[tid + s];
            s_lin[tid] += s_lin[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        sum_exp_out[b] = s_exp[0];
        sum_lin_out[b] = s_lin[0];
    }
}

__global__ void ce_finalize_kernel(const float* logits, const int* targets, const float* rmax, const float* sexp, const float* slin, float* out_loss, int B, int V, float smoothing) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    float lse = rmax[b] + logf(sexp[b]);
    float mean_l = slin[b] / (float)V;
    float tgt_l = logits[(size_t)b * V + targets[b]];
    out_loss[b] = lse - (1.0f - smoothing) * tgt_l - smoothing * mean_l;
}

void launch_label_smoothing_ce(
    const float* logits, const int* targets, float* workspace, float* out_loss,
    int B, int V, float smoothing, cudaStream_t stream
) {
    float* rmax = workspace;
    float* sexp = workspace + B;
    float* slin = workspace + 2 * B;
    ce_row_max_kernel<<<B, 256, 0, stream>>>(logits, rmax, B, V);
    ce_row_sums_kernel<<<B, 256, 0, stream>>>(logits, rmax, sexp, slin, B, V);
    ce_finalize_kernel<<<(B + 63) / 64, 64, 0, stream>>>(logits, targets, rmax, sexp, slin, out_loss, B, V, smoothing);
}
