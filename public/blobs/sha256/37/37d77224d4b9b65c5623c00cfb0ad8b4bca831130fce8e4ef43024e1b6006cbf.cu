// Step 2: Algebraic pre-exp Top-K (exp is strictly monotonic, and softmax_E renormalized
// over top_k equals softmax directly over the top_k raw logits).
// Selects top_k raw logits via parallel block argmax, calling exp() only top_k times per row.
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

__global__ void moe_topk_preexp_smem_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_dense,
    int n_tok, int E, int top_k
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)t * E;
    float* o_row = out_dense + (size_t)t * E;

    extern __shared__ float smem_dyn[];
    float* s_logits = smem_dyn; // E floats

    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    __shared__ float s_top_val[32];
    __shared__ int s_top_idx[32];

    for (int e = tid; e < E; e += blockDim.x) {
        o_row[e] = 0.0f;
        s_logits[e] = row[e];
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float bv = -INFINITY;
        int bi = E;
        for (int e = tid; e < E; e += blockDim.x) {
            float v = s_logits[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
        s_val[tid] = bv;
        s_idx[tid] = bi;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                float ov = s_val[tid + s];
                int oi = s_idx[tid + s];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int win_idx = s_idx[0];
            s_top_val[k] = s_val[0];
            s_top_idx[k] = win_idx;
            s_logits[win_idx] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0) {
        double m = (double)s_top_val[0];
        double ev[32];
        double sum_k = 0.0;
        for (int k = 0; k < top_k; ++k) {
            double e = exp((double)s_top_val[k] - m);
            ev[k] = e;
            sum_k += e;
        }
        double inv_k = 1.0 / sum_k;
        for (int k = 0; k < top_k; ++k) {
            o_row[s_top_idx[k]] = (float)(ev[k] * inv_k);
        }
    }
}

__global__ void row_softmax_fallback_kernel(const float* logits, float* probs, float* out_dense, int n_tok, int E) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)t * E;
    float* p_row = probs + (size_t)t * E;
    float* o_row = out_dense + (size_t)t * E;
    for (int e = tid; e < E; e += blockDim.x) o_row[e] = 0.0f;
    __shared__ float smem[256];
    float m = -1e30f;
    for (int e = tid; e < E; e += blockDim.x) m = fmaxf(m, row[e]);
    smem[tid] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    float row_max = smem[0];
    float sum_e = 0.0f;
    for (int e = tid; e < E; e += blockDim.x) {
        float ev = expf(row[e] - row_max);
        p_row[e] = ev;
        sum_e += ev;
    }
    smem[tid] = sum_e;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = 1.0f / smem[0];
    for (int e = tid; e < E; e += blockDim.x) p_row[e] *= inv;
}

__global__ void topk_select_fallback_kernel(float* probs, float* out_dense, int n_tok, int E, int top_k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok) return;
    float* p_row = probs + (size_t)t * E;
    float* o_row = out_dense + (size_t)t * E;
    int idx[32];
    float val[32];
    double sum_k = 0.0;
    for (int k = 0; k < top_k; ++k) {
        int bi = 0;
        float bv = -1.0f;
        for (int e = 0; e < E; ++e) {
            if (p_row[e] > bv) { bv = p_row[e]; bi = e; }
        }
        idx[k] = bi;
        val[k] = bv;
        p_row[bi] = -2.0f;
        sum_k += (double)bv;
    }
    double inv = 1.0 / sum_k;
    for (int k = 0; k < top_k; ++k) o_row[idx[k]] = (float)((double)val[k] * inv);
}

void launch_moe_topk_gating_softmax(
    const float* logits, float* workspace, float* out_dense,
    int n_tok, int E, int top_k, cudaStream_t stream
) {
    if (n_tok <= 0 || E <= 0) return;
    if (E <= 2048 && top_k <= 32) {
        size_t smem_bytes = (size_t)E * sizeof(float);
        moe_topk_preexp_smem_kernel<<<n_tok, 256, smem_bytes, stream>>>(
            logits, out_dense, n_tok, E, top_k
        );
    } else {
        row_softmax_fallback_kernel<<<n_tok, 256, 0, stream>>>(logits, workspace, out_dense, n_tok, E);
        topk_select_fallback_kernel<<<(n_tok + 63) / 64, 64, 0, stream>>>(workspace, out_dense, n_tok, E, top_k);
    }
}
