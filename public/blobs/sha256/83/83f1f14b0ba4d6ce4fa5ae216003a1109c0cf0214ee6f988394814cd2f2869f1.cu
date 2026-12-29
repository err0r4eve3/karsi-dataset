#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

#define FULL_MASK 0xffffffffffffffffULL
#define MAX_TOP_K 16
#define WARPS_PER_BLOCK 4

__device__ __forceinline__ float warp64_max_value(float v) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(FULL_MASK, v, off));
    }
    return __shfl_sync(FULL_MASK, v, 0);
}

__device__ __forceinline__ float warp64_sum_value(float v) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        v += __shfl_down_sync(FULL_MASK, v, off);
    }
    return __shfl_sync(FULL_MASK, v, 0);
}

__device__ __forceinline__ void warp64_max_value_index(float &v, int &idx) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(FULL_MASK, v, off);
        int oi = __shfl_down_sync(FULL_MASK, idx, off);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
    v = __shfl_sync(FULL_MASK, v, 0);
    idx = __shfl_sync(FULL_MASK, idx, 0);
}

template <int NVALS>
__global__ void moe_topk_gating_fused_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_dense,
    int n_tok, int E, int top_k
) {
    const int lane = threadIdx.x & 63;
    const int wid = threadIdx.x >> 6;
    const int warps_per_block = blockDim.x >> 6;
    const int t = blockIdx.x * warps_per_block + wid;
    if (t >= n_tok) return;

    __shared__ int s_idx[WARPS_PER_BLOCK][MAX_TOP_K];
    __shared__ float s_val[WARPS_PER_BLOCK][MAX_TOP_K];

    const float* row = logits + (size_t)t * E;
    float vals[NVALS];

    float m = -1e30f;
#pragma unroll
    for (int j = 0; j < NVALS; ++j) {
        int e = lane + (j << 6);
        if (e < E) {
            float x = row[e];
            vals[j] = x;
            m = fmaxf(m, x);
        } else {
            vals[j] = 0.0f;
        }
    }
    float row_max = warp64_max_value(m);

    // Group by (j & 3) to reproduce baseline's smem tree pairing
    // (tid, tid+128), (tid, tid+64) ordering exactly.
    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < NVALS; ++j) {
        int e = lane + (j << 6);
        float ev = 0.0f;
        if (e < E) {
            ev = expf(vals[j] - row_max);
        }
        vals[j] = ev;
        part[j & 3] += ev;
    }
    float q = (part[0] + part[2]) + (part[1] + part[3]);
    float sum_e = warp64_sum_value(q);
    float inv_sum = 1.0f / sum_e;

#pragma unroll
    for (int j = 0; j < NVALS; ++j) {
        int e = lane + (j << 6);
        if (e < E) {
            vals[j] *= inv_sum;
        }
    }

    float sum_k = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best = -1.0f;
        int best_i = 0;
#pragma unroll
        for (int j = 0; j < NVALS; ++j) {
            int e = lane + (j << 6);
            if (e < E) {
                float v = vals[j];
                if (v > best) {
                    best = v;
                    best_i = e;
                }
            }
        }
        warp64_max_value_index(best, best_i);

        if (lane == 0) {
            s_idx[wid][k] = best_i;
            s_val[wid][k] = best;
        }
        if (lane == (best_i & 63)) {
            int j = best_i >> 6;
            if (j < NVALS) vals[j] = -2.0f;
        }
        sum_k += best;
    }

    float inv_k = 1.0f / sum_k;
    float* o_row = out_dense + (size_t)t * E;

#pragma unroll
    for (int j = 0; j < NVALS; ++j) {
        int e = lane + (j << 6);
        if (e < E) {
            o_row[e] = 0.0f;
        }
    }

    __syncwarp(FULL_MASK);

    if (lane < top_k) {
        int idx = s_idx[wid][lane];
        o_row[idx] = s_val[wid][lane] * inv_k;
    }
}

__global__ void row_softmax_full_kernel_fallback(
    const float* logits, float* probs, float* out_dense, int n_tok, int E
) {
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

__global__ void topk_select_renorm_kernel_fallback(
    float* probs, float* out_dense, int n_tok, int E, int top_k
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok) return;
    float* p_row = probs + (size_t)t * E;
    float* o_row = out_dense + (size_t)t * E;
    int idx[16];
    float val[16];
    float sum_k = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int bi = 0;
        float bv = -1.0f;
        for (int e = 0; e < E; ++e) {
            if (p_row[e] > bv) {
                bv = p_row[e];
                bi = e;
            }
        }
        idx[k] = bi;
        val[k] = bv;
        p_row[bi] = -2.0f;
        sum_k += bv;
    }
    float inv = 1.0f / sum_k;
    for (int k = 0; k < top_k; ++k) o_row[idx[k]] = val[k] * inv;
}

void launch_moe_topk_gating_softmax(
    const float* logits, float* workspace, float* out_dense,
    int n_tok, int E, int top_k, cudaStream_t stream
) {
    bool can_fuse = (top_k >= 1 && top_k <= MAX_TOP_K && E > 0 && E <= 512);
    if (can_fuse) {
        int threads = WARPS_PER_BLOCK * 64;
        int blocks = (n_tok + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        if (E <= 64) {
            moe_topk_gating_fused_kernel<1><<<blocks, threads, 0, stream>>>(
                logits, out_dense, n_tok, E, top_k);
        } else if (E <= 128) {
            moe_topk_gating_fused_kernel<2><<<blocks, threads, 0, stream>>>(
                logits, out_dense, n_tok, E, top_k);
        } else if (E <= 256) {
            moe_topk_gating_fused_kernel<4><<<blocks, threads, 0, stream>>>(
                logits, out_dense, n_tok, E, top_k);
        } else if (E <= 512) {
            moe_topk_gating_fused_kernel<8><<<blocks, threads, 0, stream>>>(
                logits, out_dense, n_tok, E, top_k);
        }
        return;
    }
    row_softmax_full_kernel_fallback<<<n_tok, 256, 0, stream>>>(
        logits, workspace, out_dense, n_tok, E);
    topk_select_renorm_kernel_fallback<<<(n_tok + 63) / 64, 64, 0, stream>>>(
        workspace, out_dense, n_tok, E, top_k);
}
