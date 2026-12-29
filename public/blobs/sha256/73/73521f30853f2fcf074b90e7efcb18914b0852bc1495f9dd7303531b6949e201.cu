#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define WAVE_MASK 0xffffffffffffffffULL

// ---------------- baseline kernels (kept as fallback path) ----------------
__global__ void row_softmax_full_kernel(const float* logits, float* probs, float* out_dense, int n_tok, int E) {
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

__global__ void topk_select_renorm_kernel(float* probs, float* out_dense, int n_tok, int E, int top_k) {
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
            if (p_row[e] > bv) { bv = p_row[e]; bi = e; }
        }
        idx[k] = bi;
        val[k] = bv;
        p_row[bi] = -2.0f;
        sum_k += bv;
    }
    float inv = 1.0f / sum_k;
    for (int k = 0; k < top_k; ++k) o_row[idx[k]] = val[k] * inv;
}

// ---------------- wave64 reduction helpers ----------------
__device__ __forceinline__ void wave64_max(float& v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(WAVE_MASK, v, off);
        v = fmaxf(v, ov);
    }
}

__device__ __forceinline__ void wave64_sum(float& v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        v += __shfl_xor_sync(WAVE_MASK, v, off);
    }
}

// Argmax over a 64-lane wave. Ties break toward the LOWEST index, matching
// the baseline's ascending scan with strict '>'.
__device__ __forceinline__ void wave64_argmax(float& v, int& i) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(WAVE_MASK, v, off);
        int   oi = __shfl_xor_sync(WAVE_MASK, i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
}

// ---------------- fused kernel: one 64-thread block per token ----------------
// Row cached in dynamic shared memory (E floats). All reductions via wave64
// shuffles (blockDim == warpSize == 64, single wave => no smem reduction tree).
// Top-k selection operates on the unnormalized exp values; the row softmax
// normalization cancels exactly in the final renorm, so we skip it entirely.
__global__ void moe_topk_fused_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_dense,
    int n_tok, int E, int top_k, int vec_ok)
{
    extern __shared__ float smem[];   // E floats: row cache (exp values)

    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;            // blockDim.x == 64
    const float* row = logits + (size_t)t * E;
    float* o_row = out_dense + (size_t)t * E;

    // 1) Load row into shared memory; zero out_dense in the same pass.
    //    float4 path when E%4==0 and both pointers are 16B aligned.
    if (vec_ok) {
        const float4* r4 = reinterpret_cast<const float4*>(row);
        float4* o4 = reinterpret_cast<float4*>(o_row);
        int n4 = E >> 2;
        for (int j = tid; j < n4; j += 64) {
            float4 v = r4[j];
            smem[(j << 2)]     = v.x;
            smem[(j << 2) + 1] = v.y;
            smem[(j << 2) + 2] = v.z;
            smem[(j << 2) + 3] = v.w;
            o4[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        for (int e = tid; e < E; e += 64) {
            smem[e] = row[e];
            o_row[e] = 0.0f;
        }
    }
    __syncthreads();

    // 2) Row max via wave64 shuffle reduction.
    float m = -1e30f;
    for (int e = tid; e < E; e += 64) m = fmaxf(m, smem[e]);
    wave64_max(m);   // result valid in all 64 lanes

    // 3) exp (IEEE expf) + sum via wave64 shuffle reduction.
    //    Normalization by the full-row sum is skipped: it cancels in the
    //    final top-k renorm (order of exp values == order of probs).
    float s = 0.0f;
    for (int e = tid; e < E; e += 64) {
        float ev = expf(smem[e] - m);
        smem[e] = ev;
        s += ev;
    }
    wave64_sum(s);

    // 4) Iterative top-k argmax over the cached row.
    //    Element e is owned by lane (e & 63). Butterfly argmax leaves the
    //    winning (value, index) in every lane; the owner masks it out.
    int   sel_idx[16];
    float sel_val[16];
    float sum_k = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < top_k; ++k) {
        float bv = -2.0f;
        int   bi = 0x7fffffff;
        for (int e = tid; e < E; e += 64) {
            float v = smem[e];
            if (v > bv) { bv = v; bi = e; }   // strict '>' keeps lowest e per lane
        }
        wave64_argmax(bv, bi);
        sel_idx[k] = bi;
        sel_val[k] = bv;
        sum_k += bv;
        if (bi != 0x7fffffff && tid == (bi & 63)) smem[bi] = -1.0f;
        __syncthreads();
    }

    // 5) Renormalize the selected entries into out_dense.
    if (tid == 0) {
        float inv = 1.0f / sum_k;
        for (int k = 0; k < top_k; ++k) {
            if (sel_idx[k] != 0x7fffffff) o_row[sel_idx[k]] = sel_val[k] * inv;
        }
    }
}

void launch_moe_topk_gating_softmax(
    const float* logits, float* workspace, float* out_dense,
    int n_tok, int E, int top_k, cudaStream_t stream
) {
    if (n_tok <= 0) return;

    size_t smem_bytes = (size_t)E * sizeof(float);
    bool aligned = ((((uintptr_t)logits) | ((uintptr_t)out_dense)) & 15) == 0;
    bool vec_ok = aligned && ((E & 3) == 0);

    // Fused single-pass path: row fits in shared memory, top_k fits registers.
    if (smem_bytes <= 48 * 1024 && top_k <= 16) {
        moe_topk_fused_kernel<<<n_tok, 64, (int)smem_bytes, stream>>>(
            logits, out_dense, n_tok, E, top_k, vec_ok ? 1 : 0);
        return;
    }

    // Fallback: baseline two-kernel path (very large E or degenerate top_k).
    row_softmax_full_kernel<<<n_tok, 256, 0, stream>>>(logits, workspace, out_dense, n_tok, E);
    topk_select_renorm_kernel<<<(n_tok + 63) / 64, 64, 0, stream>>>(workspace, out_dense, n_tok, E, top_k);
}
