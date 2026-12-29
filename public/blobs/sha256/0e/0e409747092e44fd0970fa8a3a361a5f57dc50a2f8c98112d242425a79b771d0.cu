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

// ---------------- wave64 helpers ----------------
__device__ __forceinline__ void wave64_max(float& v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(WAVE_MASK, v, off);
        v = fmaxf(v, ov);
    }
}

// Argmax butterfly; ties break toward the LOWEST index (matches baseline's
// ascending scan with strict '>').
__device__ __forceinline__ void wave64_argmax(float& v, int& i) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(WAVE_MASK, v, off);
        int   oi = __shfl_xor_sync(WAVE_MASK, i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
}

// ---------------- fused kernel: one 256-thread block per token ----------------
// NUMERICS: replicates the baseline arithmetic BIT-EXACTLY.
//   - same 256-thread strided accumulation order for sum_e,
//   - same shared-memory tree reduction for sum_e,
//   - same expf(row[e] - row_max), same inv_full, same probs *= inv_full,
//   - top-k selection over the identical normalized probs with lowest-index
//     tie-break, sum_k accumulated serially in k order, output val*inv.
// SPEED: single kernel (no global workspace roundtrip), row cached in shared
// memory, parallel top-k argmax (wave64 butterfly + 4-wave combine) instead
// of the baseline's serial one-thread O(top_k*E) scan.
__global__ void moe_topk_fused_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_dense,
    int n_tok, int E, int top_k, int vec_ok)
{
    extern __shared__ float probs[];   // E floats: row cache / normalized probs
    __shared__ float red[256];        // sum_e tree (exact baseline order)
    __shared__ float wv[4];            // per-wave max/argmax staging
    __shared__ int   wi[4];

    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;             // blockDim.x == 256 (4 waves of 64)
    const float* row = logits + (size_t)t * E;
    float* o_row = out_dense + (size_t)t * E;

    // 1) Cache row into shared memory; zero out_dense in the same pass.
    //    Pure copy / zeroing: exact regardless of load width.
    if (vec_ok) {
        const float4* r4 = reinterpret_cast<const float4*>(row);
        float4* o4 = reinterpret_cast<float4*>(o_row);
        int n4 = E >> 2;
        for (int j = tid; j < n4; j += 256) {
            float4 v = r4[j];
            probs[(j << 2)]     = v.x;
            probs[(j << 2) + 1] = v.y;
            probs[(j << 2) + 2] = v.z;
            probs[(j << 2) + 3] = v.w;
            o4[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        for (int e = tid; e < E; e += 256) {
            probs[e] = row[e];
            o_row[e] = 0.0f;
        }
    }
    __syncthreads();

    // 2) Row max: fmaxf is exact (order-independent), so use wave64 butterfly
    //    + 4-wave combine instead of the slower smem tree.
    float m = -1e30f;
    for (int e = tid; e < E; e += 256) m = fmaxf(m, probs[e]);
    wave64_max(m);
    if ((tid & 63) == 0) wv[tid >> 6] = m;
    __syncthreads();
    float row_max = wv[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) row_max = fmaxf(row_max, wv[w]);
    __syncthreads();

    // 3) exp + sum_e: EXACT baseline order (256-thread strided serial sums,
    //    then the same smem tree). Only the store target differs: shared
    //    memory instead of the global workspace (same rounded values).
    float s = 0.0f;
    for (int e = tid; e < E; e += 256) {
        float ev = expf(probs[e] - row_max);
        probs[e] = ev;
        s += ev;
    }
    red[tid] = s;
    __syncthreads();
    for (int hs = 128; hs > 0; hs >>= 1) {
        if (tid < hs) red[tid] += red[tid + hs];
        __syncthreads();
    }
    float inv_full = 1.0f / red[0];

    // 4) Normalize: identical to baseline's p_row[e] *= inv pass.
    for (int e = tid; e < E; e += 256) probs[e] *= inv_full;
    __syncthreads();

    // 5) Iterative top-k argmax over the cached normalized probs.
    //    Element e lives at thread (e % 256). Baseline semantics: ascending
    //    scan with strict '>' => first (lowest-index) maximum wins.
    int   sel_idx[16];
    float sel_val[16];
    float sum_k = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;   // baseline sentinel init
        int   bi = 0;
        for (int e = tid; e < E; e += 256) {
            float v = probs[e];
            if (v > bv) { bv = v; bi = e; }   // ascending: lowest e kept per thread
        }
        wave64_argmax(bv, bi);
        if ((tid & 63) == 0) { wv[tid >> 6] = bv; wi[tid >> 6] = bi; }
        __syncthreads();
        float cbv = wv[0];
        int   cbi = wi[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (wv[w] > cbv || (wv[w] == cbv && wi[w] < cbi)) { cbv = wv[w]; cbi = wi[w]; }
        }
        if (tid == 0) { sel_idx[k] = cbi; sel_val[k] = cbv; }
        sum_k += cbv;   // serial k-order accumulation, identical to baseline
        if (tid == (cbi % 256)) probs[cbi] = -2.0f;   // baseline's masking sentinel
        __syncthreads();
    }

    // 6) Renormalize selected entries (identical arithmetic to baseline:
    //    sum_k order, 1.0f/sum_k, val*inv).
    if (tid == 0) {
        float inv = 1.0f / sum_k;
        for (int k = 0; k < top_k; ++k) o_row[sel_idx[k]] = sel_val[k] * inv;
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
        moe_topk_fused_kernel<<<n_tok, 256, (int)smem_bytes, stream>>>(
            logits, out_dense, n_tok, E, top_k, vec_ok ? 1 : 0);
        return;
    }

    // Fallback: baseline two-kernel path (very large E or degenerate top_k).
    row_softmax_full_kernel<<<n_tok, 256, 0, stream>>>(logits, workspace, out_dense, n_tok, E);
    topk_select_renorm_kernel<<<(n_tok + 63) / 64, 64, 0, stream>>>(workspace, out_dense, n_tok, E, top_k);
}
