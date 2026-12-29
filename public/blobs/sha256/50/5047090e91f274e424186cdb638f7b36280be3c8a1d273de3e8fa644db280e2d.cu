#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

// xcore1020: warpSize == 64. Full-wave masks and offsets 32,16,8,4,2,1.
#define WAVE_MASK 0xffffffffffffffffULL

__device__ __forceinline__ float wave_reduce_max(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(WAVE_MASK, v, off));
    return v;
}

__device__ __forceinline__ float wave_reduce_sum(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        v += __shfl_xor_sync(WAVE_MASK, v, off);
    return v;
}

// One block per row: fused row-max -> sum(exp) / sum(lin) -> final loss.
// Reads the row twice (max sweep, then exp sweep); the second sweep is
// expected to be served by L2. All intermediates stay in registers/shared.
__global__ void ce_fused_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ out_loss,
    int B, int V, float smoothing)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    const float* row = logits + (size_t)b * V;
    int lane = tid & 63;
    int warp = tid >> 6;
    int nwarps = nthreads >> 6;

    // ---- Phase 1: row max (float4 when V % 4 == 0, rows stay 16B aligned) ----
    float m = -1e30f;
    if ((V & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int V4 = V >> 2;
        for (int j = tid; j < V4; j += nthreads) {
            float4 v = row4[j];
            m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int j = tid; j < V; j += nthreads)
            m = fmaxf(m, row[j]);
    }

    m = wave_reduce_max(m);
    __shared__ float smax[16];
    __shared__ float sred[2][16];
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float mv = (lane < nwarps) ? smax[lane] : -1e30f;
        mv = wave_reduce_max(mv);
        if (lane == 0) smax[0] = mv;
    }
    __syncthreads();
    m = smax[0];

    // ---- Phase 2: sum exp(v - m) and sum v (IEEE expf, FP32 accumulation) ----
    float se = 0.0f, sl = 0.0f;
    if ((V & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int V4 = V >> 2;
        for (int j = tid; j < V4; j += nthreads) {
            float4 v = row4[j];
            se += expf(v.x - m) + expf(v.y - m);
            se += expf(v.z - m) + expf(v.w - m);
            sl += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (int j = tid; j < V; j += nthreads) {
            float v = row[j];
            se += expf(v - m);
            sl += v;
        }
    }

    se = wave_reduce_sum(se);
    sl = wave_reduce_sum(sl);
    if (lane == 0) { sred[0][warp] = se; sred[1][warp] = sl; }
    __syncthreads();
    if (warp == 0) {
        float e = (lane < nwarps) ? sred[0][lane] : 0.0f;
        float l = (lane < nwarps) ? sred[1][lane] : 0.0f;
        e = wave_reduce_sum(e);
        l = wave_reduce_sum(l);
        if (lane == 0) {
            // ---- Finalize in-kernel: no workspace roundtrip ----
            float lse = m + logf(e);
            float mean_l = l / (float)V;
            float tgt_l = row[targets[b]];
            out_loss[b] = lse - (1.0f - smoothing) * tgt_l - smoothing * mean_l;
        }
    }
}

void launch_label_smoothing_ce(
    const float* logits, const int* targets, float* workspace, float* out_loss,
    int B, int V, float smoothing, cudaStream_t stream
) {
    (void)workspace; // all intermediates now live in registers/shared memory
    ce_fused_kernel<<<B, 256, 0, stream>>>(logits, targets, out_loss, B, V, smoothing);
}
