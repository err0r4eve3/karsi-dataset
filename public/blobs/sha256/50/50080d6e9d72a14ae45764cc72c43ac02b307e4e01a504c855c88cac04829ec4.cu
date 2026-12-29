#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

// xcore1020: warpSize == 64. Full-wave masks and offsets 32,16,8,4,2,1.
#define WAVE_MASK 0xffffffffffffffffULL

__device__ __forceinline__ void wave_combine_online(float& m, float& se) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        float om  = __shfl_xor_sync(WAVE_MASK, m, off);
        float ose = __shfl_xor_sync(WAVE_MASK, se, off);
        float M = fmaxf(m, om);
        se = se * expf(m - M) + ose * expf(om - M);
        m = M;
    }
}

__device__ __forceinline__ float wave_reduce_sum(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        v += __shfl_xor_sync(WAVE_MASK, v, off);
    return v;
}

// One block per row, SINGLE pass over the logits:
// streaming online softmax (running max + rescaled sum-exp) plus linear sum,
// then in-kernel finalize. Each logit is read from global memory exactly once.
__global__ void ce_online_kernel(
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

    float m = -1e30f, se = 0.0f, sl = 0.0f;

    if ((V & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int V4 = V >> 2;
        // Unrolled x2: two float4 loads in flight per iteration.
        int j = tid;
        for (; j + nthreads < V4; j += 2 * nthreads) {
            float4 a = row4[j];
            float4 c = row4[j + nthreads];
            float mx = fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w));
            if (mx > m) { se *= expf(m - mx); m = mx; }
            se += (expf(a.x - m) + expf(a.y - m)) + (expf(a.z - m) + expf(a.w - m));
            sl += (a.x + a.y) + (a.z + a.w);
            mx = fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w));
            if (mx > m) { se *= expf(m - mx); m = mx; }
            se += (expf(c.x - m) + expf(c.y - m)) + (expf(c.z - m) + expf(c.w - m));
            sl += (c.x + c.y) + (c.z + c.w);
        }
        if (j < V4) {
            float4 a = row4[j];
            float mx = fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w));
            if (mx > m) { se *= expf(m - mx); m = mx; }
            se += (expf(a.x - m) + expf(a.y - m)) + (expf(a.z - m) + expf(a.w - m));
            sl += (a.x + a.y) + (a.z + a.w);
        }
    } else {
        for (int j = tid; j < V; j += nthreads) {
            float v = row[j];
            if (v > m) { se *= expf(m - v); m = v; }
            se += expf(v - m);
            sl += v;
        }
    }

    // Wave64 online-softmax reduction of (m, se); plain sum reduction of sl.
    wave_combine_online(m, se);
    sl = wave_reduce_sum(sl);

    int lane = tid & 63;
    int warp = tid >> 6;
    int nwarps = nthreads >> 6;
    __shared__ float sm[16], sse[16], ssl[16];
    if (lane == 0) { sm[warp] = m; sse[warp] = se; ssl[warp] = sl; }
    __syncthreads();
    if (warp == 0) {
        m  = (lane < nwarps) ? sm[lane]  : -1e30f;
        se = (lane < nwarps) ? sse[lane] : 0.0f;
        sl = (lane < nwarps) ? ssl[lane] : 0.0f;
        wave_combine_online(m, se);
        sl = wave_reduce_sum(sl);
        if (lane == 0) {
            float lse = m + logf(se);
            float mean_l = sl / (float)V;
            float tgt_l = row[targets[b]];
            out_loss[b] = lse - (1.0f - smoothing) * tgt_l - smoothing * mean_l;
        }
    }
}

void launch_label_smoothing_ce(
    const float* logits, const int* targets, float* workspace, float* out_loss,
    int B, int V, float smoothing, cudaStream_t stream
) {
    (void)workspace; // all intermediates live in registers/shared memory
    ce_online_kernel<<<B, 256, 0, stream>>>(logits, targets, out_loss, B, V, smoothing);
}
