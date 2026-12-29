#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define WAVE_MASK 0xffffffffffffffffULL

// Fused residual-add + RMS-norm: one block per token row.
// Phase 1: sum x+residual (float4 when D%4==0), write sum_out, stage row in
//          dynamic shared memory (when it fits) and accumulate local sum of squares.
// Phase 2: wave64 shuffle reduction + cross-wave shared reduction -> inv = rsqrtf(mean+eps).
// Phase 3: apply inv*weight from the staged row (no global re-read) into norm_out.
__global__ void fused_add_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ sum_out,
    float* __restrict__ norm_out,
    int D, float eps)
{
    extern __shared__ float smem[];
    const int tid  = threadIdx.x;
    const int nth  = blockDim.x;
    const int nw   = nth >> 6;      // waves per block (warpSize = 64)
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const size_t base = (size_t)blockIdx.x * (size_t)D;
    const float* __restrict__ xr = x + base;
    const float* __restrict__ rs = residual + base;
    const float* __restrict__ wr = weight;
    float* __restrict__ sor = sum_out + base;
    float* __restrict__ nor = norm_out + base;

    const bool stage = (D <= 16000);          // row fits in 64 KiB smem alongside reduction slots
    float* row_s = smem;                      // staged summed row (only used when stage)
    float* red   = smem + (stage ? D : 0);    // per-wave partial sums (nw entries)

    float sq = 0.0f;

    if ((D & 3) == 0) {
        // Vectorized path: 16B-aligned float4 loads/stores.
        const float4* __restrict__ x4 = (const float4*)xr;
        const float4* __restrict__ r4 = (const float4*)rs;
        float4* __restrict__ s4       = (float4*)sor;
        float4* __restrict__ stg4     = (float4*)row_s;
        const int nv = D >> 2;
        for (int i = tid; i < nv; i += nth) {
            float4 a = x4[i];
            float4 b = r4[i];
            float4 s;
            s.x = a.x + b.x;
            s.y = a.y + b.y;
            s.z = a.z + b.z;
            s.w = a.w + b.w;
            s4[i] = s;                 // sum_out (required output)
            if (stage) stg4[i] = s;    // keep row on-chip for phase 3
            sq += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
        }
    } else {
        // Scalar fallback (exact IEEE adds, same formula as baseline).
        for (int d = tid; d < D; d += nth) {
            float s = xr[d] + rs[d];
            sor[d] = s;
            if (stage) row_s[d] = s;
            sq += s * s;
        }
    }

    // Wave64 butterfly reduction: offsets 32,16,8,4,2,1 with 64-bit active mask.
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        sq += __shfl_xor_sync(WAVE_MASK, sq, off);

    if (lane == 0) red[wave] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = red[0];
        for (int i = 1; i < nw; ++i) tot += red[i];
        red[0] = tot;
    }
    __syncthreads();

    const float inv = rsqrtf(red[0] / (float)D + eps);

    if ((D & 3) == 0) {
        const float4* __restrict__ w4  = (const float4*)wr;
        float4* __restrict__ n4        = (float4*)nor;
        const float4* __restrict__ stg = (const float4*)row_s;
        const int nv = D >> 2;
        for (int i = tid; i < nv; i += nth) {
            float4 s;
            if (stage) {
                s = stg[i];            // on-chip reuse: no global re-read of sum
            } else {
                float4 a = ((const float4*)xr)[i];
                float4 b = ((const float4*)rs)[i];
                s.x = a.x + b.x; s.y = a.y + b.y;
                s.z = a.z + b.z; s.w = a.w + b.w;
            }
            float4 w = w4[i];
            float4 o;
            o.x = s.x * inv * w.x;
            o.y = s.y * inv * w.y;
            o.z = s.z * inv * w.z;
            o.w = s.w * inv * w.w;
            n4[i] = o;
        }
    } else {
        for (int d = tid; d < D; d += nth) {
            float s = stage ? row_s[d] : (xr[d] + rs[d]);
            nor[d] = s * inv * wr[d];
        }
    }
}

void launch_fused_add_rms_norm(
    const float* x, const float* residual, const float* weight,
    float* sum_out, float* norm_out,
    int n_tok, int D, float eps, cudaStream_t stream
) {
    if (n_tok <= 0 || D <= 0) return;

    // Occupancy-friendly block size (multiple of the 64-lane wavefront).
    int nth = 256;
    if (D < 1024) nth = 64;
    else if (D < 2048) nth = 128;

    const int nw = nth >> 6;
    const bool stage = (D <= 16000);
    const size_t smem_bytes = (size_t)((stage ? D : 0) + nw) * sizeof(float);

    fused_add_rmsnorm_kernel<<<n_tok, nth, smem_bytes, stream>>>(
        x, residual, weight, sum_out, norm_out, D, eps);
}
