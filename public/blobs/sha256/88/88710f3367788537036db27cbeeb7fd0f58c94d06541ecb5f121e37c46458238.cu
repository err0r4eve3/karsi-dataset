#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define WAVE_MASK 0xffffffffffffffffULL
#define MAX_ITEMS 8

// Fused residual-add + RMS-norm: one block per token row.
//
// Register-state path (D%4==0 and D/4 <= blockDim.x*8):
//   Each thread holds up to MAX_ITEMS float4 sums AND the matching weight
//   float4s in registers. Weight loads are issued in phase 1 so their
//   latency hides under the wave64 shuffle reduction (load/compute overlap).
//   No dynamic shared memory, no staging barriers; single-wave blocks need
//   no __syncthreads at all. Accumulation order over strided elements is
//   identical to the smem path.
//
// Shared-memory staging path (larger D): stage the summed row in dynamic
//   shared memory to avoid the global re-read; cross-wave partials live just
//   past the staged row.
__global__ void __launch_bounds__(256)
fused_add_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ sum_out,
    float* __restrict__ norm_out,
    int D, float eps)
{
    const int tid  = threadIdx.x;
    const int nth  = blockDim.x;
    const int nw   = nth >> 6;          // waves per block (warpSize = 64)
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const size_t base = (size_t)blockIdx.x * (size_t)D;
    const float* __restrict__ xr = x + base;
    const float* __restrict__ rs = residual + base;
    float* __restrict__ sor = sum_out + base;
    float* __restrict__ nor = norm_out + base;

    __shared__ float reds[8];           // cross-wave partials (register path)
    extern __shared__ float smem[];     // dynamic staging (smem path only)

    const bool div4 = ((D & 3) == 0);
    const int  nv   = div4 ? (D >> 2) : 0;
    const bool use_reg = div4 && (nv <= nth * MAX_ITEMS);

    float sq = 0.0f;

    if (use_reg) {
        const int items = (nv + nth - 1) / nth;
        const float4* __restrict__ x4 = (const float4*)xr;
        const float4* __restrict__ r4 = (const float4*)rs;
        const float4* __restrict__ w4 = (const float4*)weight;
        float4* __restrict__ s4       = (float4*)sor;
        float4* __restrict__ n4       = (float4*)nor;

        float4 sv[MAX_ITEMS];
        float4 wv[MAX_ITEMS];

        // Phase 1: load x/residual, add, store sum_out, keep sums in
        // registers; ALSO prefetch the matching weight float4s now so their
        // load latency overlaps the reduction below instead of stalling
        // phase 3.
        #pragma unroll
        for (int k = 0; k < MAX_ITEMS; ++k) {
            if (k < items) {
                const int i = tid + k * nth;
                if (i < nv) {
                    float4 a = x4[i];
                    float4 b = r4[i];
                    float4 s;
                    s.x = a.x + b.x;
                    s.y = a.y + b.y;
                    s.z = a.z + b.z;
                    s.w = a.w + b.w;
                    s4[i] = s;
                    sv[k] = s;
                    wv[k] = w4[i];
                    sq += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
                }
            }
        }

        // Phase 2: wave64 butterfly reduction (offsets 32..1, 64-bit mask).
        // Weight loads issued above are still in flight and land while the
        // shuffles execute (load/compute overlap).
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1)
            sq += __shfl_xor_sync(WAVE_MASK, sq, off);

        float tot;
        if (nw == 1) {
            tot = sq;                    // single wave: no smem, no barrier
        } else {
            if (lane == 0) reds[wave] = sq;
            __syncthreads();
            if (tid == 0) {
                float t = reds[0];
                for (int i = 1; i < nw; ++i) t += reds[i];
                reds[0] = t;
            }
            __syncthreads();
            tot = reds[0];
        }

        const float inv = rsqrtf(tot / (float)D + eps);

        // Phase 3: apply inv*weight from register state (no re-read of any
        // row data; weight already resident in registers).
        #pragma unroll
        for (int k = 0; k < MAX_ITEMS; ++k) {
            if (k < items) {
                const int i = tid + k * nth;
                if (i < nv) {
                    const float4 s = sv[k];
                    const float4 w = wv[k];
                    float4 o;
                    o.x = s.x * inv * w.x;
                    o.y = s.y * inv * w.y;
                    o.z = s.z * inv * w.z;
                    o.w = s.w * inv * w.w;
                    n4[i] = o;
                }
            }
        }
        return;
    }

    // ---- Shared-memory staging / recompute path (large or non-div4 D) ----
    const float* __restrict__ wr = weight;
    const bool stage = (D <= 16000);
    float* row_s = smem;
    float* red   = smem + (stage ? D : 0);

    if (div4) {
        const float4* __restrict__ x4 = (const float4*)xr;
        const float4* __restrict__ r4 = (const float4*)rs;
        float4* __restrict__ s4       = (float4*)sor;
        float4* __restrict__ stg4     = (float4*)row_s;
        const int nvl = D >> 2;
        #pragma unroll 4
        for (int i = tid; i < nvl; i += nth) {
            float4 a = x4[i];
            float4 b = r4[i];
            float4 s;
            s.x = a.x + b.x;
            s.y = a.y + b.y;
            s.z = a.z + b.z;
            s.w = a.w + b.w;
            s4[i] = s;
            if (stage) stg4[i] = s;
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

    if (div4) {
        const float4* __restrict__ w4  = (const float4*)wr;
        float4* __restrict__ n4        = (float4*)nor;
        const float4* __restrict__ stg = (const float4*)row_s;
        const float4* __restrict__ x4  = (const float4*)xr;
        const float4* __restrict__ r4  = (const float4*)rs;
        const int nvl = D >> 2;
        #pragma unroll 4
        for (int i = tid; i < nvl; i += nth) {
            float4 s;
            if (stage) {
                s = stg[i];
            } else {
                float4 a = x4[i];
                float4 b = r4[i];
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
    const bool div4 = ((D & 3) == 0);
    const int  nv   = div4 ? (D >> 2) : 0;
    const bool use_reg = div4 && (nv <= nth * MAX_ITEMS);
    const bool stage = (D <= 16000);

    const size_t smem_bytes = use_reg ? 0
                                  : (size_t)((stage ? D : 0) + nw) * sizeof(float);

    fused_add_rmsnorm_kernel<<<n_tok, nth, smem_bytes, stream>>>(
        x, residual, weight, sum_out, norm_out, D, eps);
}
