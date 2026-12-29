#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

__device__ __forceinline__ double shfl_xor_f64(double val, int offset) {
    int lo = __double2loint(val);
    int hi = __double2hiint(val);
    lo = __shfl_xor_sync(0xffffffffffffffffULL, lo, offset);
    hi = __shfl_xor_sync(0xffffffffffffffffULL, hi, offset);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ void wave64_online_reduce(float& m, double& se, double& sl) {
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffffffffffffULL, m, off);
        double ose = shfl_xor_f64(se, off);
        double osl = shfl_xor_f64(sl, off);
        float nm = fmaxf(m, om);
        se = se * (double)expf(m - nm) + ose * (double)expf(om - nm);
        m = nm;
        sl += osl;
    }
}

// Split-V partial pass for small B (workspace holds up to 16 * B floats -> SPLITS=4 uses 12*B floats)
__global__ void __launch_bounds__(256) ce_splitv_part_kernel(
    const float* __restrict__ logits,
    float* __restrict__ ws_m,
    float* __restrict__ ws_se,
    float* __restrict__ ws_sl,
    int B, int V, int splits
) {
    const int b = blockIdx.y;
    const int sp = blockIdx.x;
    if (b >= B || sp >= splits) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6; // 0..3
    const int lane = tid & 63;

    const int V4 = V >> 2;
    const int chunk4 = (V4 + splits - 1) / splits;
    const int beg4 = sp * chunk4;
    int end4 = beg4 + chunk4;
    if (end4 > V4) end4 = V4;

    const float* row = logits + (size_t)b * V;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    float m = -1e30f;
    float se = 0.0f;
    float sl = 0.0f;

    int j = beg4 + tid;
    for (; j + 256 < end4; j += 512) {
        float4 v0 = row4[j];
        float4 v1 = row4[j + 256];
        sl += ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
        float m0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
        float m1 = fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w));
        float m8 = fmaxf(m0, m1);
        if (m8 > m) {
            se *= expf(m - m8);
            m = m8;
        }
        se += ((expf(v0.x - m) + expf(v0.y - m)) + (expf(v0.z - m) + expf(v0.w - m)))
            + ((expf(v1.x - m) + expf(v1.y - m)) + (expf(v1.z - m) + expf(v1.w - m)));
    }
    if (j < end4) {
        float4 v0 = row4[j];
        sl += (v0.x + v0.y) + (v0.z + v0.w);
        float m4 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
        if (m4 > m) {
            se *= expf(m - m4);
            m = m4;
        }
        se += (expf(v0.x - m) + expf(v0.y - m)) + (expf(v0.z - m) + expf(v0.w - m));
    }
    if (sp == splits - 1) {
        for (int jt = (V4 << 2) + tid; jt < V; jt += 256) {
            float v = row[jt];
            sl += v;
            if (v > m) {
                se *= expf(m - v);
                m = v;
            }
            se += expf(v - m);
        }
    }

    double d_se = (double)se;
    double d_sl = (double)sl;
    wave64_online_reduce(m, d_se, d_sl);

    __shared__ float s_m[4];
    __shared__ double s_se[4];
    __shared__ double s_sl[4];
    if (lane == 0) {
        s_m[warp_id] = m;
        s_se[warp_id] = d_se;
        s_sl[warp_id] = d_sl;
    }
    __syncthreads();

    if (warp_id == 0 && lane < 4) {
        float wm = s_m[lane];
        double wse = s_se[lane];
        double wsl = s_sl[lane];
        #pragma unroll
        for (int off = 2; off >= 1; off >>= 1) {
            float om = __shfl_xor_sync(0xffffffffffffffffULL, wm, off);
            double ose = shfl_xor_f64(wse, off);
            double osl = shfl_xor_f64(wsl, off);
            float nm = fmaxf(wm, om);
            wse = wse * (double)expf(wm - nm) + ose * (double)expf(om - nm);
            wm = nm;
            wsl += osl;
        }
        if (lane == 0) {
            int idx = b * splits + sp;
            ws_m[idx] = wm;
            ws_se[idx] = (float)wse;
            ws_sl[idx] = (float)wsl;
        }
    }
}

__global__ void __launch_bounds__(64) ce_splitv_merge_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    const float* __restrict__ ws_m,
    const float* __restrict__ ws_se,
    const float* __restrict__ ws_sl,
    float* __restrict__ out_loss,
    int B, int V, int splits, float smoothing
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int base = b * splits;
    float m = ws_m[base];
    for (int s = 1; s < splits; ++s) m = fmaxf(m, ws_m[base + s]);
    double se = 0.0;
    double sl = 0.0;
    for (int s = 0; s < splits; ++s) {
        se += (double)ws_se[base + s] * (double)expf(ws_m[base + s] - m);
        sl += (double)ws_sl[base + s];
    }
    double lse = (double)m + log(se);
    double mean_l = sl / (double)V;
    double tgt_l = (double)logits[(size_t)b * V + targets[b]];
    out_loss[b] = (float)(lse - (1.0 - (double)smoothing) * tgt_l - (double)smoothing * mean_l);
}

// 4-warp (256-thread) fused wave64 kernel with 2x float4 ILP for B > 32
__global__ void __launch_bounds__(256) ce_fused_wave64_256_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ out_loss,
    int B, int V, float smoothing
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6; // 0..3
    const int lane = tid & 63;

    const float* row = logits + (size_t)b * V;
    const int V4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    float m = -1e30f;
    float se = 0.0f;
    float sl = 0.0f;

    int j = tid;
    for (; j + 256 < V4; j += 512) {
        float4 v0 = row4[j];
        float4 v1 = row4[j + 256];
        sl += ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
        float m0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
        float m1 = fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w));
        float m8 = fmaxf(m0, m1);
        if (m8 > m) {
            se *= expf(m - m8);
            m = m8;
        }
        se += ((expf(v0.x - m) + expf(v0.y - m)) + (expf(v0.z - m) + expf(v0.w - m)))
            + ((expf(v1.x - m) + expf(v1.y - m)) + (expf(v1.z - m) + expf(v1.w - m)));
    }
    if (j < V4) {
        float4 v0 = row4[j];
        sl += (v0.x + v0.y) + (v0.z + v0.w);
        float m4 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
        if (m4 > m) {
            se *= expf(m - m4);
            m = m4;
        }
        se += (expf(v0.x - m) + expf(v0.y - m)) + (expf(v0.z - m) + expf(v0.w - m));
    }
    for (int jt = (V4 << 2) + tid; jt < V; jt += 256) {
        float v = row[jt];
        sl += v;
        if (v > m) {
            se *= expf(m - v);
            m = v;
        }
        se += expf(v - m);
    }

    double d_se = (double)se;
    double d_sl = (double)sl;
    wave64_online_reduce(m, d_se, d_sl);

    __shared__ float s_m[4];
    __shared__ double s_se[4];
    __shared__ double s_sl[4];
    if (lane == 0) {
        s_m[warp_id] = m;
        s_se[warp_id] = d_se;
        s_sl[warp_id] = d_sl;
    }
    __syncthreads();

    if (warp_id == 0) {
        float wm = (lane < 4) ? s_m[lane] : -1e30f;
        double wse = (lane < 4) ? s_se[lane] : 0.0;
        double wsl = (lane < 4) ? s_sl[lane] : 0.0;

        #pragma unroll
        for (int off = 2; off >= 1; off >>= 1) {
            float om = __shfl_xor_sync(0xffffffffffffffffULL, wm, off);
            double ose = shfl_xor_f64(wse, off);
            double osl = shfl_xor_f64(wsl, off);
            float nm = fmaxf(wm, om);
            wse = wse * (double)expf(wm - nm) + ose * (double)expf(om - nm);
            wm = nm;
            wsl += osl;
        }

        if (lane == 0) {
            double lse = (double)wm + log(wse);
            double mean_l = wsl / (double)V;
            double tgt_l = (double)row[targets[b]];
            out_loss[b] = (float)(lse - (1.0 - (double)smoothing) * tgt_l - (double)smoothing * mean_l);
        }
    }
}

void launch_label_smoothing_ce(
    const float* logits, const int* targets, float* workspace, float* out_loss,
    int B, int V, float smoothing, cudaStream_t stream
) {
    if (B <= 32) {
        int splits = (B <= 16) ? 4 : 2;
        float* ws_m = workspace;
        float* ws_se = workspace + B * splits;
        float* ws_sl = workspace + 2 * B * splits;
        dim3 grid(splits, B);
        ce_splitv_part_kernel<<<grid, 256, 0, stream>>>(logits, ws_m, ws_se, ws_sl, B, V, splits);
        ce_splitv_merge_kernel<<<(B + 63) / 64, 64, 0, stream>>>(
            logits, targets, ws_m, ws_se, ws_sl, out_loss, B, V, splits, smoothing);
        return;
    }
    ce_fused_wave64_256_kernel<<<B, 256, 0, stream>>>(logits, targets, out_loss, B, V, smoothing);
}
