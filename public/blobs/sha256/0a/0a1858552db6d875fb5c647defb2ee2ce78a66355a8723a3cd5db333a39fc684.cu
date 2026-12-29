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

__global__ void __launch_bounds__(512) ce_fused_wave64_step4_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ out_loss,
    int B, int V, float smoothing
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6; // 0..7
    const int lane = tid & 63;    // 0..63

    const float* row = logits + (size_t)b * V;
    const int V4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    float m = -1e30f;
    float se = 0.0f;
    float sl = 0.0f;

    // 2x float4 per iteration for HBM latency hiding & 8-element batched online max rescale
    int j = tid;
    for (; j + 512 < V4; j += 1024) {
        float4 v0 = row4[j];
        float4 v1 = row4[j + 512];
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
    for (int jt = (V4 << 2) + tid; jt < V; jt += 512) {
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

    // 1. Wave64 intra-warp online reduction (0 WSM, 0 barriers)
    wave64_online_reduce(m, d_se, d_sl);

    // 2. Compact 8-warp WSM merge (1 barrier)
    __shared__ float s_m[8];
    __shared__ double s_se[8];
    __shared__ double s_sl[8];

    if (lane == 0) {
        s_m[warp_id] = m;
        s_se[warp_id] = d_se;
        s_sl[warp_id] = d_sl;
    }
    __syncthreads();

    if (warp_id == 0) {
        float wm = (lane < 8) ? s_m[lane] : -1e30f;
        double wse = (lane < 8) ? s_se[lane] : 0.0;
        double wsl = (lane < 8) ? s_sl[lane] : 0.0;

        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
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
    (void)workspace;
    ce_fused_wave64_step4_kernel<<<B, 512, 0, stream>>>(logits, targets, out_loss, B, V, smoothing);
}
