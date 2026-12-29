// Step 6: Chunk-batched (CHUNK_T=16) float4 prefetch of (q, k, v, beta) into WSM + float4 stores of out
// Keeps s_col[64] in registers and wave64 __shfl_sync(0xffffffffffffffffULL) inner loop!
#include <cuda_runtime.h>
#include <stddef.h>

constexpr int CHUNK_T = 16;

__global__ void __launch_bounds__(64) delta_rule_wave64_chunk_prefetch_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int BH, int T, int D, float scale
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;
    int dv = threadIdx.x;
    if (dv >= 64) return;

    __shared__ float sk[CHUNK_T][65];
    __shared__ float sq[CHUNK_T][65];
    __shared__ float sv[CHUNK_T][65];
    __shared__ float sbeta[CHUNK_T];

    float s_col[64];
    #pragma unroll
    for (int dk = 0; dk < 64; ++dk) {
        s_col[dk] = 0.0f;
    }

    // 64 lanes load CHUNK_T * 64 = 1024 floats = 256 float4s -> 4 float4s per lane
    const int lt = dv >> 4;         // 0..3
    const int lc = (dv & 15) * 4;   // 0, 4, ..., 60

    for (int t0 = 0; t0 < T; t0 += CHUNK_T) {
        const size_t chunk_base = ((size_t)bh * T + t0) * 64;

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = lt + u * 4;
            size_t off = chunk_base + (size_t)r * 64 + lc;
            float4 kf = *reinterpret_cast<const float4*>(k + off);
            float4 qf = *reinterpret_cast<const float4*>(q + off);
            float4 vf = *reinterpret_cast<const float4*>(v + off);
            sk[r][lc + 0] = kf.x; sk[r][lc + 1] = kf.y; sk[r][lc + 2] = kf.z; sk[r][lc + 3] = kf.w;
            sq[r][lc + 0] = qf.x; sq[r][lc + 1] = qf.y; sq[r][lc + 2] = qf.z; sq[r][lc + 3] = qf.w;
            sv[r][lc + 0] = vf.x; sv[r][lc + 1] = vf.y; sv[r][lc + 2] = vf.z; sv[r][lc + 3] = vf.w;
        }
        if (dv < 4) {
            float4 bf = *reinterpret_cast<const float4*>(beta + (size_t)bh * T + t0 + dv * 4);
            sbeta[dv * 4 + 0] = bf.x;
            sbeta[dv * 4 + 1] = bf.y;
            sbeta[dv * 4 + 2] = bf.z;
            sbeta[dv * 4 + 3] = bf.w;
        }
        __syncthreads();

        for (int tt = 0; tt < CHUNK_T; ++tt) {
            float k_lane = sk[tt][dv];
            float q_lane = sq[tt][dv] * scale;
            float v_lane = sv[tt][dv];
            float bt = sbeta[tt];

            float pred = 0.0f;
            #pragma unroll
            for (int dk = 0; dk < 64; ++dk) {
                float kk = __shfl_sync(0xffffffffffffffffULL, k_lane, dk, 64);
                pred += s_col[dk] * kk;
            }

            float delta = bt * (v_lane - pred);
            float oacc = 0.0f;
            #pragma unroll
            for (int dk = 0; dk < 64; ++dk) {
                float kk = __shfl_sync(0xffffffffffffffffULL, k_lane, dk, 64);
                float qq = __shfl_sync(0xffffffffffffffffULL, q_lane, dk, 64);
                float s_new = s_col[dk] + kk * delta;
                s_col[dk] = s_new;
                oacc += s_new * qq;
            }
            sv[tt][dv] = oacc;
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = lt + u * 4;
            size_t off = chunk_base + (size_t)r * 64 + lc;
            float4 ov = make_float4(sv[r][lc + 0], sv[r][lc + 1], sv[r][lc + 2], sv[r][lc + 3]);
            *reinterpret_cast<float4*>(out + off) = ov;
        }
        __syncthreads();
    }
}

void launch_chunk_delta_rule_output(
    const float* q, const float* k, const float* v, const float* beta,
    float* state_ws, float* out,
    int B, int H, int n_chunks, int chunk_size, int D, float scale, cudaStream_t stream
) {
    (void)state_ws;
    (void)D;
    int BH = B * H;
    int T = n_chunks * chunk_size;
    delta_rule_wave64_chunk_prefetch_kernel<<<BH, 64, 0, stream>>>(q, k, v, beta, out, BH, T, D, scale);
}
