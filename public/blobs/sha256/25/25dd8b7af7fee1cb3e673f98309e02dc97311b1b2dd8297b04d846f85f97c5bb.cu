// op4_lightning_indexer cand2:
// - 1-lane-per-kv inside Wave64 (ZERO dot-product shuffles)
// - LDS K staging (smem_k[64][65], 16.25 KiB, 0 bank conflicts on uint32 half2 reads)
// - Double-buffered global->register prefetch of next K chunk
// - Wave-uniform float4 Q & w loads (L1/scalar broadcast, low MTreg pressure)
// - Adaptive BM (4/8/16 queries/CTA) and grid fast-axis blockIdx.x = qi_block for L2 K reuse
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float wave64_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, 32, 64));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, 16, 64));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, 8, 64));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, 4, 64));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, 2, 64));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffffffffffULL, x, 1, 64));
    return x;
}

static __device__ __forceinline__ float sub8_sum(float x) {
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 4, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 2, 64);
    x += __shfl_xor_sync(0xffffffffffffffffULL, x, 1, 64);
    return x;
}

// Fallback baseline kernels
__global__ void op4_stage1_fallback_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    int n_q, int N_kv, int H_idx, int D_idx
) {
    int kv = blockIdx.x;
    int qi = blockIdx.y;
    if (kv >= N_kv || qi >= n_q) return;

    int lane = threadIdx.x;
    const half* kr = k_cache + (size_t)kv * D_idx;
    float k0 = (lane < D_idx) ? __half2float(kr[lane]) : 0.0f;
    float k1 = (lane + 64 < D_idx) ? __half2float(kr[lane + 64]) : 0.0f;

    float total = 0.0f;
    for (int h = 0; h < H_idx; ++h) {
        const float* qr = q + ((size_t)qi * H_idx + h) * D_idx;
        float dot = ((lane < D_idx) ? qr[lane] * k0 : 0.0f) +
                    ((lane + 64 < D_idx) ? qr[lane + 64] * k1 : 0.0f);
        for (int offset = 32; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffffffffffffULL, dot, offset, 64);
        }
        if (dot > 0.0f) {
            total += w[(size_t)qi * H_idx + h] * dot;
        }
    }
    if (lane == 0) {
        scores[(size_t)qi * N_kv + kv] = total;
    }
}

__global__ void op4_stage2_fallback_kernel(
    const float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int n_q, int N_kv
) {
    int chunk = blockIdx.x;
    int qi = blockIdx.y;
    int n_chunks = N_kv / 64;
    if (chunk >= n_chunks || qi >= n_q) return;
    int lane = threadIdx.x;
    float v = scores[(size_t)qi * N_kv + chunk * 64 + lane];
    v = wave64_max(v);
    if (lane == 0) {
        chunk_max[(size_t)qi * n_chunks + chunk] = v;
    }
}

// Small n_q with many chunks: 1 wave64/CTA, 0 LDS, 8 threads/kv (1.5 shuffles/kv)
__global__ __launch_bounds__(64) void op4_fused_small_q_8t_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int n_q, int N_kv, int n_chunks, int chunks_per_cta
) {
    int chunk_start = blockIdx.y * chunks_per_cta;
    int qi = blockIdx.x;
    if (qi >= n_q || chunk_start >= n_chunks) return;

    int lane = threadIdx.x; // 0..63
    int lane_in_8 = lane & 7;
    int kv_in_wave = lane >> 3;

    float4 wv = *reinterpret_cast<const float4*>(w + (size_t)qi * 4);

    const float* qbase = q + (size_t)qi * 512 + lane_in_8 * 16;
    float4 qa0 = *reinterpret_cast<const float4*>(qbase + 0);
    float4 qb0 = *reinterpret_cast<const float4*>(qbase + 4);
    float4 qc0 = *reinterpret_cast<const float4*>(qbase + 8);
    float4 qd0 = *reinterpret_cast<const float4*>(qbase + 12);

    float4 qa1 = *reinterpret_cast<const float4*>(qbase + 128);
    float4 qb1 = *reinterpret_cast<const float4*>(qbase + 132);
    float4 qc1 = *reinterpret_cast<const float4*>(qbase + 136);
    float4 qd1 = *reinterpret_cast<const float4*>(qbase + 140);

    float4 qa2 = *reinterpret_cast<const float4*>(qbase + 256);
    float4 qb2 = *reinterpret_cast<const float4*>(qbase + 260);
    float4 qc2 = *reinterpret_cast<const float4*>(qbase + 264);
    float4 qd2 = *reinterpret_cast<const float4*>(qbase + 268);

    float4 qa3 = *reinterpret_cast<const float4*>(qbase + 384);
    float4 qb3 = *reinterpret_cast<const float4*>(qbase + 388);
    float4 qc3 = *reinterpret_cast<const float4*>(qbase + 392);
    float4 qd3 = *reinterpret_cast<const float4*>(qbase + 396);

    float* scores_row = scores + (size_t)qi * N_kv;
    float* cmax_row = chunk_max + (size_t)qi * n_chunks;
    int src_lane = ((lane & 7) << 3) | (lane >> 3);

    for (int c = 0; c < chunks_per_cta; ++c) {
        int chunk = chunk_start + c;
        if (chunk >= n_chunks) break;
        int kv_base = chunk * 64;
        float my_score = 0.0f;

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int kv = kv_base + t * 8 + kv_in_wave;
            const half* kp = k_cache + (size_t)kv * 128 + lane_in_8 * 16;
            uint4 kr0 = *reinterpret_cast<const uint4*>(kp);
            uint4 kr1 = *reinterpret_cast<const uint4*>(kp + 8);
            const half2* h0 = reinterpret_cast<const half2*>(&kr0);
            const half2* h1 = reinterpret_cast<const half2*>(&kr1);

            float2 k0 = __half22float2(h0[0]);
            float2 k1 = __half22float2(h0[1]);
            float2 k2 = __half22float2(h0[2]);
            float2 k3 = __half22float2(h0[3]);
            float2 k4 = __half22float2(h1[0]);
            float2 k5 = __half22float2(h1[1]);
            float2 k6 = __half22float2(h1[2]);
            float2 k7 = __half22float2(h1[3]);

            float d0 = qa0.x*k0.x + qa0.y*k0.y + qa0.z*k1.x + qa0.w*k1.y +
                       qb0.x*k2.x + qb0.y*k2.y + qb0.z*k3.x + qb0.w*k3.y +
                       qc0.x*k4.x + qc0.y*k4.y + qc0.z*k5.x + qc0.w*k5.y +
                       qd0.x*k6.x + qd0.y*k6.y + qd0.z*k7.x + qd0.w*k7.y;
            float d1 = qa1.x*k0.x + qa1.y*k0.y + qa1.z*k1.x + qa1.w*k1.y +
                       qb1.x*k2.x + qb1.y*k2.y + qb1.z*k3.x + qb1.w*k3.y +
                       qc1.x*k4.x + qc1.y*k4.y + qc1.z*k5.x + qc1.w*k5.y +
                       qd1.x*k6.x + qd1.y*k6.y + qd1.z*k7.x + qd1.w*k7.y;
            float d2 = qa2.x*k0.x + qa2.y*k0.y + qa2.z*k1.x + qa2.w*k1.y +
                       qb2.x*k2.x + qb2.y*k2.y + qb2.z*k3.x + qb2.w*k3.y +
                       qc2.x*k4.x + qc2.y*k4.y + qc2.z*k5.x + qc2.w*k5.y +
                       qd2.x*k6.x + qd2.y*k6.y + qd2.z*k7.x + qd2.w*k7.y;
            float d3 = qa3.x*k0.x + qa3.y*k0.y + qa3.z*k1.x + qa3.w*k1.y +
                       qb3.x*k2.x + qb3.y*k2.y + qb3.z*k3.x + qb3.w*k3.y +
                       qc3.x*k4.x + qc3.y*k4.y + qc3.z*k5.x + qc3.w*k5.y +
                       qd3.x*k6.x + qd3.y*k6.y + qd3.z*k7.x + qd3.w*k7.y;

            d0 = sub8_sum(d0);
            d1 = sub8_sum(d1);
            d2 = sub8_sum(d2);
            d3 = sub8_sum(d3);

            float total = 0.0f;
            if (d0 > 0.0f) total = fmaf(wv.x, d0, total);
            if (d1 > 0.0f) total = fmaf(wv.y, d1, total);
            if (d2 > 0.0f) total = fmaf(wv.z, d2, total);
            if (d3 > 0.0f) total = fmaf(wv.w, d3, total);

            if (lane_in_8 == t) {
                my_score = total;
            }
        }

        float ordered = __shfl_sync(0xffffffffffffffffULL, my_score, src_lane, 64);
        scores_row[kv_base + lane] = ordered;
        float m = wave64_max(my_score);
        if (lane == 0) {
            cmax_row[chunk] = m;
        }
    }
}

// Small n_q & small n_chunks: 1 wave64/CTA, 1-lane-per-kv via LDS (0 dot shuffles)
__global__ __launch_bounds__(64) void op4_fused_small_q_lds_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int n_q, int N_kv, int n_chunks
) {
    __shared__ uint32_t smem_k[64][65];
    int chunk = blockIdx.y;
    int qi = blockIdx.x;
    if (qi >= n_q || chunk >= n_chunks) return;

    int lane = threadIdx.x;
    int kv_base = chunk * 64;

    int r_base = lane >> 4; // 0..3
    int c_u4 = lane & 15;   // 0..15
    #pragma unroll
    for (int r = 0; r < 64; r += 4) {
        int row = r + r_base;
        uint4 v = *reinterpret_cast<const uint4*>(
            k_cache + (size_t)(kv_base + row) * 128 + c_u4 * 8
        );
        int wc = c_u4 * 4;
        smem_k[row][wc + 0] = v.x;
        smem_k[row][wc + 1] = v.y;
        smem_k[row][wc + 2] = v.z;
        smem_k[row][wc + 3] = v.w;
    }
    __syncthreads();

    float4 wv = *reinterpret_cast<const float4*>(w + (size_t)qi * 4);
    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    const float* qb = q + (size_t)qi * 512;

    #pragma unroll
    for (int d_u32 = 0; d_u32 < 64; d_u32 += 8) {
        float kf[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t raw = smem_k[lane][d_u32 + i];
            half2 h = *reinterpret_cast<const half2*>(&raw);
            float2 f = __half22float2(h);
            kf[i * 2 + 0] = f.x;
            kf[i * 2 + 1] = f.y;
        }
        int d = d_u32 * 2;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float* qh = qb + h * 128 + d;
            float4 q0 = *reinterpret_cast<const float4*>(qh + 0);
            float4 q1 = *reinterpret_cast<const float4*>(qh + 4);
            float4 q2 = *reinterpret_cast<const float4*>(qh + 8);
            float4 q3 = *reinterpret_cast<const float4*>(qh + 12);
            float acc = q0.x*kf[0] + q0.y*kf[1] + q0.z*kf[2] + q0.w*kf[3] +
                        q1.x*kf[4] + q1.y*kf[5] + q1.z*kf[6] + q1.w*kf[7] +
                        q2.x*kf[8] + q2.y*kf[9] + q2.z*kf[10] + q2.w*kf[11] +
                        q3.x*kf[12] + q3.y*kf[13] + q3.z*kf[14] + q3.w*kf[15];
            if (h == 0) dot0 += acc;
            else if (h == 1) dot1 += acc;
            else if (h == 2) dot2 += acc;
            else dot3 += acc;
        }
    }

    float tot = 0.0f;
    if (dot0 > 0.0f) tot = fmaf(wv.x, dot0, tot);
    if (dot1 > 0.0f) tot = fmaf(wv.y, dot1, tot);
    if (dot2 > 0.0f) tot = fmaf(wv.z, dot2, tot);
    if (dot3 > 0.0f) tot = fmaf(wv.w, dot3, tot);

    scores[(size_t)qi * N_kv + kv_base + lane] = tot;
    float mx = wave64_max(tot);
    if (lane == 0) {
        chunk_max[(size_t)qi * n_chunks + chunk] = mx;
    }
}

// Multi-q fused kernel: 4 wave64s (256 threads) per CTA, 1-lane-per-kv (0 dot shuffles),
// LDS K staging (16.25 KiB) + register prefetch of next K chunk, BM = 4 * BM_PER_WAVE.
template <int BM_PER_WAVE>
__global__ __launch_bounds__(256) void op4_fused_1lane_kv_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const float* __restrict__ w,
    float* __restrict__ scores,
    float* __restrict__ chunk_max,
    int n_q, int N_kv, int n_chunks, int chunks_per_cta
) {
    __shared__ uint32_t smem_k[64][65];

    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;

    int qi_base = blockIdx.x * (4 * BM_PER_WAVE) + wave * BM_PER_WAVE;
    int chunk_start = blockIdx.y * chunks_per_cta;
    if (chunk_start >= n_chunks) return;

    float4 wv0 = make_float4(0, 0, 0, 0), wv1 = make_float4(0, 0, 0, 0);
    float4 wv2 = make_float4(0, 0, 0, 0), wv3 = make_float4(0, 0, 0, 0);
    if (BM_PER_WAVE >= 1 && qi_base + 0 < n_q) wv0 = *reinterpret_cast<const float4*>(w + (size_t)(qi_base + 0) * 4);
    if (BM_PER_WAVE >= 2 && qi_base + 1 < n_q) wv1 = *reinterpret_cast<const float4*>(w + (size_t)(qi_base + 1) * 4);
    if (BM_PER_WAVE >= 3 && qi_base + 2 < n_q) wv2 = *reinterpret_cast<const float4*>(w + (size_t)(qi_base + 2) * 4);
    if (BM_PER_WAVE >= 4 && qi_base + 3 < n_q) wv3 = *reinterpret_cast<const float4*>(w + (size_t)(qi_base + 3) * 4);

    int load_row_base = tid >> 4; // 0..15
    int load_col_u4 = tid & 15;   // 0..15
    int wc = load_col_u4 * 4;

    // Initial load of chunk 0 into LDS
    {
        int kv_base0 = chunk_start * 64;
        #pragma unroll
        for (int r = 0; r < 64; r += 16) {
            int row = r + load_row_base;
            uint4 v = *reinterpret_cast<const uint4*>(
                k_cache + (size_t)(kv_base0 + row) * 128 + load_col_u4 * 8
            );
            smem_k[row][wc + 0] = v.x;
            smem_k[row][wc + 1] = v.y;
            smem_k[row][wc + 2] = v.z;
            smem_k[row][wc + 3] = v.w;
        }
        __syncthreads();
    }

    for (int c = 0; c < chunks_per_cta; ++c) {
        int chunk = chunk_start + c;
        if (chunk >= n_chunks) break;
        int kv_base = chunk * 64;

        // Prefetch next chunk's K from global memory into registers while computing current chunk
        uint4 pf0, pf1, pf2, pf3;
        int next_chunk = chunk + 1;
        bool has_next = (c + 1 < chunks_per_cta) && (next_chunk < n_chunks);
        if (has_next) {
            int nkv_base = next_chunk * 64;
            const half* kp0 = k_cache + (size_t)(nkv_base + load_row_base) * 128 + load_col_u4 * 8;
            pf0 = *reinterpret_cast<const uint4*>(kp0);
            pf1 = *reinterpret_cast<const uint4*>(kp0 + 16 * 128);
            pf2 = *reinterpret_cast<const uint4*>(kp0 + 32 * 128);
            pf3 = *reinterpret_cast<const uint4*>(kp0 + 48 * 128);
        }

        if (qi_base < n_q) {
            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
            float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
            float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
            float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;

            #pragma unroll
            for (int d_u32 = 0; d_u32 < 64; d_u32 += 8) {
                float kf[16];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint32_t raw = smem_k[lane][d_u32 + i];
                    half2 h = *reinterpret_cast<const half2*>(&raw);
                    float2 f = __half22float2(h);
                    kf[i * 2 + 0] = f.x;
                    kf[i * 2 + 1] = f.y;
                }
                int d = d_u32 * 2;

                if (BM_PER_WAVE >= 1 && qi_base + 0 < n_q) {
                    const float* qb = q + (size_t)(qi_base + 0) * 512 + d;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const float* qh = qb + h * 128;
                        float4 q0 = *reinterpret_cast<const float4*>(qh + 0);
                        float4 q1 = *reinterpret_cast<const float4*>(qh + 4);
                        float4 q2 = *reinterpret_cast<const float4*>(qh + 8);
                        float4 q3 = *reinterpret_cast<const float4*>(qh + 12);
                        float acc = q0.x*kf[0] + q0.y*kf[1] + q0.z*kf[2] + q0.w*kf[3] +
                                    q1.x*kf[4] + q1.y*kf[5] + q1.z*kf[6] + q1.w*kf[7] +
                                    q2.x*kf[8] + q2.y*kf[9] + q2.z*kf[10] + q2.w*kf[11] +
                                    q3.x*kf[12] + q3.y*kf[13] + q3.z*kf[14] + q3.w*kf[15];
                        if (h == 0) d00 += acc;
                        else if (h == 1) d01 += acc;
                        else if (h == 2) d02 += acc;
                        else d03 += acc;
                    }
                }
                if (BM_PER_WAVE >= 2 && qi_base + 1 < n_q) {
                    const float* qb = q + (size_t)(qi_base + 1) * 512 + d;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const float* qh = qb + h * 128;
                        float4 q0 = *reinterpret_cast<const float4*>(qh + 0);
                        float4 q1 = *reinterpret_cast<const float4*>(qh + 4);
                        float4 q2 = *reinterpret_cast<const float4*>(qh + 8);
                        float4 q3 = *reinterpret_cast<const float4*>(qh + 12);
                        float acc = q0.x*kf[0] + q0.y*kf[1] + q0.z*kf[2] + q0.w*kf[3] +
                                    q1.x*kf[4] + q1.y*kf[5] + q1.z*kf[6] + q1.w*kf[7] +
                                    q2.x*kf[8] + q2.y*kf[9] + q2.z*kf[10] + q2.w*kf[11] +
                                    q3.x*kf[12] + q3.y*kf[13] + q3.z*kf[14] + q3.w*kf[15];
                        if (h == 0) d10 += acc;
                        else if (h == 1) d11 += acc;
                        else if (h == 2) d12 += acc;
                        else d13 += acc;
                    }
                }
                if (BM_PER_WAVE >= 3 && qi_base + 2 < n_q) {
                    const float* qb = q + (size_t)(qi_base + 2) * 512 + d;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const float* qh = qb + h * 128;
                        float4 q0 = *reinterpret_cast<const float4*>(qh + 0);
                        float4 q1 = *reinterpret_cast<const float4*>(qh + 4);
                        float4 q2 = *reinterpret_cast<const float4*>(qh + 8);
                        float4 q3 = *reinterpret_cast<const float4*>(qh + 12);
                        float acc = q0.x*kf[0] + q0.y*kf[1] + q0.z*kf[2] + q0.w*kf[3] +
                                    q1.x*kf[4] + q1.y*kf[5] + q1.z*kf[6] + q1.w*kf[7] +
                                    q2.x*kf[8] + q2.y*kf[9] + q2.z*kf[10] + q2.w*kf[11] +
                                    q3.x*kf[12] + q3.y*kf[13] + q3.z*kf[14] + q3.w*kf[15];
                        if (h == 0) d20 += acc;
                        else if (h == 1) d21 += acc;
                        else if (h == 2) d22 += acc;
                        else d23 += acc;
                    }
                }
                if (BM_PER_WAVE >= 4 && qi_base + 3 < n_q) {
                    const float* qb = q + (size_t)(qi_base + 3) * 512 + d;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const float* qh = qb + h * 128;
                        float4 q0 = *reinterpret_cast<const float4*>(qh + 0);
                        float4 q1 = *reinterpret_cast<const float4*>(qh + 4);
                        float4 q2 = *reinterpret_cast<const float4*>(qh + 8);
                        float4 q3 = *reinterpret_cast<const float4*>(qh + 12);
                        float acc = q0.x*kf[0] + q0.y*kf[1] + q0.z*kf[2] + q0.w*kf[3] +
                                    q1.x*kf[4] + q1.y*kf[5] + q1.z*kf[6] + q1.w*kf[7] +
                                    q2.x*kf[8] + q2.y*kf[9] + q2.z*kf[10] + q2.w*kf[11] +
                                    q3.x*kf[12] + q3.y*kf[13] + q3.z*kf[14] + q3.w*kf[15];
                        if (h == 0) d30 += acc;
                        else if (h == 1) d31 += acc;
                        else if (h == 2) d32 += acc;
                        else d33 += acc;
                    }
                }
            }

            if (BM_PER_WAVE >= 1 && qi_base + 0 < n_q) {
                float t = 0.0f;
                if (d00 > 0.0f) t = fmaf(wv0.x, d00, t);
                if (d01 > 0.0f) t = fmaf(wv0.y, d01, t);
                if (d02 > 0.0f) t = fmaf(wv0.z, d02, t);
                if (d03 > 0.0f) t = fmaf(wv0.w, d03, t);
                scores[(size_t)(qi_base + 0) * N_kv + kv_base + lane] = t;
                float mx = wave64_max(t);
                if (lane == 0) chunk_max[(size_t)(qi_base + 0) * n_chunks + chunk] = mx;
            }
            if (BM_PER_WAVE >= 2 && qi_base + 1 < n_q) {
                float t = 0.0f;
                if (d10 > 0.0f) t = fmaf(wv1.x, d10, t);
                if (d11 > 0.0f) t = fmaf(wv1.y, d11, t);
                if (d12 > 0.0f) t = fmaf(wv1.z, d12, t);
                if (d13 > 0.0f) t = fmaf(wv1.w, d13, t);
                scores[(size_t)(qi_base + 1) * N_kv + kv_base + lane] = t;
                float mx = wave64_max(t);
                if (lane == 0) chunk_max[(size_t)(qi_base + 1) * n_chunks + chunk] = mx;
            }
            if (BM_PER_WAVE >= 3 && qi_base + 2 < n_q) {
                float t = 0.0f;
                if (d20 > 0.0f) t = fmaf(wv2.x, d20, t);
                if (d21 > 0.0f) t = fmaf(wv2.y, d21, t);
                if (d22 > 0.0f) t = fmaf(wv2.z, d22, t);
                if (d23 > 0.0f) t = fmaf(wv2.w, d23, t);
                scores[(size_t)(qi_base + 2) * N_kv + kv_base + lane] = t;
                float mx = wave64_max(t);
                if (lane == 0) chunk_max[(size_t)(qi_base + 2) * n_chunks + chunk] = mx;
            }
            if (BM_PER_WAVE >= 4 && qi_base + 3 < n_q) {
                float t = 0.0f;
                if (d30 > 0.0f) t = fmaf(wv3.x, d30, t);
                if (d31 > 0.0f) t = fmaf(wv3.y, d31, t);
                if (d32 > 0.0f) t = fmaf(wv3.z, d32, t);
                if (d33 > 0.0f) t = fmaf(wv3.w, d33, t);
                scores[(size_t)(qi_base + 3) * N_kv + kv_base + lane] = t;
                float mx = wave64_max(t);
                if (lane == 0) chunk_max[(size_t)(qi_base + 3) * n_chunks + chunk] = mx;
            }
        }

        if (has_next) {
            __syncthreads();
            smem_k[load_row_base + 0][wc + 0] = pf0.x;
            smem_k[load_row_base + 0][wc + 1] = pf0.y;
            smem_k[load_row_base + 0][wc + 2] = pf0.z;
            smem_k[load_row_base + 0][wc + 3] = pf0.w;

            smem_k[load_row_base + 16][wc + 0] = pf1.x;
            smem_k[load_row_base + 16][wc + 1] = pf1.y;
            smem_k[load_row_base + 16][wc + 2] = pf1.z;
            smem_k[load_row_base + 16][wc + 3] = pf1.w;

            smem_k[load_row_base + 32][wc + 0] = pf2.x;
            smem_k[load_row_base + 32][wc + 1] = pf2.y;
            smem_k[load_row_base + 32][wc + 2] = pf2.z;
            smem_k[load_row_base + 32][wc + 3] = pf2.w;

            smem_k[load_row_base + 48][wc + 0] = pf3.x;
            smem_k[load_row_base + 48][wc + 1] = pf3.y;
            smem_k[load_row_base + 48][wc + 2] = pf3.z;
            smem_k[load_row_base + 48][wc + 3] = pf3.w;
            __syncthreads();
        }
    }
}

void launch_op4_indexer(
    const float* q, const half* k_cache, const float* w,
    float* scores, float* chunk_max,
    int n_q, int N_kv, int H_idx, int D_idx, cudaStream_t stream
) {
    if (H_idx == 4 && D_idx == 128 && (N_kv & 63) == 0 && N_kv > 0 && n_q > 0) {
        int n_chunks = N_kv >> 6;
        if (n_q <= 2) {
            if (n_chunks <= 128) {
                dim3 g(n_q, n_chunks);
                op4_fused_small_q_lds_kernel<<<g, 64, 0, stream>>>(
                    q, k_cache, w, scores, chunk_max, n_q, N_kv, n_chunks
                );
            } else {
                int total_ctas = n_chunks * n_q;
                int chunks_per_cta = total_ctas / 448;
                if (chunks_per_cta < 1) chunks_per_cta = 1;
                if (chunks_per_cta > 8) chunks_per_cta = 8;
                int gy = (n_chunks + chunks_per_cta - 1) / chunks_per_cta;
                dim3 g(n_q, gy);
                op4_fused_small_q_8t_kernel<<<g, 64, 0, stream>>>(
                    q, k_cache, w, scores, chunk_max, n_q, N_kv, n_chunks, chunks_per_cta
                );
            }
        } else if (n_q <= 4) {
            int gx = 1;
            int chunks_per_cta = 1;
            if (n_chunks > 224) {
                chunks_per_cta = n_chunks / 224;
                if (chunks_per_cta > 4) chunks_per_cta = 4;
            }
            int gy = (n_chunks + chunks_per_cta - 1) / chunks_per_cta;
            dim3 g(gx, gy);
            op4_fused_1lane_kv_kernel<1><<<g, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv, n_chunks, chunks_per_cta
            );
        } else if (n_q <= 8) {
            int gx = 1;
            int chunks_per_cta = 1;
            if (n_chunks > 224) {
                chunks_per_cta = n_chunks / 224;
                if (chunks_per_cta > 4) chunks_per_cta = 4;
            }
            int gy = (n_chunks + chunks_per_cta - 1) / chunks_per_cta;
            dim3 g(gx, gy);
            op4_fused_1lane_kv_kernel<2><<<g, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv, n_chunks, chunks_per_cta
            );
        } else {
            int gx = (n_q + 15) >> 4;
            int total_ctas = n_chunks * gx;
            int chunks_per_cta = 1;
            if (total_ctas > 224) {
                chunks_per_cta = total_ctas / 224;
                if (chunks_per_cta > 4) chunks_per_cta = 4;
            }
            int gy = (n_chunks + chunks_per_cta - 1) / chunks_per_cta;
            dim3 g(gx, gy);
            op4_fused_1lane_kv_kernel<4><<<g, 256, 0, stream>>>(
                q, k_cache, w, scores, chunk_max, n_q, N_kv, n_chunks, chunks_per_cta
            );
        }
        return;
    }

    dim3 g1(N_kv, n_q);
    op4_stage1_fallback_kernel<<<g1, 64, 0, stream>>>(q, k_cache, w, scores, n_q, N_kv, H_idx, D_idx);
    dim3 g2(N_kv / 64, n_q);
    op4_stage2_fallback_kernel<<<g2, 64, 0, stream>>>(scores, chunk_max, n_q, N_kv);
}
