#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

struct block_q8_1 {
    half2 ds;
    int8_t qs[32];
};

static __device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + exp2f(-x * 1.4426950408889634f));
}

static __device__ __forceinline__ float fast_tanhf(float z) {
    float az = fabsf(z);
    if (az >= 10.0f) return copysignf(1.0f, z);
    if (az < 0.05f) {
        float z2 = z * z;
        return z * (1.0f - z2 * (0.333333343f - 0.133333340f * z2));
    }
    float e = exp2f(-2.8853900817779268f * az);
    return copysignf((1.0f - e) / (1.0f + e), z);
}

// ============================================================================
// SINGLE-LAUNCH UBER-KERNEL: Fuses all 5 independent ops into 1 CTA grid
// Eliminates 4/5 kernel launches + 4 stream barriers + overlaps all 5 ops!
// Schedule order (longest CTAs first, shortest CTAs last for tail hiding):
//   [0, o_rms)       : SSM Conv1D + SiLU + State (vec4 + time-tiled)
//   [o_rms, o_topk)  : Trunk RMSNorm + fused in-register Q8_1 (ncols <= 3072)
//   [o_topk, o_qk)   : 512-Expert Pre-exp Top-K MoE (float4 + 12 parallel expf)
//   [o_qk, o_sc)     : QK Head RMSNorm (dim=128, 8..32 groups/CTA)
//   [o_sc, total)    : Softcap F32 (2x float4 = 8 floats/thread)
// ============================================================================
static __global__ __launch_bounds__(256) void uber_norm_topk_ssm_256(
    // Block range boundaries
    int o_rms, int o_topk, int o_qk, int o_sc,
    // 1. RMSNorm + Q8_1
    const float* __restrict__ rms_x, const float* __restrict__ rms_w,
    float* __restrict__ rms_f32_out, block_q8_1* __restrict__ rms_q8_out,
    int rms_cols, float rms_eps,
    // 2. QK RMSNorm
    const float* __restrict__ qk_x, const float* __restrict__ qk_w,
    float* __restrict__ qk_out, int qk_groups, float qk_eps, int qk_g_per_sub,
    // 3. Top-K MoE
    const float* __restrict__ router_logits, float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids, int n_tokens, int top_k,
    // 4. SSM Conv1D
    const float* __restrict__ ssm_x, const float* __restrict__ ssm_state_in,
    const float* __restrict__ ssm_w, float* __restrict__ ssm_out,
    float* __restrict__ ssm_state_out, int ssm_channels, int ssm_t, int ssm_seqs,
    int ssm_gx, int ssm_t_tile,
    // 5. Softcap F32
    const float* __restrict__ sc_in, float* __restrict__ sc_out,
    float sc_scale, float sc_cap, int64_t sc_n
) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;

    // --- OP 4 (First): SSM Conv1D + SiLU + State ---
    if (blk < o_rms) {
        const int bx = blk % ssm_gx;
        const int tmp = blk / ssm_gx;
        const int seq = tmp % ssm_seqs;
        const int tz = tmp / ssm_seqs;

        const int c4 = bx * 256 + tid;
        const int ch4 = ssm_channels >> 2;
        if (c4 >= ch4) return;
        const int t_start = tz * ssm_t_tile;
        if (t_start >= ssm_t) return;
        const int t_end = (t_start + ssm_t_tile < ssm_t) ? (t_start + ssm_t_tile) : ssm_t;

        const int c0 = c4 << 2;
        const float4* w4 = reinterpret_cast<const float4*>(ssm_w);
        const float4 w0 = w4[c0 + 0];
        const float4 w1 = w4[c0 + 1];
        const float4 w2 = w4[c0 + 2];
        const float4 w3 = w4[c0 + 3];

        const float4* x_seq4 = reinterpret_cast<const float4*>(ssm_x + (size_t)seq * ssm_t * ssm_channels);
        float4* y_seq4 = reinterpret_cast<float4*>(ssm_out + (size_t)seq * ssm_t * ssm_channels);

        float4 s0, s1, s2;
        if (t_start == 0) {
            const float4* st_in4 = reinterpret_cast<const float4*>(ssm_state_in + ((size_t)seq * ssm_channels + c0) * 3);
            float4 a0 = st_in4[0];
            float4 a1 = st_in4[1];
            float4 a2 = st_in4[2];
            s0 = make_float4(a0.x, a0.w, a1.z, a2.y);
            s1 = make_float4(a0.y, a1.x, a1.w, a2.z);
            s2 = make_float4(a0.z, a1.y, a2.x, a2.w);
        } else {
            s0 = x_seq4[(size_t)(t_start - 3) * ch4 + c4];
            s1 = x_seq4[(size_t)(t_start - 2) * ch4 + c4];
            s2 = x_seq4[(size_t)(t_start - 1) * ch4 + c4];
        }

        int t = t_start;
        float4 xt = x_seq4[(size_t)t * ch4 + c4];
        for (; t + 1 < t_end; ++t) {
            float4 xt_next = x_seq4[(size_t)(t + 1) * ch4 + c4];
            float sum0 = s0.x * w0.x + s1.x * w0.y + s2.x * w0.z + xt.x * w0.w;
            float sum1 = s0.y * w1.x + s1.y * w1.y + s2.y * w1.z + xt.y * w1.w;
            float sum2 = s0.z * w2.x + s1.z * w2.y + s2.z * w2.z + xt.z * w2.w;
            float sum3 = s0.w * w3.x + s1.w * w3.y + s2.w * w3.z + xt.w * w3.w;
            y_seq4[(size_t)t * ch4 + c4] = make_float4(
                fast_silu(sum0), fast_silu(sum1), fast_silu(sum2), fast_silu(sum3)
            );
            s0 = s1;
            s1 = s2;
            s2 = xt;
            xt = xt_next;
        }
        // Final step t = t_end - 1
        {
            float sum0 = s0.x * w0.x + s1.x * w0.y + s2.x * w0.z + xt.x * w0.w;
            float sum1 = s0.y * w1.x + s1.y * w1.y + s2.y * w1.z + xt.y * w1.w;
            float sum2 = s0.z * w2.x + s1.z * w2.y + s2.z * w2.z + xt.z * w2.w;
            float sum3 = s0.w * w3.x + s1.w * w3.y + s2.w * w3.z + xt.w * w3.w;
            y_seq4[(size_t)t * ch4 + c4] = make_float4(
                fast_silu(sum0), fast_silu(sum1), fast_silu(sum2), fast_silu(sum3)
            );
            s0 = s1;
            s1 = s2;
            s2 = xt;
        }

        if (t_end == ssm_t) {
            float4* st_out4 = reinterpret_cast<float4*>(ssm_state_out + ((size_t)seq * ssm_channels + c0) * 3);
            st_out4[0] = make_float4(s0.x, s1.x, s2.x, s0.y);
            st_out4[1] = make_float4(s1.y, s2.y, s0.z, s1.z);
            st_out4[2] = make_float4(s2.z, s0.w, s1.w, s2.w);
        }
        return;
    }

    // --- OP 1 (Second): Trunk RMSNorm + fused in-register Q8_1 ---
    if (blk < o_topk) {
        const int row = blk - o_rms;
        const int wave = tid >> 6;
        const int lane = tid & 63;
        const int g8 = tid & 7;
        const int b_base = tid >> 3;

        __shared__ float sm_sum[4];

        const float4* xr4 = reinterpret_cast<const float4*>(rms_x + (size_t)row * rms_cols);
        const float4* wr4 = reinterpret_cast<const float4*>(rms_w);
        float4* yr4 = reinterpret_cast<float4*>(rms_f32_out + (size_t)row * rms_cols);
        block_q8_1* qr = rms_q8_out + (size_t)row * (rms_cols >> 5);

        const int n4 = rms_cols >> 2;
        float4 xv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 xv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 xv2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 wv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 wv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 wv2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float ss = 0.0f;
        if (tid < n4) {
            xv0 = xr4[tid];
            wv0 = wr4[tid];
            ss += xv0.x * xv0.x + xv0.y * xv0.y + xv0.z * xv0.z + xv0.w * xv0.w;
        }
        if (tid + 256 < n4) {
            xv1 = xr4[tid + 256];
            wv1 = wr4[tid + 256];
            ss += xv1.x * xv1.x + xv1.y * xv1.y + xv1.z * xv1.z + xv1.w * xv1.w;
        }
        if (tid + 512 < n4) {
            xv2 = xr4[tid + 512];
            wv2 = wr4[tid + 512];
            ss += xv2.x * xv2.x + xv2.y * xv2.y + xv2.z * xv2.z + xv2.w * xv2.w;
        }

        ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 32);
        ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 16);
        ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 8);
        ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 4);
        ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 2);
        ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 1);
        if (lane == 0) sm_sum[wave] = ss;
        __syncthreads();

        float tot = sm_sum[0] + sm_sum[1] + sm_sum[2] + sm_sum[3];
        float sc = rsqrtf(tot / (float)rms_cols + rms_eps);

        auto emit_chunk = [&](int idx4, int ib, const float4& xv, const float4& wv) {
            if (idx4 >= n4) return;
            float y0 = xv.x * sc * wv.x;
            float y1 = xv.y * sc * wv.y;
            float y2 = xv.z * sc * wv.z;
            float y3 = xv.w * sc * wv.w;
            yr4[idx4] = make_float4(y0, y1, y2, y3);

            float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 1));

            float d = amax / 127.0f;
            float id = (amax == 0.0f) ? 0.0f : (127.0f / amax);
            int q0 = __float2int_rn(y0 * id);
            int q1 = __float2int_rn(y1 * id);
            int q2 = __float2int_rn(y2 * id);
            int q3 = __float2int_rn(y3 * id);

            int qsum = q0 + q1 + q2 + q3;
            qsum += __shfl_xor_sync(0xffffffffffffffffULL, qsum, 4);
            qsum += __shfl_xor_sync(0xffffffffffffffffULL, qsum, 2);
            qsum += __shfl_xor_sync(0xffffffffffffffffULL, qsum, 1);

            uint32_t qpack = (uint32_t)(uint8_t)(int8_t)q0
                           | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                           | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                           | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
            reinterpret_cast<uint32_t*>(qr[ib].qs)[g8] = qpack;
            if (g8 == 0) {
                qr[ib].ds = __floats2half2_rn(d, (float)qsum * d);
            }
        };

        emit_chunk(tid, b_base, xv0, wv0);
        emit_chunk(tid + 256, b_base + 32, xv1, wv1);
        emit_chunk(tid + 512, b_base + 64, xv2, wv2);
        return;
    }

    // --- OP 3 (Third): 512-Expert Pre-exp Top-K MoE ---
    if (blk < o_qk) {
        const int wave = tid >> 6;
        const int lane = tid & 63;
        const int row = (blk - o_topk) * 4 + wave;
        if (row >= n_tokens) return;

        const float4* lr4 = reinterpret_cast<const float4*>(router_logits + (size_t)row * 512);
        float* wr = topk_weights + (size_t)row * top_k;
        int32_t* ir = topk_ids + (size_t)row * top_k;

        float4 a0 = lr4[lane];
        float4 a1 = lr4[lane + 64];
        float vals[8];
        vals[0] = isnan(a0.x) ? -FLT_MAX : a0.x;
        vals[1] = isnan(a0.y) ? -FLT_MAX : a0.y;
        vals[2] = isnan(a0.z) ? -FLT_MAX : a0.z;
        vals[3] = isnan(a0.w) ? -FLT_MAX : a0.w;
        vals[4] = isnan(a1.x) ? -FLT_MAX : a1.x;
        vals[5] = isnan(a1.y) ? -FLT_MAX : a1.y;
        vals[6] = isnan(a1.z) ? -FLT_MAX : a1.z;
        vals[7] = isnan(a1.w) ? -FLT_MAX : a1.w;

        float max_v = fmaxf(
            fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
            fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7]))
        );
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            max_v = fmaxf(max_v, __shfl_xor_sync(0xffffffffffffffffULL, max_v, off));
        }

        const int base0 = lane << 2;
        float local_best_v = -INFINITY;
        int local_best_e = 512;
        int local_best_i = -1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = vals[i];
            if (v <= -FLT_MAX * 0.5f || (v - max_v) < -88.722839f) {
                v = -FLT_MAX;
            }
            vals[i] = v;
            int e = ((i & 4) << 6) + base0 + (i & 3);
            if (v > local_best_v || (v == local_best_v && e < local_best_e)) {
                local_best_v = v;
                local_best_e = e;
                local_best_i = i;
            }
        }

        float my_sel_v = -FLT_MAX;
        int my_sel_e = 0;

        for (int k = 0; k < top_k; ++k) {
            float best_v = local_best_v;
            int best_e = local_best_e;
            #pragma unroll
            for (int mask = 32; mask > 0; mask >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffffffffffULL, best_v, mask);
                int oe   = __shfl_xor_sync(0xffffffffffffffffULL, best_e, mask);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            if (lane == k) {
                my_sel_v = best_v;
                my_sel_e = best_e;
            }
            if (best_e == local_best_e) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i == local_best_i) vals[i] = -INFINITY;
                }
                local_best_v = -INFINITY;
                local_best_e = 512;
                local_best_i = -1;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = vals[i];
                    int e = ((i & 4) << 6) + base0 + (i & 3);
                    if (v > local_best_v || (v == local_best_v && e < local_best_e)) {
                        local_best_v = v;
                        local_best_e = e;
                        local_best_i = i;
                    }
                }
            }
        }

        float my_w = 0.0f;
        if (lane < top_k) {
            my_w = (my_sel_v <= -FLT_MAX * 0.5f) ? 0.0f : expf(my_sel_v - max_v);
        }
        float wt_sum = my_w;
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            wt_sum += __shfl_xor_sync(0xffffffffffffffffULL, wt_sum, off);
        }
        float norm_inv = (wt_sum > 0.0f) ? (1.0f / wt_sum) : 0.0f;
        if (lane < top_k) {
            ir[lane] = my_sel_e;
            wr[lane] = my_w * norm_inv;
        }
        return;
    }

    // --- OP 2 (Fourth): QK Head RMSNorm (dim=128) ---
    if (blk < o_sc) {
        const int sub_id = tid >> 5;
        const int lane32 = tid & 31;
        const int qblk = blk - o_qk;
        const float4 wv = reinterpret_cast<const float4*>(qk_w)[lane32];
        const int g_base = qblk * (8 * qk_g_per_sub) + sub_id;
        for (int it = 0; it < qk_g_per_sub; ++it) {
            int g = g_base + it * 8;
            if (g >= qk_groups) return;
            const float4 xv = reinterpret_cast<const float4*>(qk_x + (size_t)g * 128)[lane32];
            float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 16);
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 8);
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 4);
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 2);
            ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 1);
            float sc = rsqrtf(ss * (1.0f / 128.0f) + qk_eps);
            reinterpret_cast<float4*>(qk_out + (size_t)g * 128)[lane32] = make_float4(
                xv.x * sc * wv.x, xv.y * sc * wv.y, xv.z * sc * wv.z, xv.w * sc * wv.w
            );
        }
        return;
    }

    // --- OP 5 (Fifth): Softcap F32 (2x float4 = 8 floats/thread) ---
    {
        const int64_t sblk = (int64_t)(blk - o_sc);
        const int64_t i8 = sblk * 256 + tid;
        const int64_t n4 = sc_n >> 2;
        const int64_t idx0 = i8 * 2;
        const int64_t idx1 = idx0 + 1;
        const float4* in4 = reinterpret_cast<const float4*>(sc_in);
        float4* out4 = reinterpret_cast<float4*>(sc_out);
        if (idx1 < n4) {
            float4 v0 = in4[idx0];
            float4 v1 = in4[idx1];
            v0.x = fast_tanhf(sc_scale * v0.x) * sc_cap;
            v0.y = fast_tanhf(sc_scale * v0.y) * sc_cap;
            v0.z = fast_tanhf(sc_scale * v0.z) * sc_cap;
            v0.w = fast_tanhf(sc_scale * v0.w) * sc_cap;
            v1.x = fast_tanhf(sc_scale * v1.x) * sc_cap;
            v1.y = fast_tanhf(sc_scale * v1.y) * sc_cap;
            v1.z = fast_tanhf(sc_scale * v1.z) * sc_cap;
            v1.w = fast_tanhf(sc_scale * v1.w) * sc_cap;
            out4[idx0] = v0;
            out4[idx1] = v1;
        } else if (idx0 < n4) {
            float4 v0 = in4[idx0];
            v0.x = fast_tanhf(sc_scale * v0.x) * sc_cap;
            v0.y = fast_tanhf(sc_scale * v0.y) * sc_cap;
            v0.z = fast_tanhf(sc_scale * v0.z) * sc_cap;
            v0.w = fast_tanhf(sc_scale * v0.w) * sc_cap;
            out4[idx0] = v0;
            if (idx1 == n4) {
                int64_t base = n4 << 2;
                for (int64_t j = base; j < sc_n; ++j) {
                    sc_out[j] = fast_tanhf(sc_scale * sc_in[j]) * sc_cap;
                }
            }
        } else if (idx0 == n4) {
            int64_t base = n4 << 2;
            for (int64_t j = base; j < sc_n; ++j) {
                sc_out[j] = fast_tanhf(sc_scale * sc_in[j]) * sc_cap;
            }
        }
    }
}

// ============================================================================
// Generic fallback kernels (for non-standard shapes)
// ============================================================================
static __global__ __launch_bounds__(256) void fallback_rms_norm_q8_1(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ f32_out, block_q8_1* __restrict__ q8_out,
    int ncols, float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int g8 = tid & 7;
    __shared__ float sm_sum[4];

    const float4* xr4 = reinterpret_cast<const float4*>(x + (size_t)row * ncols);
    const float4* wr4 = reinterpret_cast<const float4*>(w);
    float4* yr4 = reinterpret_cast<float4*>(f32_out + (size_t)row * ncols);
    block_q8_1* qr = q8_out + (size_t)row * (ncols >> 5);
    const int n4 = ncols >> 2;

    float ss = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 xv = xr4[i];
        ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 32);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 16);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 8);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 4);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 2);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 1);
    if (lane == 0) sm_sum[wave] = ss;
    __syncthreads();

    float tot = sm_sum[0] + sm_sum[1] + sm_sum[2] + sm_sum[3];
    float sc = rsqrtf(tot / (float)ncols + eps);

    for (int i = tid; i < n4; i += 256) {
        float4 xv = xr4[i];
        float4 wv = wr4[i];
        float y0 = xv.x * sc * wv.x;
        float y1 = xv.y * sc * wv.y;
        float y2 = xv.z * sc * wv.z;
        float y3 = xv.w * sc * wv.w;
        yr4[i] = make_float4(y0, y1, y2, y3);

        float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 1));

        float d = amax / 127.0f;
        float id = (amax == 0.0f) ? 0.0f : (127.0f / amax);
        int q0 = __float2int_rn(y0 * id);
        int q1 = __float2int_rn(y1 * id);
        int q2 = __float2int_rn(y2 * id);
        int q3 = __float2int_rn(y3 * id);

        int qsum = q0 + q1 + q2 + q3;
        qsum += __shfl_xor_sync(0xffffffffffffffffULL, qsum, 4);
        qsum += __shfl_xor_sync(0xffffffffffffffffULL, qsum, 2);
        qsum += __shfl_xor_sync(0xffffffffffffffffULL, qsum, 1);

        int ib = i >> 3;
        uint32_t qpack = (uint32_t)(uint8_t)(int8_t)q0
                       | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                       | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                       | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
        reinterpret_cast<uint32_t*>(qr[ib].qs)[g8] = qpack;
        if (g8 == 0) qr[ib].ds = __floats2half2_rn(d, (float)qsum * d);
    }
}

static __global__ __launch_bounds__(256) void fallback_qk_rms_norm(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    int qk_groups, int qk_dim, float eps
) {
    const int tid = threadIdx.x;
    const int sub_id = tid >> 5;
    const int lane32 = tid & 31;
    const int g = blockIdx.x * 8 + sub_id;
    if (g >= qk_groups) return;

    const float* xg = x + (size_t)g * qk_dim;
    float* yg = out + (size_t)g * qk_dim;
    float ss = 0.0f;
    for (int i = lane32; i < qk_dim; i += 32) {
        float v = xg[i];
        ss += v * v;
    }
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 16);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 8);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 4);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 2);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 1);
    float sc = rsqrtf(ss / (float)qk_dim + eps);
    for (int i = lane32; i < qk_dim; i += 32) {
        yg[i] = xg[i] * sc * w[i];
    }
}

static __global__ __launch_bounds__(256) void fallback_topk_moe(
    const float* __restrict__ logits, float* __restrict__ weights, int32_t* __restrict__ ids,
    int n_tokens, int n_experts, int top_k
) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= n_tokens) return;
    const float* lr = logits + (size_t)row * n_experts;
    float* wr = weights + (size_t)row * top_k;
    int32_t* ir = ids + (size_t)row * top_k;

    float vals[8];
    float max_v = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = lane + i * 64;
        float v = (e < n_experts) ? lr[e] : -INFINITY;
        if (isnan(v)) v = -FLT_MAX;
        vals[i] = v;
        if (e < n_experts) max_v = fmaxf(max_v, v);
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        max_v = fmaxf(max_v, __shfl_xor_sync(0xffffffffffffffffULL, max_v, off));

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = lane + i * 64;
        if (e < n_experts) {
            if (vals[i] <= -FLT_MAX * 0.5f || (vals[i] - max_v) < -88.722839f) vals[i] = -FLT_MAX;
        } else {
            vals[i] = -INFINITY;
        }
    }

    float my_sel_v = -FLT_MAX;
    int my_sel_e = 0;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int best_e = n_experts;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int e = lane + i * 64;
            if (e < n_experts && (vals[i] > best_v || (vals[i] == best_v && e < best_e))) {
                best_v = vals[i];
                best_e = e;
            }
        }
        #pragma unroll
        for (int mask = 32; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffffffffffULL, best_v, mask);
            int oe   = __shfl_xor_sync(0xffffffffffffffffULL, best_e, mask);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == k) { my_sel_v = best_v; my_sel_e = best_e; }
        if ((best_e & 63) == lane) {
            int slot = best_e >> 6;
            #pragma unroll
            for (int i = 0; i < 8; ++i) if (i == slot) vals[i] = -INFINITY;
        }
    }
    float my_w = (lane < top_k && my_sel_v > -FLT_MAX * 0.5f) ? expf(my_sel_v - max_v) : 0.0f;
    float wt_sum = my_w;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        wt_sum += __shfl_xor_sync(0xffffffffffffffffULL, wt_sum, off);
    float norm_inv = (wt_sum > 0.0f) ? (1.0f / wt_sum) : 0.0f;
    if (lane < top_k) { ir[lane] = my_sel_e; wr[lane] = my_w * norm_inv; }
}

static __global__ __launch_bounds__(256) void fallback_ssm_conv_state_d4(
    const float* __restrict__ x, const float* __restrict__ state_in, const float* __restrict__ w,
    float* __restrict__ out, float* __restrict__ state_out,
    int channels, int n_t
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int seq = blockIdx.y;
    if (c >= channels) return;
    const float4 wv = reinterpret_cast<const float4*>(w)[c];
    const float* st_in = state_in + ((size_t)seq * channels + c) * 3;
    float s0 = st_in[0], s1 = st_in[1], s2 = st_in[2];
    const float* x_seq = x + (size_t)seq * n_t * channels + c;
    float* y_seq = out + (size_t)seq * n_t * channels + c;
    for (int t = 0; t < n_t; ++t) {
        float xt = x_seq[(size_t)t * channels];
        float sum = s0 * wv.x + s1 * wv.y + s2 * wv.z + xt * wv.w;
        y_seq[(size_t)t * channels] = fast_silu(sum);
        s0 = s1; s1 = s2; s2 = xt;
    }
    float* st_out = state_out + ((size_t)seq * channels + c) * 3;
    st_out[0] = s0; st_out[1] = s1; st_out[2] = s2;
}

static __global__ __launch_bounds__(256) void fallback_softcap_f32(
    const float* __restrict__ x, float* __restrict__ dst, float scale, float softcap, int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = fast_tanhf(scale * x[i]) * softcap;
}

void launch_norm_topk_ssm_xcore(
    const float* rms_x, const float* rms_w, float* rms_f32_out, void* rms_q8_1_out, int rms_rows, int rms_cols, float rms_eps,
    const float* qk_x, const float* qk_w, float* qk_out, int qk_groups, int qk_dim, float qk_eps,
    const float* router_logits, float* topk_weights, int32_t* topk_ids, int n_tokens, int n_experts, int top_k,
    const float* ssm_x, const float* ssm_state_in, const float* ssm_w, float* ssm_out, float* ssm_state_out, int ssm_channels, int ssm_t, int ssm_seqs,
    const float* sc_in, float* sc_out, float sc_scale, float sc_cap, int64_t sc_n,
    cudaStream_t stream
) {
    bool can_uber = (rms_rows == 0 || (rms_cols <= 3072 && (rms_cols & 31) == 0))
                 && (qk_groups == 0 || qk_dim == 128)
                 && (n_tokens == 0 || (n_experts == 512 && top_k <= 64))
                 && (ssm_t == 0 || ssm_seqs == 0 || (ssm_channels & 3) == 0);

    if (can_uber) {
        int ssm_gx = 0, ssm_t_tile = 1, b_ssm = 0;
        if (ssm_t > 0 && ssm_seqs > 0) {
            int ch4 = ssm_channels >> 2;
            ssm_gx = (ch4 + 255) >> 8;
            ssm_t_tile = (ssm_t <= 16) ? ssm_t : ((ssm_t >= 512) ? 64 : 32);
            int n_tiles = (ssm_t + ssm_t_tile - 1) / ssm_t_tile;
            b_ssm = ssm_gx * ssm_seqs * n_tiles;
        }
        int b_rms = (rms_rows > 0) ? rms_rows : 0;
        int b_topk = (n_tokens > 0) ? ((n_tokens + 3) >> 2) : 0;
        int qk_g_per_sub = (qk_groups >= 512) ? 4 : 1;
        int b_qk = (qk_groups > 0) ? ((qk_groups + (8 * qk_g_per_sub) - 1) / (8 * qk_g_per_sub)) : 0;
        int b_sc = 0;
        if (sc_n > 0) {
            int64_t n8 = (sc_n + 7) >> 3;
            b_sc = (int)((n8 + 255) >> 8);
        }

        int o_rms  = b_ssm;
        int o_topk = o_rms + b_rms;
        int o_qk   = o_topk + b_topk;
        int o_sc   = o_qk + b_qk;
        int total  = o_sc + b_sc;

        if (total > 0) {
            uber_norm_topk_ssm_256<<<total, 256, 0, stream>>>(
                o_rms, o_topk, o_qk, o_sc,
                rms_x, rms_w, rms_f32_out, reinterpret_cast<block_q8_1*>(rms_q8_1_out), rms_cols, rms_eps,
                qk_x, qk_w, qk_out, qk_groups, qk_eps, qk_g_per_sub,
                router_logits, topk_weights, topk_ids, n_tokens, top_k,
                ssm_x, ssm_state_in, ssm_w, ssm_out, ssm_state_out, ssm_channels, ssm_t, ssm_seqs, ssm_gx, ssm_t_tile,
                sc_in, sc_out, sc_scale, sc_cap, sc_n
            );
        }
        return;
    }

    if (rms_rows > 0) {
        fallback_rms_norm_q8_1<<<rms_rows, 256, 0, stream>>>(
            rms_x, rms_w, rms_f32_out, reinterpret_cast<block_q8_1*>(rms_q8_1_out), rms_cols, rms_eps
        );
    }
    if (qk_groups > 0) {
        fallback_qk_rms_norm<<<(qk_groups + 7) >> 3, 256, 0, stream>>>(qk_x, qk_w, qk_out, qk_groups, qk_dim, qk_eps);
    }
    if (n_tokens > 0) {
        fallback_topk_moe<<<(n_tokens + 3) >> 2, dim3(64, 4), 0, stream>>>(
            router_logits, topk_weights, topk_ids, n_tokens, n_experts, top_k
        );
    }
    if (ssm_t > 0 && ssm_seqs > 0) {
        fallback_ssm_conv_state_d4<<<dim3((ssm_channels + 255) >> 8, ssm_seqs), 256, 0, stream>>>(
            ssm_x, ssm_state_in, ssm_w, ssm_out, ssm_state_out, ssm_channels, ssm_t
        );
    }
    if (sc_n > 0) {
        fallback_softcap_f32<<<(unsigned)((sc_n + 255) >> 8), 256, 0, stream>>>(
            sc_in, sc_out, sc_scale, sc_cap, sc_n
        );
    }
}
