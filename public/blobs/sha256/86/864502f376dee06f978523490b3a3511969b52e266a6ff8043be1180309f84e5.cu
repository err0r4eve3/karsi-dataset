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

static __device__ __forceinline__ float fast_softcap_folded(float x, float neg2_log2e_abs_scale, float signed_cap) {
    float e = exp2f(neg2_log2e_abs_scale * fabsf(x));
    return copysignf((1.0f - e) / (1.0f + e), x) * signed_cap;
}

static __device__ __forceinline__ uint64_t pack_topk_key(float v, int e) {
    v += 0.0f; // canonicalize -0.0f -> +0.0f
    uint32_t bits = __float_as_uint(v);
    uint32_t key = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return ((uint64_t)key << 32) | (uint32_t)(511 - e);
}

static __device__ __forceinline__ float unpack_topk_val(uint64_t p) {
    uint32_t key = (uint32_t)(p >> 32);
    uint32_t bits = (key & 0x80000000u) ? (key & 0x7fffffffu) : ~key;
    return __uint_as_float(bits);
}

static __device__ __forceinline__ int unpack_topk_exp(uint64_t p) {
    return 511 - (int)(uint32_t)p;
}

// ============================================================================
// SINGLE-LAUNCH UBER-KERNEL v4 (Target: <= 64 MTregs -> 8 warps/PEU = 2 CTAs/PEU)
// Upgrades over v3:
//   1. Coalesced 128-bit WSM staging for SSM w, state_in, state_out (8 KiB WSM)
//   2. 2-step pipelined SSM time loop (overlaps xt_next load with fast_silu)
//   3. Faster Top-K single-lane rescan (1 pack_topk_key instead of 8)
//   4. Folded softcap scale/cap (saves 1 FMUL/elem) + 8x QK weight reuse
//   5. RMSNorm Q8_1 multiply by (1/127) instead of hardware divide
// ============================================================================
static __global__ __launch_bounds__(256) void uber_norm_topk_ssm_256(
    int o_rms, int o_topk, int o_qk, int o_sc,
    const float* __restrict__ rms_x, const float* __restrict__ rms_w,
    float* __restrict__ rms_f32_out, block_q8_1* __restrict__ rms_q8_out,
    int rms_cols, float rms_eps,
    const float* __restrict__ qk_x, const float* __restrict__ qk_w,
    float* __restrict__ qk_out, int qk_groups, float qk_eps, int qk_g_per_sub,
    const float* __restrict__ router_logits, float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids, int n_tokens, int top_k,
    const float* __restrict__ ssm_x, const float* __restrict__ ssm_state_in,
    const float* __restrict__ ssm_w, float* __restrict__ ssm_out,
    float* __restrict__ ssm_state_out, int ssm_channels, int ssm_t, int ssm_seqs,
    int ssm_gx, int ssm_t_tile,
    const float* __restrict__ sc_in, float* __restrict__ sc_out,
    float sc_neg2_log2e_abs_scale, float sc_signed_cap, int64_t sc_n
) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;

    // Shared 8 KiB scratchpad reused across mutually exclusive CTA roles
    __shared__ float4 sm_buf4[512]; // 2048 floats = 8192 bytes

    // --- OP 4 (First): SSM Conv1D + SiLU + State (float2/thread + coalesced WSM staging) ---
    if (blk < o_rms) {
        const int bx = blk % ssm_gx;
        const int tmp = blk / ssm_gx;
        const int seq = tmp % ssm_seqs;
        const int tz = tmp / ssm_seqs;

        const int ch2 = ssm_channels >> 1;
        const int c2_base = bx * 256;
        const int c2 = c2_base + tid;
        const int t_start = tz * ssm_t_tile;
        if (t_start >= ssm_t) return;
        const int t_end = (t_start + ssm_t_tile < ssm_t) ? (t_start + ssm_t_tile) : ssm_t;

        const bool full_blk = (c2_base + 256 <= ch2) && ((ssm_channels & 3) == 0);
        const int c0_base = c2_base << 1;

        float4 w0, w1;
        if (full_blk) {
            // Coalesced 128-bit load of 512 channels * 4 weights = 512 float4s
            const float4* w_blk4 = reinterpret_cast<const float4*>(ssm_w + (size_t)c0_base * 4);
            sm_buf4[tid] = w_blk4[tid];
            sm_buf4[tid + 256] = w_blk4[tid + 256];
            __syncthreads();
            w0 = sm_buf4[tid * 2 + 0];
            w1 = sm_buf4[tid * 2 + 1];
            __syncthreads();
        } else if (c2 < ch2) {
            const float4* w4 = reinterpret_cast<const float4*>(ssm_w);
            w0 = w4[(c2 << 1) + 0];
            w1 = w4[(c2 << 1) + 1];
        }

        const float2* x_seq2 = reinterpret_cast<const float2*>(ssm_x + (size_t)seq * ssm_t * ssm_channels);
        float2* y_seq2 = reinterpret_cast<float2*>(ssm_out + (size_t)seq * ssm_t * ssm_channels);

        float2 s0, s1, s2;
        if (t_start == 0) {
            if (full_blk) {
                // Coalesced 128-bit load of 512 channels * 3 floats = 384 float4s
                const float4* st_blk4 = reinterpret_cast<const float4*>(
                    ssm_state_in + ((size_t)seq * ssm_channels + c0_base) * 3
                );
                sm_buf4[tid] = st_blk4[tid];
                if (tid < 128) sm_buf4[tid + 256] = st_blk4[tid + 256];
                __syncthreads();
                const float* sm_f = reinterpret_cast<const float*>(sm_buf4) + tid * 6;
                s0 = make_float2(sm_f[0], sm_f[3]);
                s1 = make_float2(sm_f[1], sm_f[4]);
                s2 = make_float2(sm_f[2], sm_f[5]);
            } else if (c2 < ch2) {
                const float* st_in = ssm_state_in + ((size_t)seq * ssm_channels + (c2 << 1)) * 3;
                s0 = make_float2(st_in[0], st_in[3]);
                s1 = make_float2(st_in[1], st_in[4]);
                s2 = make_float2(st_in[2], st_in[5]);
            }
        } else if (c2 < ch2) {
            s0 = x_seq2[(size_t)(t_start - 3) * ch2 + c2];
            s1 = x_seq2[(size_t)(t_start - 2) * ch2 + c2];
            s2 = x_seq2[(size_t)(t_start - 1) * ch2 + c2];
        }

        if (c2 < ch2) {
            int t = t_start;
            float2 xt = x_seq2[(size_t)t * ch2 + c2];
            for (; t + 1 < t_end; ++t) {
                float2 xt_next = x_seq2[(size_t)(t + 1) * ch2 + c2];
                float sum0 = s0.x * w0.x + s1.x * w0.y + s2.x * w0.z + xt.x * w0.w;
                float sum1 = s0.y * w1.x + s1.y * w1.y + s2.y * w1.z + xt.y * w1.w;
                y_seq2[(size_t)t * ch2 + c2] = make_float2(fast_silu(sum0), fast_silu(sum1));
                s0 = s1;
                s1 = s2;
                s2 = xt;
                xt = xt_next;
            }
            {
                float sum0 = s0.x * w0.x + s1.x * w0.y + s2.x * w0.z + xt.x * w0.w;
                float sum1 = s0.y * w1.x + s1.y * w1.y + s2.y * w1.z + xt.y * w1.w;
                y_seq2[(size_t)t * ch2 + c2] = make_float2(fast_silu(sum0), fast_silu(sum1));
                s0 = s1;
                s1 = s2;
                s2 = xt;
            }
        }

        if (t_end == ssm_t) {
            if (full_blk) {
                __syncthreads();
                float* sm_f = reinterpret_cast<float*>(sm_buf4) + tid * 6;
                sm_f[0] = s0.x; sm_f[1] = s1.x; sm_f[2] = s2.x;
                sm_f[3] = s0.y; sm_f[4] = s1.y; sm_f[5] = s2.y;
                __syncthreads();
                float4* st_out4 = reinterpret_cast<float4*>(
                    ssm_state_out + ((size_t)seq * ssm_channels + c0_base) * 3
                );
                st_out4[tid] = sm_buf4[tid];
                if (tid < 128) st_out4[tid + 256] = sm_buf4[tid + 256];
            } else if (c2 < ch2) {
                float* st_out = ssm_state_out + ((size_t)seq * ssm_channels + (c2 << 1)) * 3;
                st_out[0] = s0.x; st_out[1] = s1.x; st_out[2] = s2.x;
                st_out[3] = s0.y; st_out[4] = s1.y; st_out[5] = s2.y;
            }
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
        float* sm_sum = reinterpret_cast<float*>(sm_buf4);

        const float4* xr4 = reinterpret_cast<const float4*>(rms_x + (size_t)row * rms_cols);
        const float4* wr4 = reinterpret_cast<const float4*>(rms_w);
        float4* yr4 = reinterpret_cast<float4*>(rms_f32_out + (size_t)row * rms_cols);
        block_q8_1* qr = rms_q8_out + (size_t)row * (rms_cols >> 5);

        const int n4 = rms_cols >> 2;
        float4 xv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 xv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 xv2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float ss = 0.0f;
        if (tid < n4) {
            xv0 = xr4[tid];
            ss += xv0.x * xv0.x + xv0.y * xv0.y + xv0.z * xv0.z + xv0.w * xv0.w;
        }
        if (tid + 256 < n4) {
            xv1 = xr4[tid + 256];
            ss += xv1.x * xv1.x + xv1.y * xv1.y + xv1.z * xv1.z + xv1.w * xv1.w;
        }
        if (tid + 512 < n4) {
            xv2 = xr4[tid + 512];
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

        auto emit_chunk = [&](int idx4, int ib, const float4& xv) {
            if (idx4 >= n4) return;
            float4 wv = wr4[idx4];
            float y0 = xv.x * sc * wv.x;
            float y1 = xv.y * sc * wv.y;
            float y2 = xv.z * sc * wv.z;
            float y3 = xv.w * sc * wv.w;
            yr4[idx4] = make_float4(y0, y1, y2, y3);

            float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 1));

            float d = amax * (1.0f / 127.0f);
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

        emit_chunk(tid, b_base, xv0);
        emit_chunk(tid + 256, b_base + 32, xv1);
        emit_chunk(tid + 512, b_base + 64, xv2);
        return;
    }

    // --- OP 3 (Third): 512-Expert Pre-exp Top-K MoE (branchless uint64 max) ---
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
        float lb_v = -INFINITY;
        int lb_e = 512;
        int lb_i = -1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = vals[i];
            if (v <= -FLT_MAX * 0.5f || (v - max_v) < -88.722839f) {
                v = -FLT_MAX;
            }
            vals[i] = v;
            int e = ((i & 4) << 6) + base0 + (i & 3);
            if (v > lb_v || (v == lb_v && e < lb_e)) {
                lb_v = v;
                lb_e = e;
                lb_i = i;
            }
        }
        uint64_t local_best = (lb_i >= 0) ? pack_topk_key(lb_v, lb_e) : 0ULL;

        uint64_t my_sel = 0ULL;
        for (int k = 0; k < top_k; ++k) {
            uint64_t best = local_best;
            #pragma unroll
            for (int mask = 32; mask > 0; mask >>= 1) {
                uint64_t ob = __shfl_xor_sync(0xffffffffffffffffULL, best, mask);
                best = (ob > best) ? ob : best;
            }
            if (lane == k) my_sel = best;
            if (best == local_best) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i == lb_i) vals[i] = -INFINITY;
                }
                lb_v = -INFINITY;
                lb_e = 512;
                lb_i = -1;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = vals[i];
                    int e = ((i & 4) << 6) + base0 + (i & 3);
                    if (v > lb_v || (v == lb_v && e < lb_e)) {
                        lb_v = v;
                        lb_e = e;
                        lb_i = i;
                    }
                }
                local_best = (lb_i >= 0) ? pack_topk_key(lb_v, lb_e) : 0ULL;
            }
        }

        float my_w = 0.0f;
        int my_e = 0;
        if (lane < top_k) {
            float sv = unpack_topk_val(my_sel);
            my_e = unpack_topk_exp(my_sel);
            my_w = (sv <= -FLT_MAX * 0.5f) ? 0.0f : expf(sv - max_v);
        }
        float wt_sum = my_w;
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            wt_sum += __shfl_xor_sync(0xffffffffffffffffULL, wt_sum, off);
        }
        float norm_inv = (wt_sum > 0.0f) ? (1.0f / wt_sum) : 0.0f;
        if (lane < top_k) {
            ir[lane] = my_e;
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

    // --- OP 5 (Fifth): Softcap F32 (2x float4 = 8 floats/thread, folded branchless tanh) ---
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
            v0.x = fast_softcap_folded(v0.x, sc_neg2_log2e_abs_scale, sc_signed_cap);
            v0.y = fast_softcap_folded(v0.y, sc_neg2_log2e_abs_scale, sc_signed_cap);
            v0.z = fast_softcap_folded(v0.z, sc_neg2_log2e_abs_scale, sc_signed_cap);
            v0.w = fast_softcap_folded(v0.w, sc_neg2_log2e_abs_scale, sc_signed_cap);
            v1.x = fast_softcap_folded(v1.x, sc_neg2_log2e_abs_scale, sc_signed_cap);
            v1.y = fast_softcap_folded(v1.y, sc_neg2_log2e_abs_scale, sc_signed_cap);
            v1.z = fast_softcap_folded(v1.z, sc_neg2_log2e_abs_scale, sc_signed_cap);
            v1.w = fast_softcap_folded(v1.w, sc_neg2_log2e_abs_scale, sc_signed_cap);
            out4[idx0] = v0;
            out4[idx1] = v1;
        } else if (idx0 < n4) {
            float4 v0 = in4[idx0];
            v0.x = fast_softcap_folded(v0.x, sc_neg2_log2e_abs_scale, sc_signed_cap);
            v0.y = fast_softcap_folded(v0.y, sc_neg2_log2e_abs_scale, sc_signed_cap);
            v0.z = fast_softcap_folded(v0.z, sc_neg2_log2e_abs_scale, sc_signed_cap);
            v0.w = fast_softcap_folded(v0.w, sc_neg2_log2e_abs_scale, sc_signed_cap);
            out4[idx0] = v0;
            if (idx1 == n4) {
                int64_t base = n4 << 2;
                for (int64_t j = base; j < sc_n; ++j) {
                    sc_out[j] = fast_softcap_folded(sc_in[j], sc_neg2_log2e_abs_scale, sc_signed_cap);
                }
            }
        } else if (idx0 == n4) {
            int64_t base = n4 << 2;
            for (int64_t j = base; j < sc_n; ++j) {
                sc_out[j] = fast_softcap_folded(sc_in[j], sc_neg2_log2e_abs_scale, sc_signed_cap);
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

        float d = amax * (1.0f / 127.0f);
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
    for (int i = lane32; i < qk_dim; i += 32) { float v = xg[i]; ss += v * v; }
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 16);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 8);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 4);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 2);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 1);
    float sc = rsqrtf(ss / (float)qk_dim + eps);
    for (int i = lane32; i < qk_dim; i += 32) yg[i] = xg[i] * sc * w[i];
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
                best_v = vals[i]; best_e = e;
            }
        }
        #pragma unroll
        for (int mask = 32; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffffffffffULL, best_v, mask);
            int oe   = __shfl_xor_sync(0xffffffffffffffffULL, best_e, mask);
            if (ov > best_v || (ov == best_v && oe < best_e)) { best_v = ov; best_e = oe; }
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
    const float* __restrict__ x, float* __restrict__ dst, float neg2_log2e_abs_scale, float signed_cap, int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = fast_softcap_folded(x[i], neg2_log2e_abs_scale, signed_cap);
}

void launch_norm_topk_ssm_xcore(
    const float* rms_x, const float* rms_w, float* rms_f32_out, void* rms_q8_1_out, int rms_rows, int rms_cols, float rms_eps,
    const float* qk_x, const float* qk_w, float* qk_out, int qk_groups, int qk_dim, float qk_eps,
    const float* router_logits, float* topk_weights, int32_t* topk_ids, int n_tokens, int n_experts, int top_k,
    const float* ssm_x, const float* ssm_state_in, const float* ssm_w, float* ssm_out, float* ssm_state_out, int ssm_channels, int ssm_t, int ssm_seqs,
    const float* sc_in, float* sc_out, float sc_scale, float sc_cap, int64_t sc_n,
    cudaStream_t stream
) {
    float sc_neg2_log2e_abs_scale = -2.8853900817779268f * fabsf(sc_scale);
    float sc_signed_cap = (sc_scale < 0.0f) ? -sc_cap : sc_cap;

    bool can_uber = (rms_rows == 0 || (rms_cols <= 3072 && (rms_cols & 31) == 0))
                 && (qk_groups == 0 || qk_dim == 128)
                 && (n_tokens == 0 || (n_experts == 512 && top_k <= 64))
                 && (ssm_t == 0 || ssm_seqs == 0 || (ssm_channels & 1) == 0);

    if (can_uber) {
        int ssm_gx = 0, ssm_t_tile = 1, b_ssm = 0;
        if (ssm_t > 0 && ssm_seqs > 0) {
            int ch2 = ssm_channels >> 1;
            ssm_gx = (ch2 + 255) >> 8;
            ssm_t_tile = (ssm_t <= 16) ? ssm_t : ((ssm_t >= 512) ? 64 : 32);
            int n_tiles = (ssm_t + ssm_t_tile - 1) / ssm_t_tile;
            b_ssm = ssm_gx * ssm_seqs * n_tiles;
        }
        int b_rms = (rms_rows > 0) ? rms_rows : 0;
        int b_topk = (n_tokens > 0) ? ((n_tokens + 3) >> 2) : 0;
        int qk_g_per_sub = (qk_groups >= 2048) ? 8 : ((qk_groups >= 512) ? 4 : 1);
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
                sc_in, sc_out, sc_neg2_log2e_abs_scale, sc_signed_cap, sc_n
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
            sc_in, sc_out, sc_neg2_log2e_abs_scale, sc_signed_cap, sc_n
        );
    }
}
