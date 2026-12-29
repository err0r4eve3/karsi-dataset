#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

struct block_q8_1 {
    half2 ds;
    int8_t qs[32];
};

// ============================================================================
// 1. Trunk RMSNorm -> F32 + fused Q8_1 (in-register quantization, 0 HBM re-read)
// ============================================================================
static __global__ __launch_bounds__(256) void opt_rms_norm_q8_1_3072(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ f32_out, block_q8_1* __restrict__ q8_out,
    int ncols, float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wave = tid >> 6;   // 0..3
    const int lane = tid & 63;
    const int g8 = tid & 7;      // 0..7 within 8-lane Q8_1 block (8 * 4 = 32 floats)
    const int b_base = tid >> 3; // 0..31

    __shared__ float sm_sum[4];

    const float4* xr4 = reinterpret_cast<const float4*>(x + (size_t)row * ncols);
    const float4* wr4 = reinterpret_cast<const float4*>(w);
    float4* yr4 = reinterpret_cast<float4*>(f32_out + (size_t)row * ncols);
    block_q8_1* qr = q8_out + (size_t)row * (ncols >> 5);

    const int n4 = ncols >> 2;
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
    float sc = rsqrtf(tot / (float)ncols + eps);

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
}

static __global__ __launch_bounds__(256) void opt_rms_norm_q8_1_general(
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
        if (g8 == 0) {
            qr[ib].ds = __floats2half2_rn(d, (float)qsum * d);
        }
    }
}

// ============================================================================
// 2. QK Head RMSNorm (dim=128): 8 groups per 256-thread CTA (100% Wave64 util)
// ============================================================================
static __global__ __launch_bounds__(256) void opt_qk_rms_norm_128(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    int qk_groups, float eps
) {
    const int tid = threadIdx.x;
    const int sub_id = tid >> 5;   // 0..7
    const int lane32 = tid & 31;   // 0..31
    const int g = blockIdx.x * 8 + sub_id;
    if (g >= qk_groups) return;

    const float4 wv = reinterpret_cast<const float4*>(w)[lane32];
    const float4 xv = reinterpret_cast<const float4*>(x + (size_t)g * 128)[lane32];
    float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 16);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 8);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 4);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 2);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 1);
    float sc = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float4 yv = make_float4(xv.x * sc * wv.x, xv.y * sc * wv.y, xv.z * sc * wv.z, xv.w * sc * wv.w);
    reinterpret_cast<float4*>(out + (size_t)g * 128)[lane32] = yv;
}

static __global__ __launch_bounds__(256) void opt_qk_rms_norm_generic(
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

// ============================================================================
// 3. 512-Expert Top-K MoE: Pre-exp Top-K + float4 loads + 12 parallel expfs
// ============================================================================
static __global__ __launch_bounds__(256) void opt_topk_moe_512(
    const float* __restrict__ logits, float* __restrict__ weights, int32_t* __restrict__ ids,
    int n_tokens, int n_experts, int top_k
) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x; // 0..63
    if (row >= n_tokens) return;

    const float* lr = logits + (size_t)row * n_experts;
    float* wr = weights + (size_t)row * top_k;
    int32_t* ir = ids + (size_t)row * top_k;

    float vals[8];
    int exps[8];
    float max_v = -INFINITY;

    if (n_experts == 512) {
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        float4 a0 = lr4[lane];
        float4 a1 = lr4[lane + 64];
        vals[0] = a0.x; vals[1] = a0.y; vals[2] = a0.z; vals[3] = a0.w;
        vals[4] = a1.x; vals[5] = a1.y; vals[6] = a1.z; vals[7] = a1.w;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            exps[i]     = (lane << 2) + i;
            exps[i + 4] = 256 + (lane << 2) + i;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = vals[i];
            if (isnan(v)) v = -FLT_MAX;
            vals[i] = v;
            max_v = fmaxf(max_v, v);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int e = lane + i * 64;
            exps[i] = e;
            float v = (e < n_experts) ? lr[e] : -INFINITY;
            if (isnan(v)) v = -FLT_MAX;
            vals[i] = v;
            if (e < n_experts) max_v = fmaxf(max_v, v);
        }
    }

    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        max_v = fmaxf(max_v, __shfl_xor_sync(0xffffffffffffffffULL, max_v, off));
    }

    // Clamp underflowed / -INF / NaN logits to identical sentinel -FLT_MAX
    // so tie-breaking matches post-expf baseline identically.
    float local_best_v = -INFINITY;
    int local_best_e = n_experts;
    int local_best_i = -1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (exps[i] < n_experts) {
            float v = vals[i];
            if (v <= -FLT_MAX * 0.5f || (v - max_v) < -88.722839f) {
                v = -FLT_MAX;
            }
            vals[i] = v;
            if (v > local_best_v || (v == local_best_v && exps[i] < local_best_e)) {
                local_best_v = v;
                local_best_e = exps[i];
                local_best_i = i;
            }
        } else {
            vals[i] = -INFINITY;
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
            if (local_best_i >= 0) vals[local_best_i] = -INFINITY;
            local_best_v = -INFINITY;
            local_best_e = n_experts;
            local_best_i = -1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = vals[i];
                if (v > local_best_v || (v == local_best_v && exps[i] < local_best_e)) {
                    local_best_v = v;
                    local_best_e = exps[i];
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
}

// ============================================================================
// 4. Causal Depthwise Conv1D (d_conv=4) + SiLU + State Window
//    Vectorized float4 across 4 channels + Time-Tiled along blockIdx.z
// ============================================================================
static __device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + exp2f(-x * 1.4426950408889634f));
}

static __global__ __launch_bounds__(256) void opt_ssm_conv_state_d4_vec4(
    const float* __restrict__ x, const float* __restrict__ state_in, const float* __restrict__ w,
    float* __restrict__ out, float* __restrict__ state_out,
    int channels, int n_t, int t_tile
) {
    const int c4 = blockIdx.x * 256 + threadIdx.x;
    const int ch4 = channels >> 2;
    if (c4 >= ch4) return;
    const int seq = blockIdx.y;
    const int t_start = blockIdx.z * t_tile;
    if (t_start >= n_t) return;
    const int t_end = (t_start + t_tile < n_t) ? (t_start + t_tile) : n_t;

    const int c0 = c4 << 2;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4 w0 = w4[c0 + 0];
    const float4 w1 = w4[c0 + 1];
    const float4 w2 = w4[c0 + 2];
    const float4 w3 = w4[c0 + 3];

    const float4* x_seq4 = reinterpret_cast<const float4*>(x + (size_t)seq * n_t * channels);
    float4* y_seq4 = reinterpret_cast<float4*>(out + (size_t)seq * n_t * channels);

    float4 s0, s1, s2;
    if (t_start == 0) {
        const float4* st_in4 = reinterpret_cast<const float4*>(state_in + ((size_t)seq * channels + c0) * 3);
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

    for (int t = t_start; t < t_end; ++t) {
        float4 xt = x_seq4[(size_t)t * ch4 + c4];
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

    if (t_end == n_t) {
        float4* st_out4 = reinterpret_cast<float4*>(state_out + ((size_t)seq * channels + c0) * 3);
        st_out4[0] = make_float4(s0.x, s1.x, s2.x, s0.y);
        st_out4[1] = make_float4(s1.y, s2.y, s0.z, s1.z);
        st_out4[2] = make_float4(s2.z, s0.w, s1.w, s2.w);
    }
}

static __global__ __launch_bounds__(256) void opt_ssm_conv_state_d4_scalar(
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

// ============================================================================
// 5. Vectorized softcap_f32 (float4 + fast exp2f tanh)
// ============================================================================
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

static __global__ __launch_bounds__(256) void opt_softcap_f32_vec4(
    const float* __restrict__ x, float* __restrict__ dst, float scale, float softcap, int64_t n
) {
    const int64_t n4 = n >> 2;
    const int64_t i4 = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i4 < n4) {
        float4 v = reinterpret_cast<const float4*>(x)[i4];
        v.x = fast_tanhf(scale * v.x) * softcap;
        v.y = fast_tanhf(scale * v.y) * softcap;
        v.z = fast_tanhf(scale * v.z) * softcap;
        v.w = fast_tanhf(scale * v.w) * softcap;
        reinterpret_cast<float4*>(dst)[i4] = v;
    } else if (i4 == n4) {
        int64_t base = n4 << 2;
        for (int64_t j = base; j < n; ++j) {
            dst[j] = fast_tanhf(scale * x[j]) * softcap;
        }
    }
}

void launch_norm_topk_ssm_xcore(
    const float* rms_x, const float* rms_w, float* rms_f32_out, void* rms_q8_1_out, int rms_rows, int rms_cols, float rms_eps,
    const float* qk_x, const float* qk_w, float* qk_out, int qk_groups, int qk_dim, float qk_eps,
    const float* router_logits, float* topk_weights, int32_t* topk_ids, int n_tokens, int n_experts, int top_k,
    const float* ssm_x, const float* ssm_state_in, const float* ssm_w, float* ssm_out, float* ssm_state_out, int ssm_channels, int ssm_t, int ssm_seqs,
    const float* sc_in, float* sc_out, float sc_scale, float sc_cap, int64_t sc_n,
    cudaStream_t stream
) {
    if (rms_rows > 0) {
        if (rms_cols <= 3072 && (rms_cols & 31) == 0) {
            opt_rms_norm_q8_1_3072<<<rms_rows, 256, 0, stream>>>(
                rms_x, rms_w, rms_f32_out, reinterpret_cast<block_q8_1*>(rms_q8_1_out), rms_cols, rms_eps
            );
        } else {
            opt_rms_norm_q8_1_general<<<rms_rows, 256, 0, stream>>>(
                rms_x, rms_w, rms_f32_out, reinterpret_cast<block_q8_1*>(rms_q8_1_out), rms_cols, rms_eps
            );
        }
    }
    if (qk_groups > 0) {
        int qk_blocks = (qk_groups + 7) >> 3;
        if (qk_dim == 128) {
            opt_qk_rms_norm_128<<<qk_blocks, 256, 0, stream>>>(qk_x, qk_w, qk_out, qk_groups, qk_eps);
        } else {
            opt_qk_rms_norm_generic<<<qk_blocks, 256, 0, stream>>>(qk_x, qk_w, qk_out, qk_groups, qk_dim, qk_eps);
        }
    }
    if (n_tokens > 0) {
        opt_topk_moe_512<<<(n_tokens + 3) >> 2, dim3(64, 4), 0, stream>>>(
            router_logits, topk_weights, topk_ids, n_tokens, n_experts, top_k
        );
    }
    if (ssm_t > 0 && ssm_seqs > 0) {
        if ((ssm_channels & 3) == 0) {
            int ch4 = ssm_channels >> 2;
            int t_tile = (ssm_t <= 16) ? ssm_t : ((ssm_t >= 256) ? 32 : 16);
            int n_tiles = (ssm_t + t_tile - 1) / t_tile;
            dim3 grid((ch4 + 255) >> 8, ssm_seqs, n_tiles);
            opt_ssm_conv_state_d4_vec4<<<grid, 256, 0, stream>>>(
                ssm_x, ssm_state_in, ssm_w, ssm_out, ssm_state_out, ssm_channels, ssm_t, t_tile
            );
        } else {
            opt_ssm_conv_state_d4_scalar<<<dim3((ssm_channels + 255) >> 8, ssm_seqs), 256, 0, stream>>>(
                ssm_x, ssm_state_in, ssm_w, ssm_out, ssm_state_out, ssm_channels, ssm_t
            );
        }
    }
    if (sc_n > 0) {
        int64_t n4 = (sc_n >> 2) + ((sc_n & 3) ? 1 : 0);
        opt_softcap_f32_vec4<<<(unsigned)((n4 + 255) >> 8), 256, 0, stream>>>(
            sc_in, sc_out, sc_scale, sc_cap, sc_n
        );
    }
}
