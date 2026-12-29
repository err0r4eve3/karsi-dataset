#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

// Exact faithful reproduction of the 5 remaining UNOPTIMIZED Mistral-5 production kernels in llama.cpp:
// 1. norm.cu rms_norm_f32<1024, 1, ..., block_q8_1>: __launch_bounds__(1024, 1) (locks 1 CTA/PEU + 256 idle lanes on 3072!)
// 2. norm.cu rms_norm_f32<32, 1>: __launch_bounds__(32, 1) (0.5 Wave64 per PEU = 1.56% occupancy cliff -> 44.5ms in pp2048!)
// 3. topk-moe.cu topk_moe_cuda<512>: __launch_bounds__(256, 1) + full 512 expf softmax before 12-round warp argmax
// 4. ssm-conv.cu ssm_conv_state<d_conv=4>: strided per-channel time loop across [ssm_channels, ssm_t] + state window update
// 5. softcap.cu softcap_f32: scalar 1-float/thread tanhf(scale * x) * cap (66.8ms in pp2048!)

struct block_q8_1 {
    half2 ds;
    int8_t qs[32];
};

// 1. Trunk RMSNorm (cols=3072) -> F32 + fused Q8_1 output (__launch_bounds__(1024, 1) replica)
static __global__ __launch_bounds__(1024, 1) void baseline_rms_norm_q8_1_1024(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ f32_out, block_q8_1* __restrict__ q8_out,
    int ncols, float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x; // 0..1023
    __shared__ float sm_sum[16];
    __shared__ float sm_scale;

    const float* xr = x + (size_t)row * ncols;
    float* yr = f32_out + (size_t)row * ncols;
    float ss = 0.0f;
    for (int c = tid; c < ncols; c += 1024) {
        float v = xr[c];
        ss += v * v;
    }
    int wave = tid >> 6, lane = tid & 63;
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 32);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 16);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 8);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 4);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 2);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 1);
    if (lane == 0) sm_sum[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 16; ++i) tot += sm_sum[i];
        sm_scale = rsqrtf(tot / (float)ncols + eps);
    }
    __syncthreads();
    float sc = sm_scale;

    for (int c = tid; c < ncols; c += 1024) {
        yr[c] = xr[c] * sc * w[c];
    }
    __syncthreads();

    int nb = ncols >> 5;
    block_q8_1* qr = q8_out + (size_t)row * nb;
    int sub_id = tid >> 5; // 0..31
    int sub_lane = tid & 31;
    for (int ib = sub_id; ib < nb; ib += 32) {
        float v = yr[ib * 32 + sub_lane];
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 1));
        float d = amax / 127.0f;
        int8_t q = (d == 0.0f) ? 0 : (int8_t)__float2int_rn(v / d);
        float s = (float)q * d;
        s += __shfl_xor_sync(0xffffffffffffffffULL, s, 16);
        s += __shfl_xor_sync(0xffffffffffffffffULL, s, 8);
        s += __shfl_xor_sync(0xffffffffffffffffULL, s, 4);
        s += __shfl_xor_sync(0xffffffffffffffffULL, s, 2);
        s += __shfl_xor_sync(0xffffffffffffffffULL, s, 1);
        qr[ib].qs[sub_lane] = q;
        if (sub_lane == 0) qr[ib].ds = __floats2half2_rn(d, s);
    }
}

// 2. QK Head RMSNorm (dim=128) (__launch_bounds__(32, 1) replica!)
static __global__ __launch_bounds__(32, 1) void baseline_qk_rms_norm_32(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    int qk_dim, float eps
) {
    int g = blockIdx.x;
    int tid = threadIdx.x; // 0..31
    const float* xg = x + (size_t)g * qk_dim;
    float* yg = out + (size_t)g * qk_dim;
    float ss = 0.0f;
    for (int i = tid; i < qk_dim; i += 32) {
        float v = xg[i];
        ss += v * v;
    }
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 16);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 8);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 4);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 2);
    ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, 1);
    float sc = rsqrtf(ss / (float)qk_dim + eps);
    for (int i = tid; i < qk_dim; i += 32) {
        yg[i] = xg[i] * sc * w[i];
    }
}

// 3. 512-Expert Top-K MoE Softmax + Normalized Gating (__launch_bounds__(256, 1) replica)
static __global__ __launch_bounds__(256, 1) void baseline_topk_moe_512(
    const float* __restrict__ logits, float* __restrict__ weights, int32_t* __restrict__ ids,
    int n_tokens, int n_experts, int top_k
) {
    int row = blockIdx.x * 4 + threadIdx.y;
    int lane = threadIdx.x; // 0..63
    if (row >= n_tokens) return;

    const float* lr = logits + (size_t)row * n_experts;
    float* wr = weights + (size_t)row * top_k;
    int32_t* ir = ids + (size_t)row * top_k;

    float wt[8];
    float max_v = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = lane + i * 64;
        float v = (e < n_experts) ? lr[e] : -INFINITY;
        if (isnan(v)) v = -FLT_MAX;
        wt[i] = v;
        if (e < n_experts) max_v = fmaxf(max_v, v);
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        max_v = fmaxf(max_v, __shfl_xor_sync(0xffffffffffffffffULL, max_v, off));

    float sum_exp = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = lane + i * 64;
        if (e < n_experts) {
            wt[i] = (wt[i] <= -FLT_MAX * 0.5f) ? 0.0f : expf(wt[i] - max_v);
            sum_exp += wt[i];
        } else {
            wt[i] = -INFINITY;
        }
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        sum_exp += __shfl_xor_sync(0xffffffffffffffffULL, sum_exp, off);
    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = lane + i * 64;
        if (e < n_experts) wt[i] *= inv_sum;
    }

    float sel_w[16];
    float wt_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int best_e = n_experts;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int e = lane + i * 64;
            if (e < n_experts && (wt[i] > best_v || (wt[i] == best_v && e < best_e))) {
                best_v = wt[i];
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
        sel_w[k] = best_v;
        wt_sum += best_v;
        if (lane == 0) ir[k] = best_e;
        if ((best_e & 63) == lane) wt[best_e >> 6] = -INFINITY;
    }
    float norm_inv = (wt_sum > 0.0f) ? (1.0f / wt_sum) : 0.0f;
    if (lane < top_k) wr[lane] = sel_w[lane] * norm_inv;
}

// 4. Causal Depthwise Conv1D (d_conv=4) + SiLU + Recurrent State Window [seqs, channels, 3]
// x layout: [seqs, ssm_t, channels] (token-contiguous per step, matching ggml [C, T, S] column-major!)
// state layout: [seqs, channels, 3]
// w layout: [channels, 4]
static __global__ __launch_bounds__(256) void baseline_ssm_conv_state_d4(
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
        y_seq[(size_t)t * channels] = sum / (1.0f + expf(-sum));
        s0 = s1; s1 = s2; s2 = xt;
    }

    float* st_out = state_out + ((size_t)seq * channels + c) * 3;
    st_out[0] = s0; st_out[1] = s1; st_out[2] = s2;
}

// 5. Scalar softcap_f32 replica
static __global__ __launch_bounds__(256) void baseline_softcap_f32(
    const float* __restrict__ x, float* __restrict__ dst, float scale, float softcap, int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = tanhf(scale * x[i]) * softcap;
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
        baseline_rms_norm_q8_1_1024<<<rms_rows, 1024, 0, stream>>>(
            rms_x, rms_w, rms_f32_out, reinterpret_cast<block_q8_1*>(rms_q8_1_out), rms_cols, rms_eps
        );
    }
    if (qk_groups > 0) {
        baseline_qk_rms_norm_32<<<qk_groups, 32, 0, stream>>>(qk_x, qk_w, qk_out, qk_dim, qk_eps);
    }
    if (n_tokens > 0) {
        baseline_topk_moe_512<<<(n_tokens + 3) / 4, dim3(64, 4), 0, stream>>>(
            router_logits, topk_weights, topk_ids, n_tokens, n_experts, top_k
        );
    }
    if (ssm_t > 0 && ssm_seqs > 0) {
        baseline_ssm_conv_state_d4<<<dim3((ssm_channels + 255) / 256, ssm_seqs), 256, 0, stream>>>(
            ssm_x, ssm_state_in, ssm_w, ssm_out, ssm_state_out, ssm_channels, ssm_t
        );
    }
    if (sc_n > 0) {
        baseline_softcap_f32<<<(unsigned)((sc_n + 255) / 256), 256, 0, stream>>>(
            sc_in, sc_out, sc_scale, sc_cap, sc_n
        );
    }
}
