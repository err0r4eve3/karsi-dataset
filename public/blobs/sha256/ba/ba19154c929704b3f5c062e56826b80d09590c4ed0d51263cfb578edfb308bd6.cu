#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Exact faithful baseline reproducing NemoChonk build_gdp:
// 1. L2-norm q [128, 24, T*S] and k [128, 24, 3, T*S]
// 2. Pad q (1->3 steps), g (1->3 steps), v (64->128 cols) into workspace (3x pad_f32!)
// 3. Sequential gated_delta_net_cuda<float, 128> across 3*T steps on full [128, 128, 24, S] state
// 4. 2D strided slice (cudaMemcpy2DAsync!) of every 3rd step cols 0..63 into out_f32 [1536, T*S]

static __global__ void baseline_l2_and_pad_q(
    const float* __restrict__ mixed, float* __restrict__ q_pad, int total_tok, float eps
) {
    int h = blockIdx.x; // 0..23
    int ts = blockIdx.y; // 0..T*S-1
    int tid = threadIdx.x; // 0..127
    const float* src = mixed + (size_t)ts * 16896 + h * 128;
    float v = src[tid];
    __shared__ float sm[128];
    sm[tid] = v * v;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(sm[0] + eps);
    // Step 0 & 1 are zero-padded; step 2 holds normalized q
    float* dst = q_pad + ((size_t)ts * 3) * (24 * 128);
    dst[0 * (24 * 128) + h * 128 + tid] = 0.0f;
    dst[1 * (24 * 128) + h * 128 + tid] = 0.0f;
    dst[2 * (24 * 128) + h * 128 + tid] = v * inv;
}

static __global__ void baseline_l2_k(
    const float* __restrict__ mixed, float* __restrict__ k_out, int total_tok, float eps
) {
    int h = blockIdx.x; // 0..23
    int step = blockIdx.y; // 0..2
    int ts = blockIdx.z;
    int tid = threadIdx.x; // 0..127
    const float* src = mixed + (size_t)ts * 16896 + 3072 + (step * 24 + h) * 128;
    float v = src[tid];
    __shared__ float sm[128];
    sm[tid] = v * v;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(sm[0] + eps);
    k_out[((size_t)ts * 3 + step) * (24 * 128) + h * 128 + tid] = v * inv;
}

static __global__ void baseline_pad_v_and_g(
    const float* __restrict__ mixed, const float* __restrict__ g_in,
    float* __restrict__ v_pad, float* __restrict__ g_pad, int total_tok
) {
    int h = blockIdx.x; // 0..23
    int step = blockIdx.y; // 0..2
    int ts = blockIdx.z;
    int tid = threadIdx.x; // 0..127
    const float* vsrc = mixed + (size_t)ts * 16896 + 12288 + (step * 24 + h) * 64;
    v_pad[((size_t)ts * 3 + step) * (24 * 128) + h * 128 + tid] = (tid < 64) ? vsrc[tid] : 0.0f;
    if (tid == 0) {
        g_pad[((size_t)ts * 3 + step) * 24 + h] = (step == 0) ? g_in[(size_t)ts * 24 + h] : 0.0f;
    }
}

static __global__ void baseline_gdn_128_seq_kernel(
    const float* __restrict__ q_pad,
    const float* __restrict__ k_out,
    const float* __restrict__ v_pad,
    const float* __restrict__ g_pad,
    const float* __restrict__ beta_in,
    const float* __restrict__ state_in,
    float* __restrict__ dst_pad,
    float* __restrict__ state_out,
    int T3, int S, float scale
) {
    int h = blockIdx.x; // 0..23
    int seq = blockIdx.y; // 0..S-1
    int col = blockIdx.z * 4 + (threadIdx.x / 16); // 0..127 (4 cols per 64-thread block, 16 lanes/col)
    int lane_c = threadIdx.x % 16; // 0..15

    size_t st_base = ((size_t)seq * 24 + h) * (128 * 128) + col * 128;
    float s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) s_reg[r] = state_in[st_base + r * 16 + lane_c];

    for (int t = 0; t < T3; ++t) {
        size_t step_idx = (size_t)seq * T3 + t;
        const float* qt = q_pad + (step_idx * 24 + h) * 128;
        const float* kt = k_out + (step_idx * 24 + h) * 128;
        float v_col = v_pad[(step_idx * 24 + h) * 128 + col];
        float g_val = expf(g_pad[step_idx * 24 + h]);
        float b_val = beta_in[step_idx * 24 + h];

        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) kv += s_reg[r] * kt[r * 16 + lane_c];
        kv += __shfl_xor_sync(0xffffffffu, kv, 8);
        kv += __shfl_xor_sync(0xffffffffu, kv, 4);
        kv += __shfl_xor_sync(0xffffffffu, kv, 2);
        kv += __shfl_xor_sync(0xffffffffu, kv, 1);

        float delta = (v_col - g_val * kv) * b_val;
        float attn = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r] = g_val * s_reg[r] + kt[r * 16 + lane_c] * delta;
            attn += s_reg[r] * qt[r * 16 + lane_c];
        }
        attn += __shfl_xor_sync(0xffffffffu, attn, 8);
        attn += __shfl_xor_sync(0xffffffffu, attn, 4);
        attn += __shfl_xor_sync(0xffffffffu, attn, 2);
        attn += __shfl_xor_sync(0xffffffffu, attn, 1);
        if (lane_c == 0) {
            dst_pad[(step_idx * 24 + h) * 128 + col] = attn * scale;
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) state_out[st_base + r * 16 + lane_c] = s_reg[r];
}

void launch_gdn_householder_xcore(
    const float* mixed,
    const float* g_in,
    const float* beta_in,
    const float* state_in,
    float* out_f32,
    float* state_out,
    void* workspace,
    size_t workspace_bytes,
    int T, int S, float eps,
    cudaStream_t stream
) {
    (void)workspace_bytes;
    int total_tok = T * S;
    int T3 = T * 3;
    size_t pad_vec = (size_t)total_tok * 3 * 24 * 128;
    float* q_pad = reinterpret_cast<float*>(workspace);
    float* k_out = q_pad + pad_vec;
    float* v_pad = k_out + pad_vec;
    float* dst_pad = v_pad + pad_vec;
    float* g_pad = dst_pad + pad_vec;

    baseline_l2_and_pad_q<<<dim3(24, total_tok), 128, 0, stream>>>(mixed, q_pad, total_tok, eps);
    baseline_l2_k<<<dim3(24, 3, total_tok), 128, 0, stream>>>(mixed, k_out, total_tok, eps);
    baseline_pad_v_and_g<<<dim3(24, 3, total_tok), 128, 0, stream>>>(mixed, g_in, v_pad, g_pad, total_tok);
    baseline_gdn_128_seq_kernel<<<dim3(24, S, 32), 64, 0, stream>>>(
        q_pad, k_out, v_pad, g_pad, beta_in, state_in, dst_pad, state_out, T3, S, 1.0f / sqrtf(128.0f)
    );
    // Exact 2D strided D2D copy slice (first 64 floats of each head on step 2 of each triplet!)
    for (int ts = 0; ts < total_tok; ++ts) {
        const float* src_step2 = dst_pad + ((size_t)ts * 3 + 2) * (24 * 128);
        cudaMemcpy2DAsync(
            out_f32 + (size_t)ts * (24 * 64), 64 * sizeof(float),
            src_step2, 128 * sizeof(float),
            64 * sizeof(float), 24,
            cudaMemcpyDeviceToDevice, stream
        );
    }
}
