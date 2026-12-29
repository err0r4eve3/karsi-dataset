#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

struct block_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};

struct block_q8_1 {
    half2 ds;
    int8_t qs[32];
};

__device__ __constant__ int8_t d_mxfp4_vals[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static __device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x == 0) ? 0x00400000u : ((uint32_t)x << 23);
    return __uint_as_float(bits) * 0.5f;
}

static __device__ __forceinline__ float w64_reduce_half(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __global__ void quantize_q8_1_baseline(const float* __restrict__ x, block_q8_1* __restrict__ y, int total_blocks) {
    int bid = blockIdx.x * blockDim.y + threadIdx.y;
    int tid = threadIdx.x; // 0..31
    if (bid >= total_blocks) return;
    float v = x[(size_t)bid * 32 + tid];
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float d = amax / 127.0f;
    int8_t q = (d == 0.0f) ? 0 : (int8_t)__float2int_rn(v / d);
    float s = (float)q * d;
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    y[bid].qs[tid] = q;
    if (tid == 0) y[bid].ds = __floats2half2_rn(d, s);
}

// Baseline <8 token path: per-(token, slot) CTA launch (no cross-token expert grouping)
static __global__ void baseline_mmvq_mxfp4_ids_kernel(
    const block_mxfp4* __restrict__ vx,
    const block_q8_1* __restrict__ vy,
    const int32_t* __restrict__ ids,
    float* __restrict__ dst,
    int K, int N, int top_k, int n_in_ch, int n_experts
) {
    int slot = blockIdx.y;
    int tok = blockIdx.z;
    int wave = threadIdx.y; // 0..1
    int lane = threadIdx.x; // 0..63
    int row = (blockIdx.x * 2 + wave) * 2;
    int32_t eid = ids[tok * top_k + slot];
    if (eid < 0 || eid >= n_experts) {
        if (lane < 2 && row + lane < N) {
            dst[((size_t)tok * top_k + slot) * N + row + lane] = 0.0f;
        }
        return;
    }
    int nb = K / 32;
    int in_ch = slot % n_in_ch;
    const block_q8_1* y_row = vy + ((size_t)tok * n_in_ch + in_ch) * nb;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int ib = lane; ib < nb; ib += 64) {
        float yd = __low2float(y_row[ib].ds);
        for (int r = 0; r < 2; ++r) {
            int rr = row + r;
            if (rr >= N) continue;
            const block_mxfp4& bx = vx[((size_t)eid * N + rr) * nb + ib];
            float d = e8m0_to_fp32_half(bx.e) * yd;
            int isum = 0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint8_t q = bx.qs[j];
                isum += (int)d_mxfp4_vals[q & 0x0f] * (int)y_row[ib].qs[j];
                isum += (int)d_mxfp4_vals[q >> 4]   * (int)y_row[ib].qs[j + 16];
            }
            if (r == 0) sum0 += d * (float)isum;
            else        sum1 += d * (float)isum;
        }
    }
    __shared__ float sm[2][2][2];
    float v0 = w64_reduce_half(sum0);
    float v1 = w64_reduce_half(sum1);
    if (lane == 0)  { sm[wave][0][0] = v0; sm[wave][1][0] = v1; }
    if (lane == 32) { sm[wave][0][1] = v0; sm[wave][1][1] = v1; }
    __syncthreads();
    if (lane < 2 && row + lane < N) {
        dst[((size_t)tok * top_k + slot) * N + row + lane] = sm[wave][lane][0] + sm[wave][lane][1];
    }
}

// Exact baseline mm.cu byte-by-byte MXFP4 -> FP16 dequantizer (reproducing the pp8/pp2048 dequant bottleneck)
static __global__ void baseline_dequantize_mxfp4_f16(
    const block_mxfp4* __restrict__ src0,
    half* __restrict__ dst_f16,
    int64_t total_blocks
) {
    int64_t ib = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= total_blocks) return;
    const block_mxfp4 bx = src0[ib];
    float d = e8m0_to_fp32_half(bx.e);
    half* out = dst_f16 + ib * 32;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint8_t q = bx.qs[j];
        out[j]      = __float2half(d * (float)d_mxfp4_vals[q & 0x0f]);
        out[j + 16] = __float2half(d * (float)d_mxfp4_vals[q >> 4]);
    }
}

static __global__ void baseline_f16_moe_matvec(
    const half* __restrict__ w_f16,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ ids,
    float* __restrict__ dst,
    int K, int N, int top_k, int n_in_ch, int n_experts
) {
    int slot = blockIdx.y;
    int tok = blockIdx.z;
    int wave = threadIdx.y; // 0..3
    int lane = threadIdx.x; // 0..63
    int row = blockIdx.x * 4 + wave;
    if (row >= N) return;
    int32_t eid = ids[tok * top_k + slot];
    if (eid < 0 || eid >= n_experts) {
        if (lane == 0) dst[((size_t)tok * top_k + slot) * N + row] = 0.0f;
        return;
    }
    const half2* wr = reinterpret_cast<const half2*>(w_f16 + ((size_t)eid * N + row) * K);
    const float2* xr = reinterpret_cast<const float2*>(x_f32 + ((size_t)tok * n_in_ch + (slot % n_in_ch)) * K);
    float acc = 0.0f;
    for (int k2 = lane; k2 < K / 2; k2 += 64) {
        float2 wf = __half22float2(wr[k2]);
        float2 xf = xr[k2];
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
    }
    __shared__ float sm[4][2];
    float v = w64_reduce_half(acc);
    if (lane == 0) sm[wave][0] = v;
    if (lane == 32) sm[wave][1] = v;
    __syncthreads();
    if (lane == 0) {
        dst[((size_t)tok * top_k + slot) * N + row] = sm[wave][0] + sm[wave][1];
    }
}

void launch_mxfp4_moe_xcore(
    const void* vx_mxfp4,
    const float* x_f32,
    const int32_t* expert_ids,
    float* dst_f32,
    void* workspace,
    size_t workspace_bytes,
    int K, int N, int n_tokens, int top_k, int n_in_ch, int n_experts,
    cudaStream_t stream
) {
    int nb = K / 32;
    if (n_tokens <= 6) {
        int total_q_blocks = n_tokens * n_in_ch * nb;
        block_q8_1* y_q8 = reinterpret_cast<block_q8_1*>(workspace);
        quantize_q8_1_baseline<<<(total_q_blocks + 3) / 4, dim3(32, 4), 0, stream>>>(x_f32, y_q8, total_q_blocks);
        dim3 grid((N + 3) / 4, top_k, n_tokens);
        baseline_mmvq_mxfp4_ids_kernel<<<grid, dim3(64, 2), 0, stream>>>(
            reinterpret_cast<const block_mxfp4*>(vx_mxfp4), y_q8, expert_ids, dst_f32,
            K, N, top_k, n_in_ch, n_experts
        );
    } else {
        int64_t total_w_elems = (int64_t)n_experts * N * K;
        size_t need_bytes = (size_t)total_w_elems * sizeof(half);
        if (need_bytes <= workspace_bytes) {
            half* w_f16 = reinterpret_cast<half*>(workspace);
            int64_t total_blocks = total_w_elems / 32;
            baseline_dequantize_mxfp4_f16<<<(unsigned)((total_blocks + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const block_mxfp4*>(vx_mxfp4), w_f16, total_blocks
            );
            dim3 grid((N + 3) / 4, top_k, n_tokens);
            baseline_f16_moe_matvec<<<grid, dim3(64, 4), 0, stream>>>(
                w_f16, x_f32, expert_ids, dst_f32, K, N, top_k, n_in_ch, n_experts
            );
        } else {
            int total_q_blocks = n_tokens * n_in_ch * nb;
            block_q8_1* y_q8 = reinterpret_cast<block_q8_1*>(workspace);
            quantize_q8_1_baseline<<<(total_q_blocks + 3) / 4, dim3(32, 4), 0, stream>>>(x_f32, y_q8, total_q_blocks);
            dim3 grid((N + 3) / 4, top_k, n_tokens);
            baseline_mmvq_mxfp4_ids_kernel<<<grid, dim3(64, 2), 0, stream>>>(
                reinterpret_cast<const block_mxfp4*>(vx_mxfp4), y_q8, expert_ids, dst_f32,
                K, N, top_k, n_in_ch, n_experts
            );
        }
    }
}
