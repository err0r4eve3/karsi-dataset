// Step 7: Replace heavy FP64 exp() + 6-round double shuffle with IEEE expf() +
// 3-round (off=4,2,1) top_k=8 butterfly sum + unrolled top_k=8 fast path + 4-warp packing for n_tok > 32.
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

__device__ __forceinline__ float wave64_sum8_f32(float v) {
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
    return v;
}

__device__ __forceinline__ double wave64_sum_f64(double v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        int hi = __shfl_xor_sync(0xffffffffffffffffULL, __double2hiint(v), off);
        int lo = __shfl_xor_sync(0xffffffffffffffffULL, __double2loint(v), off);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

template <int TOP_K_FIXED>
__device__ __forceinline__ void moe_topk_wave64_row_d256(
    const float* __restrict__ logits,
    float* __restrict__ out_dense,
    int t, int lane, int top_k_arg
) {
    const int top_k = (TOP_K_FIXED > 0) ? TOP_K_FIXED : top_k_arg;
    const float4* row4 = reinterpret_cast<const float4*>(logits + (size_t)t * 256);
    float4 reg_v = row4[lane];
    float v0 = reg_v.x;
    float v1 = reg_v.y;
    float v2 = reg_v.z;
    float v3 = reg_v.w;

    float my_top_val = -INFINITY;
    int my_top_idx = 0;

    if (TOP_K_FIXED == 8) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = v0;
            int sub = 0;
            if (v1 > bv) { bv = v1; sub = 1; }
            if (v2 > bv) { bv = v2; sub = 2; }
            if (v3 > bv) { bv = v3; sub = 3; }
            int bi = (lane << 2) | sub;

            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffffffffffULL, bv, off);
                int oi = __shfl_xor_sync(0xffffffffffffffffULL, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }

            if (lane == k) {
                my_top_val = bv;
                my_top_idx = bi;
            }

            if ((bi >> 2) == lane) {
                int ws = bi & 3;
                if (ws == 0) v0 = -INFINITY;
                else if (ws == 1) v1 = -INFINITY;
                else if (ws == 2) v2 = -INFINITY;
                else v3 = -INFINITY;
            }
        }
        float max_val = __shfl_sync(0xffffffffffffffffULL, my_top_val, 0);
        float ev = (lane < 8) ? expf(my_top_val - max_val) : 0.0f;
        float sum_k = wave64_sum8_f32(ev);
        float my_prob = (lane < 8) ? (ev / sum_k) : 0.0f;

        float4 out_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int widx = __shfl_sync(0xffffffffffffffffULL, my_top_idx, k);
            float wprob = __shfl_sync(0xffffffffffffffffULL, my_prob, k);
            if ((widx >> 2) == lane) {
                int ws = widx & 3;
                if (ws == 0) out_val.x = wprob;
                else if (ws == 1) out_val.y = wprob;
                else if (ws == 2) out_val.z = wprob;
                else out_val.w = wprob;
            }
        }
        float4* out4 = reinterpret_cast<float4*>(out_dense + (size_t)t * 256);
        out4[lane] = out_val;
    } else {
        for (int k = 0; k < top_k; ++k) {
            float bv = v0;
            int sub = 0;
            if (v1 > bv) { bv = v1; sub = 1; }
            if (v2 > bv) { bv = v2; sub = 2; }
            if (v3 > bv) { bv = v3; sub = 3; }
            int bi = (lane << 2) | sub;

            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffffffffffULL, bv, off);
                int oi = __shfl_xor_sync(0xffffffffffffffffULL, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }

            if (lane == k) {
                my_top_val = bv;
                my_top_idx = bi;
            }

            if ((bi >> 2) == lane) {
                int ws = bi & 3;
                if (ws == 0) v0 = -INFINITY;
                else if (ws == 1) v1 = -INFINITY;
                else if (ws == 2) v2 = -INFINITY;
                else v3 = -INFINITY;
            }
        }
        float max_val = __shfl_sync(0xffffffffffffffffULL, my_top_val, 0);
        double ev = (lane < top_k) ? exp((double)my_top_val - (double)max_val) : 0.0;
        double sum_k = wave64_sum_f64(ev);
        float my_prob = (lane < top_k) ? (float)(ev / sum_k) : 0.0f;

        float4 out_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < top_k; ++k) {
            int widx = __shfl_sync(0xffffffffffffffffULL, my_top_idx, k);
            float wprob = __shfl_sync(0xffffffffffffffffULL, my_prob, k);
            if ((widx >> 2) == lane) {
                int ws = widx & 3;
                if (ws == 0) out_val.x = wprob;
                else if (ws == 1) out_val.y = wprob;
                else if (ws == 2) out_val.z = wprob;
                else out_val.w = wprob;
            }
        }
        float4* out4 = reinterpret_cast<float4*>(out_dense + (size_t)t * 256);
        out4[lane] = out_val;
    }
}

template <int TOP_K_FIXED>
__global__ __launch_bounds__(64) void moe_topk_wave64_d256_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_dense,
    int n_tok, int top_k
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    moe_topk_wave64_row_d256<TOP_K_FIXED>(logits, out_dense, t, threadIdx.x, top_k);
}

template <int TOP_K_FIXED>
__global__ __launch_bounds__(256) void moe_topk_wave64_pack4_d256_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_dense,
    int n_tok, int top_k
) {
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int t = blockIdx.x * 4 + wid;
    if (t >= n_tok) return;
    moe_topk_wave64_row_d256<TOP_K_FIXED>(logits, out_dense, t, lane, top_k);
}

__global__ void moe_topk_preexp_smem_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_dense,
    int n_tok, int E, int top_k
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)t * E;
    float* o_row = out_dense + (size_t)t * E;

    extern __shared__ float smem_dyn[];
    float* s_logits = smem_dyn;

    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    __shared__ float s_top_val[32];
    __shared__ int s_top_idx[32];

    for (int e = tid; e < E; e += blockDim.x) {
        o_row[e] = 0.0f;
        s_logits[e] = row[e];
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float bv = -INFINITY;
        int bi = E;
        for (int e = tid; e < E; e += blockDim.x) {
            float v = s_logits[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
        s_val[tid] = bv;
        s_idx[tid] = bi;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                float ov = s_val[tid + s];
                int oi = s_idx[tid + s];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int win_idx = s_idx[0];
            s_top_val[k] = s_val[0];
            s_top_idx[k] = win_idx;
            s_logits[win_idx] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0) {
        double m = (double)s_top_val[0];
        double sum_k = 0.0;
        for (int k = 0; k < top_k; ++k) {
            sum_k += exp((double)s_top_val[k] - m);
        }
        double inv_k = 1.0 / sum_k;
        for (int k = 0; k < top_k; ++k) {
            o_row[s_top_idx[k]] = (float)(exp((double)s_top_val[k] - m) * inv_k);
        }
    }
}

__global__ void row_softmax_fallback_kernel(const float* logits, float* probs, float* out_dense, int n_tok, int E) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)t * E;
    float* p_row = probs + (size_t)t * E;
    float* o_row = out_dense + (size_t)t * E;
    for (int e = tid; e < E; e += blockDim.x) o_row[e] = 0.0f;
    __shared__ float smem[256];
    float m = -1e30f;
    for (int e = tid; e < E; e += blockDim.x) m = fmaxf(m, row[e]);
    smem[tid] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    float row_max = smem[0];
    float sum_e = 0.0f;
    for (int e = tid; e < E; e += blockDim.x) {
        float ev = expf(row[e] - row_max);
        p_row[e] = ev;
        sum_e += ev;
    }
    smem[tid] = sum_e;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = 1.0f / smem[0];
    for (int e = tid; e < E; e += blockDim.x) p_row[e] *= inv;
}

__global__ void topk_select_fallback_kernel(float* probs, float* out_dense, int n_tok, int E, int top_k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok) return;
    float* p_row = probs + (size_t)t * E;
    float* o_row = out_dense + (size_t)t * E;
    double sum_k = 0.0;
    for (int k = 0; k < top_k; ++k) {
        int bi = 0;
        float bv = -1.0f;
        for (int e = 0; e < E; ++e) {
            if (p_row[e] > bv) { bv = p_row[e]; bi = e; }
        }
        o_row[bi] = bv;
        p_row[bi] = -2.0f;
        sum_k += (double)bv;
    }
    double inv = 1.0 / sum_k;
    for (int e = 0; e < E; ++e) {
        float v = o_row[e];
        if (v != 0.0f) o_row[e] = (float)((double)v * inv);
    }
}

void launch_moe_topk_gating_softmax(
    const float* logits, float* workspace, float* out_dense,
    int n_tok, int E, int top_k, cudaStream_t stream
) {
    if (n_tok <= 0 || E <= 0) return;
    bool aligned = (((uintptr_t)logits | (uintptr_t)out_dense) & 15) == 0;
    if (aligned && E == 256 && top_k == 8) {
        if (n_tok <= 32) {
            moe_topk_wave64_d256_kernel<8><<<n_tok, 64, 0, stream>>>(logits, out_dense, n_tok, 8);
        } else {
            moe_topk_wave64_pack4_d256_kernel<8><<<(n_tok + 3) / 4, 256, 0, stream>>>(logits, out_dense, n_tok, 8);
        }
    } else if (aligned && E == 256 && top_k <= 32) {
        if (n_tok <= 32) {
            moe_topk_wave64_d256_kernel<0><<<n_tok, 64, 0, stream>>>(logits, out_dense, n_tok, top_k);
        } else {
            moe_topk_wave64_pack4_d256_kernel<0><<<(n_tok + 3) / 4, 256, 0, stream>>>(logits, out_dense, n_tok, top_k);
        }
    } else if (E <= 2048 && top_k <= 32) {
        size_t smem_bytes = (size_t)E * sizeof(float);
        moe_topk_preexp_smem_kernel<<<n_tok, 256, smem_bytes, stream>>>(
            logits, out_dense, n_tok, E, top_k
        );
    } else {
        row_softmax_fallback_kernel<<<n_tok, 256, 0, stream>>>(logits, workspace, out_dense, n_tok, E);
        topk_select_fallback_kernel<<<(n_tok + 63) / 64, 64, 0, stream>>>(workspace, out_dense, n_tok, E, top_k);
    }
}
