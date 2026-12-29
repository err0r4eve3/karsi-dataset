#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

static constexpr unsigned long long FULL_MASK_64 = 0xffffffffffffffffULL;
static constexpr int WARP_SZ = 64;

__device__ __forceinline__ float warp64_reduce_sum(float v) {
    v += __shfl_xor_sync(FULL_MASK_64, v, 32);
    v += __shfl_xor_sync(FULL_MASK_64, v, 16);
    v += __shfl_xor_sync(FULL_MASK_64, v, 8);
    v += __shfl_xor_sync(FULL_MASK_64, v, 4);
    v += __shfl_xor_sync(FULL_MASK_64, v, 2);
    v += __shfl_xor_sync(FULL_MASK_64, v, 1);
    return v;
}

/*
 * One block handles one (batch, query-head) pair.
 * NWARPS independent wave64 warps each process strided tokens with a local
 * online softmax state.  Each warp keeps its weighted latent accumulator
 * distributed across its 64 lanes.  At the end, warp states are merged once
 * through shared memory.
 *
 * NVEC = number of float4 latent chunks per lane, so D_lat <= NVEC*64*4.
 */
template <int NWARPS, int NVEC>
__global__ void mla_paged_decode_fused_kernel(
    const float* __restrict__ q,
    const float* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ seq_lens,
    float* __restrict__ out,
    int B, int H_q, int D_lat, int D_qk, int page_size, int max_blocks,
    float sm_scale
) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    if (b >= B || h >= H_q) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int sl = seq_lens[b];

    const float* qh = q + ((size_t)b * H_q + h) * (size_t)D_qk;
    const float4* q4 = reinterpret_cast<const float4*>(qh);
    const int n4 = D_qk >> 2;

    float4 acc[NVEC];
    #pragma unroll
    for (int k = 0; k < NVEC; ++k) {
        acc[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m = -1e30f;
    float l = 0.0f;

    for (int t = warp_id; t < sl; t += NWARPS) {
        const int page = t / page_size;
        const int off = t - page * page_size;
        const int phys = block_table[b * max_blocks + page];
        const float* kv = kv_cache + ((size_t)phys * page_size + off) * (size_t)D_qk;
        const float4* kv4 = reinterpret_cast<const float4*>(kv);

        float dot = 0.0f;
        float4 lat[NVEC];

        int i = lane;
        // First NVEC chunks correspond exactly to the latent-dimension chunks
        // owned by this lane. Retain them to avoid reloading KV for the value
        // accumulation below.
        #pragma unroll
        for (int k = 0; k < NVEC; ++k) {
            lat[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < n4) {
                float4 kvv = kv4[i];
                float4 qv = q4[i];
                dot += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
                lat[k] = kvv;
            }
            i += WARP_SZ;
        }
        // Rope / remaining chunks contribute only to the QK dot product.
        for (; i < n4; i += WARP_SZ) {
            float4 kvv = kv4[i];
            float4 qv = q4[i];
            dot += qv.x * kvv.x + qv.y * kvv.y + qv.z * kvv.z + qv.w * kvv.w;
        }

        dot = warp64_reduce_sum(dot);

        float alpha = 0.0f;
        float beta = 0.0f;
        if (lane == 0) {
            float score = dot * sm_scale;
            float new_m = fmaxf(m, score);
            alpha = expf(m - new_m);
            beta = expf(score - new_m);
            l = l * alpha + beta;
            m = new_m;
        }
        alpha = __shfl_sync(FULL_MASK_64, alpha, 0);
        beta  = __shfl_sync(FULL_MASK_64, beta, 0);

        #pragma unroll
        for (int k = 0; k < NVEC; ++k) {
            const int base = (k * WARP_SZ + lane) * 4;
            if (base < D_lat) {
                float4 kvv = lat[k];
                acc[k].x = acc[k].x * alpha + beta * kvv.x;
                acc[k].y = acc[k].y * alpha + beta * kvv.y;
                acc[k].z = acc[k].z * alpha + beta * kvv.z;
                acc[k].w = acc[k].w * alpha + beta * kvv.w;
            }
        }
    }

    extern __shared__ float smem[];
    constexpr int META = ((3 * NWARPS + 1 + 3) / 4) * 4;
    float* sm_m   = smem;
    float* sm_l   = smem + NWARPS;
    float* sm_w   = smem + 2 * NWARPS;
    float* sm_gl  = smem + 3 * NWARPS;
    float* sm_acc = smem + META;

    if (lane == 0) {
        sm_m[warp_id] = m;
        sm_l[warp_id] = l;
    }

    #pragma unroll
    for (int k = 0; k < NVEC; ++k) {
        const int base = (k * WARP_SZ + lane) * 4;
        if (base < D_lat) {
            float* dst = sm_acc + warp_id * D_lat + base;
            dst[0] = acc[k].x;
            dst[1] = acc[k].y;
            dst[2] = acc[k].z;
            dst[3] = acc[k].w;
        }
    }

    __syncthreads();

    if (tid == 0) {
        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            gm = fmaxf(gm, sm_m[w]);
        }
        float gl = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            float sc = expf(sm_m[w] - gm);
            sm_w[w] = sc;
            gl += sm_l[w] * sc;
        }
        sm_gl[0] = gl;
    }

    __syncthreads();

    const float gl = sm_gl[0];
    const size_t out_base = ((size_t)b * H_q + h) * (size_t)D_lat;

    if (gl > 0.0f) {
        for (int d = tid; d < D_lat; d += blockDim.x) {
            float val = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                val += sm_acc[w * D_lat + d] * sm_w[w];
            }
            out[out_base + d] = val / gl;
        }
    } else {
        for (int d = tid; d < D_lat; d += blockDim.x) {
            out[out_base + d] = 0.0f;
        }
    }
}

__global__ void mla_paged_decode_naive_kernel(
    const float* q, const float* kv_cache, const int* block_table, const int* seq_lens,
    float* out, int B, int H_q, int D_lat, int D_rope, int page_size, int max_blocks, float sm_scale
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    if (b >= B || h >= H_q) return;
    int tid = threadIdx.x;
    int D_qk = D_lat + D_rope;
    const float* qh = q + ((size_t)b * H_q + h) * D_qk;
    int sl = seq_lens[b];

    __shared__ float smem[256];
    float row_max = -1e30f;
    for (int t = 0; t < sl; ++t) {
        int phys = block_table[b * max_blocks + (t / page_size)];
        int off = t % page_size;
        const float* kv = kv_cache + ((size_t)phys * page_size + off) * D_qk;
        float part = 0.0f;
        for (int d = tid; d < D_qk; d += blockDim.x) part += qh[d] * kv[d];
        smem[tid] = part;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            __syncthreads();
        }
        float score = smem[0] * sm_scale;
        if (score > row_max) row_max = score;
        __syncthreads();
    }

    float acc = 0.0f;
    float sum_exp = 0.0f;
    for (int t = 0; t < sl; ++t) {
        int phys = block_table[b * max_blocks + (t / page_size)];
        int off = t % page_size;
        const float* kv = kv_cache + ((size_t)phys * page_size + off) * D_qk;
        float part = 0.0f;
        for (int d = tid; d < D_qk; d += blockDim.x) part += qh[d] * kv[d];
        smem[tid] = part;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            __syncthreads();
        }
        float p = expf(smem[0] * sm_scale - row_max);
        sum_exp += p;
        if (tid < D_lat) acc += p * kv[tid];
        __syncthreads();
    }
    if (tid < D_lat) {
        out[((size_t)b * H_q + h) * D_lat + tid] = acc / sum_exp;
    }
}

void launch_mla_paged_decode(
    const float* q, const float* kv_cache, const int* block_table, const int* seq_lens,
    float* workspace, float* out,
    int B, int H_q, int D_latent, int D_rope, int page_size, int max_blocks_per_seq,
    float sm_scale, cudaStream_t stream
) {
    (void)workspace;

    const int D_qk = D_latent + D_rope;
    if (B <= 0 || H_q <= 0 || D_latent <= 0 || D_qk <= 0 || page_size <= 0) {
        return;
    }

    constexpr int NWARPS = 8;
    constexpr int META = ((3 * NWARPS + 1 + 3) / 4) * 4;

    const bool vec_ok =
        ((D_qk & 3) == 0) &&
        ((D_latent & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(q) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(kv_cache) & 15u) == 0);

    const int nvec = (D_latent + (NWARPS * WARP_SZ * 4 / NWARPS) - 1) / (WARP_SZ * 4); // ceil(D_lat / 256)

    if (vec_ok && nvec >= 1 && nvec <= 4) {
        const size_t smem_bytes =
            (size_t)(META + NWARPS * D_latent) * sizeof(float);
        const dim3 grid(B, H_q);
        const dim3 block(NWARPS * WARP_SZ);

        switch (nvec) {
            case 1:
                mla_paged_decode_fused_kernel<NWARPS, 1><<<grid, block, smem_bytes, stream>>>(
                    q, kv_cache, block_table, seq_lens, out,
                    B, H_q, D_latent, D_qk, page_size, max_blocks_per_seq, sm_scale);
                return;
            case 2:
                mla_paged_decode_fused_kernel<NWARPS, 2><<<grid, block, smem_bytes, stream>>>(
                    q, kv_cache, block_table, seq_lens, out,
                    B, H_q, D_latent, D_qk, page_size, max_blocks_per_seq, sm_scale);
                return;
            case 3:
                mla_paged_decode_fused_kernel<NWARPS, 3><<<grid, block, smem_bytes, stream>>>(
                    q, kv_cache, block_table, seq_lens, out,
                    B, H_q, D_latent, D_qk, page_size, max_blocks_per_seq, sm_scale);
                return;
            case 4:
                mla_paged_decode_fused_kernel<NWARPS, 4><<<grid, block, smem_bytes, stream>>>(
                    q, kv_cache, block_table, seq_lens, out,
                    B, H_q, D_latent, D_qk, page_size, max_blocks_per_seq, sm_scale);
                return;
            default:
                break;
        }
    }

    dim3 grid(B, H_q);
    mla_paged_decode_naive_kernel<<<grid, 256, 0, stream>>>(
        q, kv_cache, block_table, seq_lens, out,
        B, H_q, D_latent, D_rope, page_size, max_blocks_per_seq, sm_scale
    );
}
