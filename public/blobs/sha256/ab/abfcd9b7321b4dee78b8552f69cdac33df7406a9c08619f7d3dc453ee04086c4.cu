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
 * NC   = number of float4 chunks per lane covering D_qk.
 */
template <int NVEC, int NC, int NWARPS>
__global__ void mla_paged_decode_fused_kernel(
    const float* __restrict__ q,
    const float* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ seq_lens,
    float* __restrict__ out,
    int B, int H_q, int D_lat, int D_qk, int page_size, int max_blocks,
    float sm_scale, int page_shift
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
    const int n4_lat = D_lat >> 2;

    // Preload this lane's slice of q once; avoids reloading q on every token.
    float4 qreg[NC];
    #pragma unroll
    for (int k = 0; k < NC; ++k) {
        const int idx = lane + k * WARP_SZ;
        qreg[k] = (idx < n4) ? __ldg(q4 + idx) : make_float4(0.f, 0.f, 0.f, 0.f);
    }

    // Latent-lane validity is invariant across the token loop.
    bool valid_lat[NVEC];
    #pragma unroll
    for (int k = 0; k < NVEC; ++k) {
        valid_lat[k] = (lane + k * WARP_SZ) < n4_lat;
    }

    float4 acc[NVEC];
    #pragma unroll
    for (int k = 0; k < NVEC; ++k) {
        acc[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    float m = -1e30f;
    float l = 0.0f;

    const int stride_page = page_size * D_qk;

    for (int t = warp_id; t < sl; t += NWARPS) {
        int page, off;
        if (page_shift >= 0) {
            page = t >> page_shift;
            off = t & (page_size - 1);
        } else {
            page = t / page_size;
            off = t - page * page_size;
        }
        const int phys = block_table[b * max_blocks + page];
        const float* kv = kv_cache + ((size_t)phys * (size_t)stride_page
                                      + (size_t)off * (size_t)D_qk);
        const float4* kv4 = reinterpret_cast<const float4*>(kv);

        float dot = 0.0f;
        float4 lat[NVEC];
        #pragma unroll
        for (int k = 0; k < NVEC; ++k) {
            lat[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        }

        #pragma unroll
        for (int k = 0; k < NC; ++k) {
            const int idx = lane + k * WARP_SZ;
            if (idx < n4) {
                float4 kvv = __ldg(kv4 + idx);
                dot += qreg[k].x * kvv.x + qreg[k].y * kvv.y
                     + qreg[k].z * kvv.z + qreg[k].w * kvv.w;
                if (k < NVEC && valid_lat[k]) {
                    lat[k] = kvv;
                }
            }
        }

        dot = warp64_reduce_sum(dot);

        float alpha = 0.0f;
        float beta = 0.0f;
        if (lane == 0) {
            const float score = dot * sm_scale;
            const float new_m = fmaxf(m, score);
            alpha = expf(m - new_m);
            beta = expf(score - new_m);
            l = l * alpha + beta;
            m = new_m;
        }
        alpha = __shfl_sync(FULL_MASK_64, alpha, 0);
        beta  = __shfl_sync(FULL_MASK_64, beta, 0);

        #pragma unroll
        for (int k = 0; k < NVEC; ++k) {
            if (valid_lat[k]) {
                acc[k].x = acc[k].x * alpha + beta * lat[k].x;
                acc[k].y = acc[k].y * alpha + beta * lat[k].y;
                acc[k].z = acc[k].z * alpha + beta * lat[k].z;
                acc[k].w = acc[k].w * alpha + beta * lat[k].w;
            }
        }
    }

    constexpr int META = ((3 * NWARPS + 1 + 3) / 4) * 4;
    extern __shared__ float smem[];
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
        if (valid_lat[k]) {
            const int base = (k * WARP_SZ + lane) * 4;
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
        for (int w = 0; w < NWARPS; ++w) gm = fmaxf(gm, sm_m[w]);
        float gl = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            const float sc = expf(sm_m[w] - gm);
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

    const int nvec = (D_latent + 255) / 256;
    const int nc = (D_qk + 255) / 256;

    int page_shift = -1;
    if ((page_size & (page_size - 1)) == 0) {
        page_shift = __builtin_ctz((unsigned)page_size);
    }

    if (vec_ok && nvec >= 1 && nvec <= 4 && nc >= nvec && nc <= nvec + 1 && nc <= 4) {
        const size_t smem_bytes = (size_t)(META + NWARPS * D_latent) * sizeof(float);
        const dim3 grid(B, H_q);
        const dim3 block(NWARPS * WARP_SZ);

        #define LAUNCH_F(NV, NCV) \
            mla_paged_decode_fused_kernel<NV, NCV, NWARPS><<<grid, block, smem_bytes, stream>>>( \
                q, kv_cache, block_table, seq_lens, out, \
                B, H_q, D_latent, D_qk, page_size, max_blocks_per_seq, sm_scale, page_shift); \
            return

        if (nvec == 1) {
            if (nc == 1) { LAUNCH_F(1, 1); }
            else if (nc == 2) { LAUNCH_F(1, 2); }
        } else if (nvec == 2) {
            if (nc == 2) { LAUNCH_F(2, 2); }
            else if (nc == 3) { LAUNCH_F(2, 3); }
        } else if (nvec == 3) {
            if (nc == 3) { LAUNCH_F(3, 3); }
            else if (nc == 4) { LAUNCH_F(3, 4); }
        } else if (nvec == 4) {
            if (nc == 4) { LAUNCH_F(4, 4); }
        }
        #undef LAUNCH_F
    }

    dim3 grid(B, H_q);
    mla_paged_decode_naive_kernel<<<grid, 256, 0, stream>>>(
        q, kv_cache, block_table, seq_lens, out,
        B, H_q, D_latent, D_rope, page_size, max_blocks_per_seq, sm_scale
    );
}
