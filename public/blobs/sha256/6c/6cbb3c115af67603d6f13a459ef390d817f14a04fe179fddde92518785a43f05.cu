// Step 2: 128-bit float4 coalesced loads/stores + register-resident Wave64 online softmax + page-outer loop
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

static __device__ __forceinline__ float warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

__global__ __launch_bounds__(256) void mla_paged_decode_fallback_kernel(
    const float* __restrict__ q,
    const float* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ seq_lens,
    float* __restrict__ out,
    int B, int H_q, int D_lat, int D_rope, int page_size, int max_blocks, float sm_scale
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    if (b >= B || h >= H_q) return;

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int D_qk = D_lat + D_rope;
    const float* qh = q + ((size_t)b * H_q + h) * D_qk;
    int sl = seq_lens[b];

    __shared__ float sq[512];
    __shared__ float warp_sums[4];

    if (D_qk <= 512) {
        for (int d = tid; d < D_qk; d += 256) {
            sq[d] = qh[d];
        }
        __syncthreads();
    }

    float row_max = -1e30f;
    float sum_exp = 0.0f;
    float acc = 0.0f;
    const int* bt_row = block_table + (size_t)b * max_blocks;

    for (int t = 0; t < sl; ++t) {
        int phys = bt_row[t / page_size];
        int off = t % page_size;
        const float* kv = kv_cache + ((size_t)phys * page_size + off) * D_qk;

        float part = 0.0f;
        if (D_qk <= 512) {
            for (int d = tid; d < D_qk; d += 256) part += sq[d] * kv[d];
        } else {
            for (int d = tid; d < D_qk; d += 256) part += qh[d] * kv[d];
        }
        float wsum = warp_sum64(part);
        if (lane == 0) warp_sums[wid] = wsum;
        __syncthreads();

        float score = (warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3]) * sm_scale;
        float m_new = fmaxf(row_max, score);
        float alpha = expf(row_max - m_new);
        float p = expf(score - m_new);
        sum_exp = sum_exp * alpha + p;
        if (tid < D_lat) acc = acc * alpha + p * kv[tid];
        row_max = m_new;
    }

    if (tid < D_lat) {
        out[((size_t)b * H_q + h) * D_lat + tid] = (sl > 0 && sum_exp > 0.0f) ? (acc / sum_exp) : 0.0f;
    }
}

// Fast Wave64 float4 register-resident kernel for D_lat=256, D_rope=64 (D_qk=320)
__global__ __launch_bounds__(64) void mla_paged_decode_f4_wave64_kernel(
    const float* __restrict__ q,
    const float* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ seq_lens,
    float* __restrict__ out,
    int B, int H_q, int page_size, int max_blocks, float sm_scale
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    if (b >= B || h >= H_q) return;

    const int lane = threadIdx.x; // 0..63
    const int D_lat = 256;
    const int D_qk = 320;
    const float* qh = q + ((size_t)b * H_q + h) * D_qk;
    const float4* qh_f4 = reinterpret_cast<const float4*>(qh);

    float4 ql = qh_f4[lane];
    float4 qr = (lane < 16) ? qh_f4[64 + lane] : make_float4(0.f, 0.f, 0.f, 0.f);

    int sl = seq_lens[b];
    const int* bt_row = block_table + (size_t)b * max_blocks;

    float row_max = -1e30f;
    float sum_exp = 0.0f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int t_base = 0, blk = 0; t_base < sl; t_base += page_size, ++blk) {
        int phys = bt_row[blk];
        int rem = sl - t_base;
        int n_tok = (rem < page_size) ? rem : page_size;
        const float4* page_kv_f4 = reinterpret_cast<const float4*>(
            kv_cache + (size_t)phys * page_size * D_qk
        );

        for (int off = 0; off < n_tok; ++off) {
            const float4* kv_f4 = page_kv_f4 + off * 80; // 320 / 4 = 80
            float4 kvl = kv_f4[lane];
            float part = ql.x * kvl.x + ql.y * kvl.y + ql.z * kvl.z + ql.w * kvl.w;
            if (lane < 16) {
                float4 kvr = kv_f4[64 + lane];
                part += qr.x * kvr.x + qr.y * kvr.y + qr.z * kvr.z + qr.w * kvr.w;
            }

            float dot = warp_sum64(part);
            float score = dot * sm_scale;
            float m_new = fmaxf(row_max, score);
            float alpha = expf(row_max - m_new);
            float p = expf(score - m_new);

            sum_exp = sum_exp * alpha + p;
            acc.x = acc.x * alpha + p * kvl.x;
            acc.y = acc.y * alpha + p * kvl.y;
            acc.z = acc.z * alpha + p * kvl.z;
            acc.w = acc.w * alpha + p * kvl.w;
            row_max = m_new;
        }
    }

    float inv_sum = (sl > 0 && sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    float4* out_f4 = reinterpret_cast<float4*>(out + ((size_t)b * H_q + h) * D_lat);
    out_f4[lane] = make_float4(acc.x * inv_sum, acc.y * inv_sum, acc.z * inv_sum, acc.w * inv_sum);
}

void launch_mla_paged_decode(
    const float* q, const float* kv_cache, const int* block_table, const int* seq_lens,
    float* workspace, float* out,
    int B, int H_q, int D_latent, int D_rope, int page_size, int max_blocks_per_seq,
    float sm_scale, cudaStream_t stream
) {
    (void)workspace;
    bool aligned16 = ((((uintptr_t)q | (uintptr_t)kv_cache | (uintptr_t)out) & 15u) == 0);
    dim3 grid(B, H_q);
    if (aligned16 && D_latent == 256 && D_rope == 64) {
        mla_paged_decode_f4_wave64_kernel<<<grid, 64, 0, stream>>>(
            q, kv_cache, block_table, seq_lens, out,
            B, H_q, page_size, max_blocks_per_seq, sm_scale
        );
    } else {
        mla_paged_decode_fallback_kernel<<<grid, 256, 0, stream>>>(
            q, kv_cache, block_table, seq_lens, out,
            B, H_q, D_latent, D_rope, page_size, max_blocks_per_seq, sm_scale
        );
    }
}
