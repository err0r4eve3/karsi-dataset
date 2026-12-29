// Step 2: 128-bit float4 vectorized Q/KV/out + wave64 (0xffffffffffffffffULL) dot-product reduction + outer page loop
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

static __device__ __forceinline__ float mla_warp_sum64(float x) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

__global__ void __launch_bounds__(64) mla_paged_decode_vec4_wave64_kernel(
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

    int lane = threadIdx.x; // 0..63
    int D_qk = D_lat + D_rope; // 320
    const float* qh = q + ((size_t)b * H_q + h) * D_qk;
    int sl = seq_lens[b];

    float4 ql = *reinterpret_cast<const float4*>(qh + lane * 4);
    float4 qr = (lane < 16) ? *reinterpret_cast<const float4*>(qh + 256 + lane * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    const int* bt_row = block_table + (size_t)b * max_blocks;
    int num_pages = (sl + page_size - 1) / page_size;
    for (int pg = 0; pg < num_pages; ++pg) {
        int phys = bt_row[pg];
        int t_rem = sl - pg * page_size;
        int n_tok = (t_rem < page_size) ? t_rem : page_size;
        const float* kv_page = kv_cache + (size_t)phys * page_size * D_qk;

        for (int off = 0; off < n_tok; ++off) {
            const float* kv = kv_page + (size_t)off * D_qk;
            float4 kl = *reinterpret_cast<const float4*>(kv + lane * 4);
            float4 kr = (lane < 16) ? *reinterpret_cast<const float4*>(kv + 256 + lane * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            float dot = ql.x * kl.x + ql.y * kl.y + ql.z * kl.z + ql.w * kl.w
                      + qr.x * kr.x + qr.y * kr.y + qr.z * kr.z + qr.w * kr.w;
            float score = mla_warp_sum64(dot) * sm_scale;
            float m_new = fmaxf(m_i, score);
            float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_i = l_i * alpha + p;
            acc.x = acc.x * alpha + p * kl.x;
            acc.y = acc.y * alpha + p * kl.y;
            acc.z = acc.z * alpha + p * kl.z;
            acc.w = acc.w * alpha + p * kl.w;
            m_i = m_new;
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    *reinterpret_cast<float4*>(out + ((size_t)b * H_q + h) * D_lat + lane * 4) =
        make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
}

void launch_mla_paged_decode(
    const float* q, const float* kv_cache, const int* block_table, const int* seq_lens,
    float* workspace, float* out,
    int B, int H_q, int D_latent, int D_rope, int page_size, int max_blocks_per_seq,
    float sm_scale, cudaStream_t stream
) {
    (void)workspace;
    dim3 grid(B, H_q);
    mla_paged_decode_vec4_wave64_kernel<<<grid, 64, 0, stream>>>(
        q, kv_cache, block_table, seq_lens, out,
        B, H_q, D_latent, D_rope, page_size, max_blocks_per_seq, sm_scale
    );
}
