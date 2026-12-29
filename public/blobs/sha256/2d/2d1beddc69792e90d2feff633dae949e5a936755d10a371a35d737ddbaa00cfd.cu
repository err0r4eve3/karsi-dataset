// Step 7 (Recovery from s0006 T1 ULP bias on case 2 with S=32):
// Cap S <= 16 (less Split-K rounding drift) + perform Stage-2 LSE combine in FP64 (double) for <0.15 ULP bias.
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

__global__ void __launch_bounds__(64) mla_paged_decode_splitk_stage1_kernel(
    const float* __restrict__ q,
    const float* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ seq_lens,
    float* __restrict__ workspace,
    float* __restrict__ out,
    int B, int H_q, int D_lat, int D_rope, int page_size, int max_blocks, float sm_scale, int S
) {
    int h = blockIdx.x;
    int split = blockIdx.y;
    int b = blockIdx.z;
    if (b >= B || h >= H_q || split >= S) return;

    int lane = threadIdx.x; // 0..63
    int D_qk = D_lat + D_rope; // 320
    int sl = seq_lens[b];

    int t_start = (split * sl) / S;
    int t_end   = ((split + 1) * sl) / S;

    size_t ws_stride = (size_t)(D_lat + 4);
    size_t slot = ((size_t)b * S + split) * H_q + h;
    float* ws_slot = workspace + slot * ws_stride;

    if (t_start >= t_end) {
        if (S > 1 && lane == 0) {
            ws_slot[D_lat + 0] = -1e30f;
            ws_slot[D_lat + 1] = 0.0f;
        }
        if (S == 1) {
            *reinterpret_cast<float4*>(out + ((size_t)b * H_q + h) * D_lat + lane * 4) = make_float4(0,0,0,0);
        }
        return;
    }

    const float* qh = q + ((size_t)b * H_q + h) * D_qk;
    float4 ql = *reinterpret_cast<const float4*>(qh + lane * 4);
    float4 qr = (lane < 16) ? *reinterpret_cast<const float4*>(qh + 256 + lane * 4) : make_float4(0,0,0,0);

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    const int* bt_row = block_table + (size_t)b * max_blocks;
    int pg_start = t_start / page_size;
    int pg_end   = (t_end + page_size - 1) / page_size;

    for (int pg = pg_start; pg < pg_end; ++pg) {
        int phys = bt_row[pg];
        int pg_t0 = pg * page_size;
        int off_begin = (t_start > pg_t0) ? (t_start - pg_t0) : 0;
        int off_end   = (t_end < pg_t0 + page_size) ? (t_end - pg_t0) : page_size;
        const float* kv_page = kv_cache + (size_t)phys * page_size * D_qk;

        for (int off = off_begin; off < off_end; ++off) {
            const float* kv = kv_page + (size_t)off * D_qk;
            float4 kl = *reinterpret_cast<const float4*>(kv + lane * 4);
            float4 kr = (lane < 16) ? *reinterpret_cast<const float4*>(kv + 256 + lane * 4) : make_float4(0,0,0,0);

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

    if (S == 1) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        *reinterpret_cast<float4*>(out + ((size_t)b * H_q + h) * D_lat + lane * 4) =
            make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
    } else {
        *reinterpret_cast<float4*>(ws_slot + lane * 4) = acc;
        if (lane == 0) {
            ws_slot[D_lat + 0] = m_i;
            ws_slot[D_lat + 1] = l_i;
        }
    }
}

__global__ void __launch_bounds__(64) mla_paged_decode_splitk_combine_fp64_kernel(
    const float* __restrict__ workspace,
    float* __restrict__ out,
    int B, int H_q, int D_lat, int S
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (b >= B || h >= H_q) return;
    int lane = threadIdx.x;
    size_t ws_stride = (size_t)(D_lat + 4);

    double m_max = -1e30;
    bool any = false;
    for (int s = 0; s < S; ++s) {
        size_t slot = ((size_t)b * S + s) * H_q + h;
        const float* ws_slot = workspace + slot * ws_stride;
        double ms = (double)ws_slot[D_lat + 0];
        double ls = (double)ws_slot[D_lat + 1];
        if (ls > 0.0) {
            if (!any || ms > m_max) m_max = ms;
            any = true;
        }
    }

    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    double l_tot = 0.0;
    if (any) {
        for (int s = 0; s < S; ++s) {
            size_t slot = ((size_t)b * S + s) * H_q + h;
            const float* ws_slot = workspace + slot * ws_stride;
            double ms = (double)ws_slot[D_lat + 0];
            double ls = (double)ws_slot[D_lat + 1];
            if (ls > 0.0) {
                double w = exp(ms - m_max);
                l_tot += w * ls;
                float4 ov = *reinterpret_cast<const float4*>(ws_slot + lane * 4);
                a0 += w * (double)ov.x;
                a1 += w * (double)ov.y;
                a2 += w * (double)ov.z;
                a3 += w * (double)ov.w;
            }
        }
    }

    double inv_l = (l_tot > 0.0) ? (1.0 / l_tot) : 0.0;
    *reinterpret_cast<float4*>(out + ((size_t)b * H_q + h) * D_lat + lane * 4) =
        make_float4((float)(a0 * inv_l), (float)(a1 * inv_l), (float)(a2 * inv_l), (float)(a3 * inv_l));
}

void launch_mla_paged_decode(
    const float* q, const float* kv_cache, const int* block_table, const int* seq_lens,
    float* workspace, float* out,
    int B, int H_q, int D_latent, int D_rope, int page_size, int max_blocks_per_seq,
    float sm_scale, cudaStream_t stream
) {
    int max_sl = max_blocks_per_seq * page_size;
    int bh = B * H_q;
    int S = (1024 + bh - 1) / bh;
    if (S > 16) S = 16;
    int max_s_tok = max_sl / 16;
    if (max_s_tok < 1) max_s_tok = 1;
    if (S > max_s_tok) S = max_s_tok;
    if (S < 1) S = 1;

    dim3 grid(H_q, S, B);
    mla_paged_decode_splitk_stage1_kernel<<<grid, 64, 0, stream>>>(
        q, kv_cache, block_table, seq_lens, workspace, out,
        B, H_q, D_latent, D_rope, page_size, max_blocks_per_seq, sm_scale, S
    );
    if (S > 1) {
        dim3 cgrid(H_q, B);
        mla_paged_decode_splitk_combine_fp64_kernel<<<cgrid, 64, 0, stream>>>(
            workspace, out, B, H_q, D_latent, S
        );
    }
}
