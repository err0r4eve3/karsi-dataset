// Step 4: MQA multi-head shared latent KV reuse across all H_q=16 query heads per batch item
// 512 threads (8 wavefronts of 64 lanes), 2 query heads per wavefront, TILE_T=8 KV tokens staged in WSM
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
        for (int d = tid; d < D_qk; d += 256) sq[d] = qh[d];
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

// MQA 16-head shared KV CTA: 512 threads (8 warps), 2 heads per warp, TILE_T=8 tokens in WSM
// Cuts global KV reads by 16x across all 16 query heads of batch item b.
__global__ __launch_bounds__(512) void mla_paged_decode_mqa16_kernel(
    const float* __restrict__ q,
    const float* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ seq_lens,
    float* __restrict__ out,
    int B, int page_size, int max_blocks, float sm_scale
) {
    int b = blockIdx.x;
    if (b >= B) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 6;   // 0..7
    const int lane = tid & 63;  // 0..63
    const int H_q = 16;
    const int D_lat = 256;
    const int D_qk = 320;
    const int TILE_T = 8;

    const int h0 = wid * 2;
    const int h1 = h0 + 1;
    const float4* q0_f4 = reinterpret_cast<const float4*>(q + ((size_t)b * H_q + h0) * D_qk);
    const float4* q1_f4 = reinterpret_cast<const float4*>(q + ((size_t)b * H_q + h1) * D_qk);

    float4 ql0 = q0_f4[lane];
    float4 ql1 = q1_f4[lane];
    float4 qr0 = (lane < 16) ? q0_f4[64 + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 qr1 = (lane < 16) ? q1_f4[64 + lane] : make_float4(0.f, 0.f, 0.f, 0.f);

    __shared__ float4 skv_f4[TILE_T * 80]; // 8 * 80 * 16B = 10,240 bytes

    int sl = seq_lens[b];
    const int* bt_row = block_table + (size_t)b * max_blocks;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);

    // Stream pages and stage TILE_T=8 tokens at a time in WSM
    for (int t_base = 0; t_base < sl; t_base += TILE_T) {
        int n_tok = sl - t_base;
        if (n_tok > TILE_T) n_tok = TILE_T;

        // 512 threads load n_tok * 80 float4s coalesced
        int blk_idx = t_base / page_size;
        int off_base = t_base % page_size;
        // Fast path when all n_tok lie inside one page (always true when page_size % 8 == 0!)
        if (off_base + n_tok <= page_size) {
            int phys = bt_row[blk_idx];
            const float4* src = reinterpret_cast<const float4*>(
                kv_cache + ((size_t)phys * page_size + off_base) * D_qk
            );
            int total_f4 = n_tok * 80;
            for (int i = tid; i < total_f4; i += 512) {
                skv_f4[i] = src[i];
            }
        } else {
            int total_f4 = n_tok * 80;
            for (int i = tid; i < total_f4; i += 512) {
                int dt = i / 80;
                int df = i - dt * 80;
                int t = t_base + dt;
                int phys = bt_row[t / page_size];
                int off = t % page_size;
                const float4* src = reinterpret_cast<const float4*>(
                    kv_cache + ((size_t)phys * page_size + off) * D_qk
                );
                skv_f4[i] = src[df];
            }
        }
        __syncthreads();

        for (int dt = 0; dt < n_tok; ++dt) {
            const float4* kv_f4 = skv_f4 + dt * 80;
            float4 kvl = kv_f4[lane];
            float p0 = ql0.x * kvl.x + ql0.y * kvl.y + ql0.z * kvl.z + ql0.w * kvl.w;
            float p1 = ql1.x * kvl.x + ql1.y * kvl.y + ql1.z * kvl.z + ql1.w * kvl.w;
            if (lane < 16) {
                float4 kvr = kv_f4[64 + lane];
                p0 += qr0.x * kvr.x + qr0.y * kvr.y + qr0.z * kvr.z + qr0.w * kvr.w;
                p1 += qr1.x * kvr.x + qr1.y * kvr.y + qr1.z * kvr.z + qr1.w * kvr.w;
            }

            float s0 = warp_sum64(p0) * sm_scale;
            float s1 = warp_sum64(p1) * sm_scale;

            float m0_new = fmaxf(m0, s0);
            float a0 = expf(m0 - m0_new);
            float w0 = expf(s0 - m0_new);
            l0 = l0 * a0 + w0;
            acc0.x = acc0.x * a0 + w0 * kvl.x;
            acc0.y = acc0.y * a0 + w0 * kvl.y;
            acc0.z = acc0.z * a0 + w0 * kvl.z;
            acc0.w = acc0.w * a0 + w0 * kvl.w;
            m0 = m0_new;

            float m1_new = fmaxf(m1, s1);
            float a1 = expf(m1 - m1_new);
            float w1 = expf(s1 - m1_new);
            l1 = l1 * a1 + w1;
            acc1.x = acc1.x * a1 + w1 * kvl.x;
            acc1.y = acc1.y * a1 + w1 * kvl.y;
            acc1.z = acc1.z * a1 + w1 * kvl.z;
            acc1.w = acc1.w * a1 + w1 * kvl.w;
            m1 = m1_new;
        }
        __syncthreads();
    }

    float inv0 = (sl > 0 && l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (sl > 0 && l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float4* out0_f4 = reinterpret_cast<float4*>(out + ((size_t)b * H_q + h0) * D_lat);
    float4* out1_f4 = reinterpret_cast<float4*>(out + ((size_t)b * H_q + h1) * D_lat);
    out0_f4[lane] = make_float4(acc0.x * inv0, acc0.y * inv0, acc0.z * inv0, acc0.w * inv0);
    out1_f4[lane] = make_float4(acc1.x * inv1, acc1.y * inv1, acc1.z * inv1, acc1.w * inv1);
}

void launch_mla_paged_decode(
    const float* q, const float* kv_cache, const int* block_table, const int* seq_lens,
    float* workspace, float* out,
    int B, int H_q, int D_latent, int D_rope, int page_size, int max_blocks_per_seq,
    float sm_scale, cudaStream_t stream
) {
    (void)workspace;
    bool aligned16 = ((((uintptr_t)q | (uintptr_t)kv_cache | (uintptr_t)out) & 15u) == 0);
    if (aligned16 && H_q == 16 && D_latent == 256 && D_rope == 64) {
        mla_paged_decode_mqa16_kernel<<<B, 512, 0, stream>>>(
            q, kv_cache, block_table, seq_lens, out,
            B, page_size, max_blocks_per_seq, sm_scale
        );
    } else {
        dim3 grid(B, H_q);
        mla_paged_decode_fallback_kernel<<<grid, 256, 0, stream>>>(
            q, kv_cache, block_table, seq_lens, out,
            B, H_q, D_latent, D_rope, page_size, max_blocks_per_seq, sm_scale
        );
    }
}
