// Step 6: Double-buffered WSM KV prefetch (TILE_T=12) overlapped with online softmax + Split-KV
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

// Stage-1: 1024 threads (16 wavefronts, 1 head/wavefront), double-buffered WSM (TILE_T=12)
__global__ __launch_bounds__(1024) void mla_paged_decode_mqa16_splitkv_dbuf_stage1(
    const float* __restrict__ q,
    const float* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ seq_lens,
    float* __restrict__ workspace,
    int B, int split_k, int page_size, int max_blocks, float sm_scale
) {
    const int b = blockIdx.x;
    const int k_split = blockIdx.y;
    if (b >= B || k_split >= split_k) return;

    const int tid = threadIdx.x; // 0..1023
    const int h = tid >> 6;      // 0..15
    const int lane = tid & 63;   // 0..63
    const int H_q = 16;
    const int D_lat = 256;
    const int D_qk = 320;
    const int TILE_T = 12;
    const int TILE_F4 = TILE_T * 80; // 960 <= 1024
    const int WS_STRIDE = 260;

    float* ws_slice = workspace + (((size_t)b * H_q + h) * split_k + k_split) * WS_STRIDE;

    const int sl = seq_lens[b];
    const int chunk = (sl + split_k - 1) / split_k;
    const int t_start = k_split * chunk;
    int t_end = t_start + chunk;
    if (t_end > sl) t_end = sl;

    if (t_start >= t_end) {
        if (lane == 0) {
            ws_slice[D_lat] = -1e30f;
            ws_slice[D_lat + 1] = 0.0f;
        }
        return;
    }

    const float4* qh_f4 = reinterpret_cast<const float4*>(q + ((size_t)b * H_q + h) * D_qk);
    float4 ql = qh_f4[lane];
    float4 qr = (lane < 16) ? qh_f4[64 + lane] : make_float4(0.f, 0.f, 0.f, 0.f);

    __shared__ float4 skv_f4[2 * TILE_F4]; // 2 * 960 * 16B = 30,720 bytes (fits 2 CTAs/CU in 64 KiB!)
    const int* bt_row = block_table + (size_t)b * max_blocks;

    float row_max = -1e30f;
    float sum_exp = 0.0f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);

    // Prologue: load first tile into buffer 0
    int buf = 0;
    {
        int n_tok = t_end - t_start;
        if (n_tok > TILE_T) n_tok = TILE_T;
        int total_f4 = n_tok * 80;
        if (tid < total_f4) {
            int off_b = t_start % page_size;
            if (off_b + n_tok <= page_size) {
                int phys = bt_row[t_start / page_size];
                const float4* src = reinterpret_cast<const float4*>(
                    kv_cache + ((size_t)phys * page_size + off_b) * D_qk
                );
                skv_f4[tid] = src[tid];
            } else {
                int dt = tid / 80;
                int df = tid - dt * 80;
                int t = t_start + dt;
                int phys = bt_row[t / page_size];
                int off = t % page_size;
                const float4* src = reinterpret_cast<const float4*>(
                    kv_cache + ((size_t)phys * page_size + off) * D_qk
                );
                skv_f4[tid] = src[df];
            }
        }
        __syncthreads();
    }

    for (int t_base = t_start; t_base < t_end; t_base += TILE_T) {
        int n_tok = t_end - t_base;
        if (n_tok > TILE_T) n_tok = TILE_T;

        // Issue register prefetch for next tile BEFORE computing current tile
        int next_t_base = t_base + TILE_T;
        bool has_next = (next_t_base < t_end);
        float4 pref_val = make_float4(0.f, 0.f, 0.f, 0.f);
        int next_total_f4 = 0;
        if (has_next) {
            int next_n_tok = t_end - next_t_base;
            if (next_n_tok > TILE_T) next_n_tok = TILE_T;
            next_total_f4 = next_n_tok * 80;
            if (tid < next_total_f4) {
                int off_b = next_t_base % page_size;
                if (off_b + next_n_tok <= page_size) {
                    int phys = bt_row[next_t_base / page_size];
                    const float4* src = reinterpret_cast<const float4*>(
                        kv_cache + ((size_t)phys * page_size + off_b) * D_qk
                    );
                    pref_val = src[tid];
                } else {
                    int dt = tid / 80;
                    int df = tid - dt * 80;
                    int t = next_t_base + dt;
                    int phys = bt_row[t / page_size];
                    int off = t % page_size;
                    const float4* src = reinterpret_cast<const float4*>(
                        kv_cache + ((size_t)phys * page_size + off) * D_qk
                    );
                    pref_val = src[df];
                }
            }
        }

        const float4* cur_skv = skv_f4 + buf * TILE_F4;
        for (int dt = 0; dt < n_tok; ++dt) {
            const float4* kv_f4 = cur_skv + dt * 80;
            float4 kvl = kv_f4[lane];
            float part = ql.x * kvl.x + ql.y * kvl.y + ql.z * kvl.z + ql.w * kvl.w;
            if (lane < 16) {
                float4 kvr = kv_f4[64 + lane];
                part += qr.x * kvr.x + qr.y * kvr.y + qr.z * kvr.z + qr.w * kvr.w;
            }
            float score = warp_sum64(part) * sm_scale;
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

        if (has_next) {
            int next_buf = buf ^ 1;
            if (tid < next_total_f4) {
                skv_f4[next_buf * TILE_F4 + tid] = pref_val;
            }
            __syncthreads();
            buf = next_buf;
        }
    }

    float4* ws_f4 = reinterpret_cast<float4*>(ws_slice);
    ws_f4[lane] = acc;
    if (lane == 0) {
        ws_slice[D_lat] = row_max;
        ws_slice[D_lat + 1] = sum_exp;
    }
}

__global__ __launch_bounds__(64) void mla_paged_decode_splitkv_combine(
    const float* __restrict__ workspace,
    float* __restrict__ out,
    int B, int H_q, int split_k
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    if (b >= B || h >= H_q) return;

    const int lane = threadIdx.x;
    const int D_lat = 256;
    const int WS_STRIDE = 260;

    const float* ws_base = workspace + ((size_t)b * H_q + h) * split_k * WS_STRIDE;

    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float4 acc_tot = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int s = 0; s < split_k; ++s) {
        const float* ws_slice = ws_base + (size_t)s * WS_STRIDE;
        float m_s = ws_slice[D_lat];
        float l_s = ws_slice[D_lat + 1];
        if (l_s > 0.0f) {
            float4 v = reinterpret_cast<const float4*>(ws_slice)[lane];
            if (l_tot == 0.0f) {
                m_tot = m_s;
                l_tot = l_s;
                acc_tot = v;
            } else {
                float m_new = fmaxf(m_tot, m_s);
                float alpha = expf(m_tot - m_new);
                float beta = expf(m_s - m_new);
                l_tot = l_tot * alpha + l_s * beta;
                acc_tot.x = acc_tot.x * alpha + v.x * beta;
                acc_tot.y = acc_tot.y * alpha + v.y * beta;
                acc_tot.z = acc_tot.z * alpha + v.z * beta;
                acc_tot.w = acc_tot.w * alpha + v.w * beta;
                m_tot = m_new;
            }
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float4* out_f4 = reinterpret_cast<float4*>(out + ((size_t)b * H_q + h) * D_lat);
    out_f4[lane] = make_float4(acc_tot.x * inv_l, acc_tot.y * inv_l, acc_tot.z * inv_l, acc_tot.w * inv_l);
}

void launch_mla_paged_decode(
    const float* q, const float* kv_cache, const int* block_table, const int* seq_lens,
    float* workspace, float* out,
    int B, int H_q, int D_latent, int D_rope, int page_size, int max_blocks_per_seq,
    float sm_scale, cudaStream_t stream
) {
    bool aligned16 = ((((uintptr_t)q | (uintptr_t)kv_cache | (uintptr_t)workspace | (uintptr_t)out) & 15u) == 0);
    if (aligned16 && H_q == 16 && D_latent == 256 && D_rope == 64 && workspace != nullptr) {
        int max_seq = max_blocks_per_seq * page_size;
        int split_k = (112 + B - 1) / B;
        if (split_k > 64) split_k = 64;
        int max_useful = (max_seq + 3) / 4;
        if (split_k > max_useful) split_k = max_useful;
        if (split_k < 1) split_k = 1;

        dim3 grid1(B, split_k);
        mla_paged_decode_mqa16_splitkv_dbuf_stage1<<<grid1, 1024, 0, stream>>>(
            q, kv_cache, block_table, seq_lens, workspace,
            B, split_k, page_size, max_blocks_per_seq, sm_scale
        );
        dim3 grid2(B, H_q);
        mla_paged_decode_splitkv_combine<<<grid2, 64, 0, stream>>>(
            workspace, out, B, H_q, split_k
        );
    } else {
        dim3 grid(B, H_q);
        mla_paged_decode_fallback_kernel<<<grid, 256, 0, stream>>>(
            q, kv_cache, block_table, seq_lens, out,
            B, H_q, D_latent, D_rope, page_size, max_blocks_per_seq, sm_scale
        );
    }
}
