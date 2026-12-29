// Step 1: Single-pass online softmax + Wave64 warp shuffle reduction + WSM query cache
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

static __device__ __forceinline__ float warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

__global__ __launch_bounds__(256) void mla_paged_decode_step1_kernel(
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
            for (int d = tid; d < D_qk; d += 256) {
                part += sq[d] * kv[d];
            }
        } else {
            for (int d = tid; d < D_qk; d += 256) {
                part += qh[d] * kv[d];
            }
        }

        float wsum = warp_sum64(part);
        if (lane == 0) {
            warp_sums[wid] = wsum;
        }
        __syncthreads();

        float dot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
        float score = dot * sm_scale;
        float m_new = fmaxf(row_max, score);
        float alpha = expf(row_max - m_new);
        float p = expf(score - m_new);

        sum_exp = sum_exp * alpha + p;
        if (tid < D_lat) {
            acc = acc * alpha + p * kv[tid];
        }
        row_max = m_new;
    }

    if (tid < D_lat) {
        float val = (sl > 0 && sum_exp > 0.0f) ? (acc / sum_exp) : 0.0f;
        out[((size_t)b * H_q + h) * D_lat + tid] = val;
    }
}

void launch_mla_paged_decode(
    const float* q, const float* kv_cache, const int* block_table, const int* seq_lens,
    float* workspace, float* out,
    int B, int H_q, int D_latent, int D_rope, int page_size, int max_blocks_per_seq,
    float sm_scale, cudaStream_t stream
) {
    (void)workspace;
    dim3 grid(B, H_q);
    mla_paged_decode_step1_kernel<<<grid, 256, 0, stream>>>(
        q, kv_cache, block_table, seq_lens, out,
        B, H_q, D_latent, D_rope, page_size, max_blocks_per_seq, sm_scale
    );
}
