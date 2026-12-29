// Step 1: Single-pass online softmax (m, l, acc), eliminating the second pass over kv_cache
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

__global__ void mla_paged_decode_online_kernel(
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
    int D_qk = D_lat + D_rope;
    const float* qh = q + ((size_t)b * H_q + h) * D_qk;
    int sl = seq_lens[b];

    __shared__ float smem[256];
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;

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
        float m_new = fmaxf(m_i, score);
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        if (tid < D_lat) acc = acc * alpha + p * kv[tid];
        m_i = m_new;
        __syncthreads();
    }
    if (tid < D_lat) {
        out[((size_t)b * H_q + h) * D_lat + tid] = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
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
    mla_paged_decode_online_kernel<<<grid, 256, 0, stream>>>(
        q, kv_cache, block_table, seq_lens, out,
        B, H_q, D_latent, D_rope, page_size, max_blocks_per_seq, sm_scale
    );
}
