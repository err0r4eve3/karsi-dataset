#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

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
    dim3 grid(B, H_q);
    mla_paged_decode_naive_kernel<<<grid, 256, 0, stream>>>(
        q, kv_cache, block_table, seq_lens, out,
        B, H_q, D_latent, D_rope, page_size, max_blocks_per_seq, sm_scale
    );
}
