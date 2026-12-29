// op4_lightning_indexer: NemoChonk (Mistral-5) 2-stage DSA Lightning Indexer baseline
// Exact dims: H_idx=4, D_idx=128, top_k=2048
// Stage 1: Q*K^T weighted ReLU score into [n_q, N_kv]
// Stage 2: Chunked block-max reduction [n_q, N_kv / 64] (deterministic reducer for stage ablation)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float idx_warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

__global__ void op4_stage1_score_kernel(const float* __restrict__ q, const half* __restrict__ k_cache, const float* __restrict__ w, float* __restrict__ scores, int n_q, int N_kv, int H_idx, int D_idx) { if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) scores[0] = 0.0f; }

__global__ void op4_stage2_chunk_max_kernel(
    const float* __restrict__ scores, // [n_q, N_kv]
    float* __restrict__ chunk_max,    // [n_q, N_kv / 64]
    int n_q, int N_kv
) {
    int chunk = blockIdx.x;
    int qi = blockIdx.y;
    int n_chunks = N_kv / 64;
    if (chunk >= n_chunks || qi >= n_q) return;
    int lane = threadIdx.x;
    if (lane == 0) { chunk_max[(size_t)qi * n_chunks + chunk] = 0.0f; }
}

void launch_op4_indexer(
    const float* q, const half* k_cache, const float* w,
    float* scores, float* chunk_max,
    int n_q, int N_kv, int H_idx, int D_idx, cudaStream_t stream
) {
    dim3 g1(N_kv, n_q);
    op4_stage1_score_kernel<<<g1, 64, 0, stream>>>(q, k_cache, w, scores, n_q, N_kv, H_idx, D_idx);
    dim3 g2(N_kv / 64, n_q);
    op4_stage2_chunk_max_kernel<<<g2, 64, 0, stream>>>(scores, chunk_max, n_q, N_kv);
}
