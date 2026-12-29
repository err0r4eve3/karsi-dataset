// Step 1: Fuse 3 separate Q/K/V kernels into 1 unified kernel over all H_tot = H_q + 2*H_kv heads
#include <cuda_runtime.h>
#include <stddef.h>

__global__ __launch_bounds__(256) void fused_qkv_rope_step1_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ cos_c,
    const float* __restrict__ sin_c,
    const int* __restrict__ pos_ids,
    float* __restrict__ out_qkv,
    int n_tok, int H_q, int H_kv, int D
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int H_tot = H_q + 2 * H_kv;
    if (h >= H_tot || t >= n_tok) return;

    int half = D >> 1;
    int H_qk = H_q + H_kv;
    size_t head_off = ((size_t)t * H_tot + h) * D;
    const float* src = qkv + head_off;
    float* dst = out_qkv + head_off;

    if (h < H_qk) {
        int p = pos_ids[t];
        const float* cc = cos_c + (size_t)p * half;
        const float* sc = sin_c + (size_t)p * half;
        for (int d = threadIdx.x; d < half; d += blockDim.x) {
            float c = cc[d];
            float s = sc[d];
            float x0 = src[d];
            float x1 = src[d + half];
            dst[d] = x0 * c - x1 * s;
            dst[d + half] = x1 * c + x0 * s;
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dst[d] = src[d];
        }
    }
}

void launch_fused_qkv_rope(
    const float* qkv, const float* cos_cache, const float* sin_cache, const int* pos_ids,
    float* out_qkv, int n_tok, int H_q, int H_kv, int D, cudaStream_t stream
) {
    int H_tot = H_q + 2 * H_kv;
    dim3 grid(H_tot, n_tok);
    int threads = 64;
    fused_qkv_rope_step1_kernel<<<grid, threads, 0, stream>>>(
        qkv, cos_cache, sin_cache, pos_ids, out_qkv, n_tok, H_q, H_kv, D
    );
}
