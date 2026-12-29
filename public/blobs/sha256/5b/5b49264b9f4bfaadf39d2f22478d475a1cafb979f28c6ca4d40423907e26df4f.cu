// Step 2: Token-CTA (512 threads, 8 wave64) caching pos_ids[t] and cos/sin[pos, 0..half-1] once in WSM across all 48 heads
#include <cuda_runtime.h>
#include <stddef.h>

__global__ __launch_bounds__(512) void fused_qkv_rope_wsm_step2_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ cos_c,
    const float* __restrict__ sin_c,
    const int* __restrict__ pos_ids,
    float* __restrict__ out_qkv,
    int n_tok, int H_q, int H_kv, int D
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;

    int tid = threadIdx.x;
    int wid = tid >> 6;   // 0..7
    int lane = tid & 63;  // 0..63
    int half = D >> 1;
    int H_qk = H_q + H_kv;
    int H_tot = H_q + 2 * H_kv;

    extern __shared__ float smem[];
    float* sc = smem;
    float* ss = smem + half;

    int p = pos_ids[t];
    const float* cc = cos_c + (size_t)p * half;
    const float* sc_g = sin_c + (size_t)p * half;
    for (int d = tid; d < half; d += 512) {
        sc[d] = cc[d];
        ss[d] = sc_g[d];
    }
    __syncthreads();

    const float* tok_in = qkv + (size_t)t * H_tot * D;
    float* tok_out = out_qkv + (size_t)t * H_tot * D;

    for (int h = wid; h < H_tot; h += 8) {
        const float* src = tok_in + (size_t)h * D;
        float* dst = tok_out + (size_t)h * D;
        if (h < H_qk) {
            for (int d = lane; d < half; d += 64) {
                float c = sc[d];
                float s = ss[d];
                float x0 = src[d];
                float x1 = src[d + half];
                dst[d] = x0 * c - x1 * s;
                dst[d + half] = x1 * c + x0 * s;
            }
        } else {
            for (int d = lane; d < half; d += 64) {
                dst[d] = src[d];
                dst[d + half] = src[d + half];
            }
        }
    }
}

void launch_fused_qkv_rope(
    const float* qkv, const float* cos_cache, const float* sin_cache, const int* pos_ids,
    float* out_qkv, int n_tok, int H_q, int H_kv, int D, cudaStream_t stream
) {
    size_t smem_bytes = (size_t)D * sizeof(float); // 2 * (D/2) floats
    fused_qkv_rope_wsm_step2_kernel<<<n_tok, 512, smem_bytes, stream>>>(
        qkv, cos_cache, sin_cache, pos_ids, out_qkv, n_tok, H_q, H_kv, D
    );
}
