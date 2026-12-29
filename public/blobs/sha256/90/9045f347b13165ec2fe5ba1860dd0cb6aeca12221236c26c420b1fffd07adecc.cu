#include <cuda_runtime.h>
#include <stddef.h>

__global__ void rope_q_kernel(const float* qkv, const float* cos_c, const float* sin_c, const int* pos_ids, float* out_qkv, int n_tok, int H_q, int H_tot, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = D / 2;
    int total = n_tok * H_q * half;
    if (idx >= total) return;
    int d = idx % half;
    int rem = idx / half;
    int h = rem % H_q;
    int t = rem / H_q;
    int p = pos_ids[t];
    float c = cos_c[(size_t)p * half + d];
    float s = sin_c[(size_t)p * half + d];
    const float* src = qkv + ((size_t)t * H_tot + h) * D;
    float* dst = out_qkv + ((size_t)t * H_tot + h) * D;
    float x0 = src[d], x1 = src[d + half];
    dst[d] = x0 * c - x1 * s;
    dst[d + half] = x1 * c + x0 * s;
}

__global__ void rope_k_kernel(const float* qkv, const float* cos_c, const float* sin_c, const int* pos_ids, float* out_qkv, int n_tok, int H_q, int H_kv, int H_tot, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = D / 2;
    int total = n_tok * H_kv * half;
    if (idx >= total) return;
    int d = idx % half;
    int rem = idx / half;
    int hk = rem % H_kv;
    int t = rem / H_kv;
    int p = pos_ids[t];
    float c = cos_c[(size_t)p * half + d];
    float s = sin_c[(size_t)p * half + d];
    const float* src = qkv + ((size_t)t * H_tot + (H_q + hk)) * D;
    float* dst = out_qkv + ((size_t)t * H_tot + (H_q + hk)) * D;
    float x0 = src[d], x1 = src[d + half];
    dst[d] = x0 * c - x1 * s;
    dst[d + half] = x1 * c + x0 * s;
}

__global__ void copy_v_kernel(const float* qkv, float* out_qkv, int n_tok, int H_qk, int H_kv, int H_tot, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_tok * H_kv * D;
    if (idx >= total) return;
    int d = idx % D;
    int rem = idx / D;
    int hv = rem % H_kv;
    int t = rem / H_kv;
    out_qkv[((size_t)t * H_tot + (H_qk + hv)) * D + d] = qkv[((size_t)t * H_tot + (H_qk + hv)) * D + d];
}

void launch_fused_qkv_rope(
    const float* qkv, const float* cos_cache, const float* sin_cache, const int* pos_ids,
    float* out_qkv, int n_tok, int H_q, int H_kv, int D, cudaStream_t stream
) {
    int H_tot = H_q + 2 * H_kv;
    int half = D / 2;
    int tq = n_tok * H_q * half;
    int tk = n_tok * H_kv * half;
    int tv = n_tok * H_kv * D;
    rope_q_kernel<<<(tq + 255) / 256, 256, 0, stream>>>(qkv, cos_cache, sin_cache, pos_ids, out_qkv, n_tok, H_q, H_tot, D);
    rope_k_kernel<<<(tk + 255) / 256, 256, 0, stream>>>(qkv, cos_cache, sin_cache, pos_ids, out_qkv, n_tok, H_q, H_kv, H_tot, D);
    copy_v_kernel<<<(tv + 255) / 256, 256, 0, stream>>>(qkv, out_qkv, n_tok, H_q + H_kv, H_kv, H_tot, D);
}
