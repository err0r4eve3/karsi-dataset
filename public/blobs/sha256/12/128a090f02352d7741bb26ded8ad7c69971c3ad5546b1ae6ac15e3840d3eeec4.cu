#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

template <int VEC>
__global__ __launch_bounds__(256) void fused_qkv_rope_vec_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    const int* __restrict__ pos_ids,
    float* __restrict__ out_qkv,
    int n_tok,
    int H_qk,
    int H_tot,
    int half,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int unit = half / VEC;
    const int du = idx % unit;
    const int rem = idx / unit;
    const int h = rem % H_tot;
    const int t = rem / H_tot;
    const int d = du * VEC;
    const int D = half * 2;

    const size_t off = ((size_t)t * (size_t)H_tot + (size_t)h) * (size_t)D;
    const float* src = qkv + off;
    float* dst = out_qkv + off;

    const bool is_rope = (h < H_qk);

    if constexpr (VEC == 4) {
        const float4 a = *reinterpret_cast<const float4*>(src + d);
        const float4 b = *reinterpret_cast<const float4*>(src + d + half);
        float4 y0;
        float4 y1;

        if (is_rope) {
            const int p = pos_ids[t];
            const size_t cs_off = (size_t)p * (size_t)half + (size_t)d;
            const float4 c = *reinterpret_cast<const float4*>(cos_cache + cs_off);
            const float4 s = *reinterpret_cast<const float4*>(sin_cache + cs_off);

            y0.x = a.x * c.x - b.x * s.x;
            y0.y = a.y * c.y - b.y * s.y;
            y0.z = a.z * c.z - b.z * s.z;
            y0.w = a.w * c.w - b.w * s.w;

            y1.x = b.x * c.x + a.x * s.x;
            y1.y = b.y * c.y + a.y * s.y;
            y1.z = b.z * c.z + a.z * s.z;
            y1.w = b.w * c.w + a.w * s.w;
        } else {
            y0 = a;
            y1 = b;
        }

        *reinterpret_cast<float4*>(dst + d) = y0;
        *reinterpret_cast<float4*>(dst + d + half) = y1;
    } else if constexpr (VEC == 2) {
        const float2 a = *reinterpret_cast<const float2*>(src + d);
        const float2 b = *reinterpret_cast<const float2*>(src + d + half);
        float2 y0;
        float2 y1;

        if (is_rope) {
            const int p = pos_ids[t];
            const size_t cs_off = (size_t)p * (size_t)half + (size_t)d;
            const float2 c = *reinterpret_cast<const float2*>(cos_cache + cs_off);
            const float2 s = *reinterpret_cast<const float2*>(sin_cache + cs_off);

            y0.x = a.x * c.x - b.x * s.x;
            y0.y = a.y * c.y - b.y * s.y;

            y1.x = b.x * c.x + a.x * s.x;
            y1.y = b.y * c.y + a.y * s.y;
        } else {
            y0 = a;
            y1 = b;
        }

        *reinterpret_cast<float2*>(dst + d) = y0;
        *reinterpret_cast<float2*>(dst + d + half) = y1;
    } else {
        const float a = src[d];
        const float b = src[d + half];
        float y0;
        float y1;

        if (is_rope) {
            const int p = pos_ids[t];
            const size_t cs_off = (size_t)p * (size_t)half + (size_t)d;
            const float c = cos_cache[cs_off];
            const float s = sin_cache[cs_off];

            y0 = a * c - b * s;
            y1 = b * c + a * s;
        } else {
            y0 = a;
            y1 = b;
        }

        dst[d] = y0;
        dst[d + half] = y1;
    }
}

}  // namespace

void launch_fused_qkv_rope(
    const float* qkv, const float* cos_cache, const float* sin_cache, const int* pos_ids,
    float* out_qkv, int n_tok, int H_q, int H_kv, int D, cudaStream_t stream
) {
    const int H_tot = H_q + 2 * H_kv;
    if (n_tok <= 0 || H_tot <= 0 || D <= 0) return;

    const int half = D / 2;
    if (half <= 0) return;

    const int H_qk = H_q + H_kv;
    const int block = 256;

    const uintptr_t ptr_bits =
        (uintptr_t)qkv | (uintptr_t)out_qkv | (uintptr_t)cos_cache | (uintptr_t)sin_cache;

    if ((half % 4) == 0 && (ptr_bits & 15u) == 0) {
        const int unit = half / 4;
        const long long total_ll = (long long)n_tok * (long long)H_tot * (long long)unit;
        if (total_ll <= 0) return;
        const int total = (int)total_ll;
        const int grid = (total + block - 1) / block;
        fused_qkv_rope_vec_kernel<4><<<grid, block, 0, stream>>>(
            qkv, cos_cache, sin_cache, pos_ids, out_qkv,
            n_tok, H_qk, H_tot, half, total
        );
    } else if ((half % 2) == 0 && (ptr_bits & 7u) == 0) {
        const int unit = half / 2;
        const long long total_ll = (long long)n_tok * (long long)H_tot * (long long)unit;
        if (total_ll <= 0) return;
        const int total = (int)total_ll;
        const int grid = (total + block - 1) / block;
        fused_qkv_rope_vec_kernel<2><<<grid, block, 0, stream>>>(
            qkv, cos_cache, sin_cache, pos_ids, out_qkv,
            n_tok, H_qk, H_tot, half, total
        );
    } else {
        const int unit = half;
        const long long total_ll = (long long)n_tok * (long long)H_tot * (long long)unit;
        if (total_ll <= 0) return;
        const int total = (int)total_ll;
        const int grid = (total + block - 1) / block;
        fused_qkv_rope_vec_kernel<1><<<grid, block, 0, stream>>>(
            qkv, cos_cache, sin_cache, pos_ids, out_qkv,
            n_tok, H_qk, H_tot, half, total
        );
    }
}
