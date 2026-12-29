#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

template <int VEC>
__device__ __forceinline__ void apply_rope_pair(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    int p,
    bool is_rope,
    int d,
    int half
) {
    if (VEC == 4) {
        const float4 a = *reinterpret_cast<const float4*>(src + d);
        const float4 b = *reinterpret_cast<const float4*>(src + d + half);
        float4 y0;
        float4 y1;
        if (is_rope) {
            const size_t cs = (size_t)p * (size_t)half + (size_t)d;
            const float4 c = *reinterpret_cast<const float4*>(cos_cache + cs);
            const float4 s = *reinterpret_cast<const float4*>(sin_cache + cs);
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
    } else if (VEC == 2) {
        const float2 a = *reinterpret_cast<const float2*>(src + d);
        const float2 b = *reinterpret_cast<const float2*>(src + d + half);
        float2 y0;
        float2 y1;
        if (is_rope) {
            const size_t cs = (size_t)p * (size_t)half + (size_t)d;
            const float2 c = *reinterpret_cast<const float2*>(cos_cache + cs);
            const float2 s = *reinterpret_cast<const float2*>(sin_cache + cs);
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
            const size_t cs = (size_t)p * (size_t)half + (size_t)d;
            const float c = cos_cache[cs];
            const float s = sin_cache[cs];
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

// 2D-grid fast path when unit = half/VEC is a power of two: shift/mask only.
template <int VEC>
__global__ __launch_bounds__(256) void fused_qkv_rope_2d_shift(
    const float* __restrict__ qkv,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    const int* __restrict__ pos_ids,
    float* __restrict__ out_qkv,
    int H_tot,
    int H_qk,
    int half,
    int log2_unit,
    int unit_mask,
    int H_per_block
) {
    const int tid = threadIdx.x;
    const int du = tid & unit_mask;
    const int h_local = tid >> log2_unit;
    const int h = blockIdx.x * H_per_block + h_local;
    if (h >= H_tot) return;
    const int t = blockIdx.y;
    const int D = half << 1;
    const size_t off = ((size_t)t * (size_t)H_tot + (size_t)h) * (size_t)D;
    const float* src = qkv + off;
    float* dst = out_qkv + off;
    const int d = du * VEC;
    const bool is_rope = (h < H_qk);
    const int p = pos_ids[t];
    apply_rope_pair<VEC>(src, dst, cos_cache, sin_cache, p, is_rope, d, half);
}

// 2D-grid general path (single division by unit per thread).
template <int VEC>
__global__ __launch_bounds__(256) void fused_qkv_rope_2d_div(
    const float* __restrict__ qkv,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    const int* __restrict__ pos_ids,
    float* __restrict__ out_qkv,
    int H_tot,
    int H_qk,
    int half,
    int unit,
    int H_per_block
) {
    const int tid = threadIdx.x;
    const int du = tid % unit;
    const int h_local = tid / unit;
    const int h = blockIdx.x * H_per_block + h_local;
    if (h >= H_tot) return;
    const int t = blockIdx.y;
    const int D = half << 1;
    const size_t off = ((size_t)t * (size_t)H_tot + (size_t)h) * (size_t)D;
    const float* src = qkv + off;
    float* dst = out_qkv + off;
    const int d = du * VEC;
    const bool is_rope = (h < H_qk);
    const int p = pos_ids[t];
    apply_rope_pair<VEC>(src, dst, cos_cache, sin_cache, p, is_rope, d, half);
}

// Flat 1D fallback (safe for exotic shapes).
template <int VEC>
__global__ __launch_bounds__(256) void fused_qkv_rope_1d(
    const float* __restrict__ qkv,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    const int* __restrict__ pos_ids,
    float* __restrict__ out_qkv,
    int H_tot,
    int H_qk,
    int half,
    int total
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int unit = half / VEC;
    const int du = idx % unit;
    const int rem = idx / unit;
    const int h = rem % H_tot;
    const int t = rem / H_tot;
    const int D = half << 1;
    const size_t off = ((size_t)t * (size_t)H_tot + (size_t)h) * (size_t)D;
    const float* src = qkv + off;
    float* dst = out_qkv + off;
    const int d = du * VEC;
    const bool is_rope = (h < H_qk);
    const int p = pos_ids[t];
    apply_rope_pair<VEC>(src, dst, cos_cache, sin_cache, p, is_rope, d, half);
}

inline bool is_pow2_int(int x) { return (x > 0) && ((x & (x - 1)) == 0); }

inline int log2_int(int x) {
    int r = 0;
    while ((1 << r) < x) ++r;
    return r;
}

template <int VEC>
inline void launch_dispatch(
    const float* qkv, const float* cos_cache, const float* sin_cache,
    const int* pos_ids, float* out_qkv,
    int n_tok, int H_q, int H_kv, int D, cudaStream_t stream
) {
    const int H_tot = H_q + 2 * H_kv;
    const int H_qk = H_q + H_kv;
    const int half = D / 2;
    const int unit = half / VEC;
    if (unit <= 0) return;

    const int kBlock = 256;
    const bool can2d = (n_tok <= 65535) && (unit <= kBlock);

    if (can2d) {
        const int H_per_block = kBlock / unit;
        if (H_per_block >= 1) {
            const int blockDim = H_per_block * unit;
            const int gridx = (H_tot + H_per_block - 1) / H_per_block;
            dim3 grid(gridx, n_tok, 1);
            if (is_pow2_int(unit)) {
                const int log2_unit = log2_int(unit);
                const int unit_mask = unit - 1;
                fused_qkv_rope_2d_shift<VEC><<<grid, blockDim, 0, stream>>>(
                    qkv, cos_cache, sin_cache, pos_ids, out_qkv,
                    H_tot, H_qk, half, log2_unit, unit_mask, H_per_block
                );
            } else {
                fused_qkv_rope_2d_div<VEC><<<grid, blockDim, 0, stream>>>(
                    qkv, cos_cache, sin_cache, pos_ids, out_qkv,
                    H_tot, H_qk, half, unit, H_per_block
                );
            }
            return;
        }
    }

    const long long total_ll = (long long)n_tok * (long long)H_tot * (long long)unit;
    if (total_ll <= 0) return;
    const int total = (int)total_ll;
    const int grid = (total + kBlock - 1) / kBlock;
    fused_qkv_rope_1d<VEC><<<grid, kBlock, 0, stream>>>(
        qkv, cos_cache, sin_cache, pos_ids, out_qkv,
        H_tot, H_qk, half, total
    );
}

}  // namespace

void launch_fused_qkv_rope(
    const float* qkv, const float* cos_cache, const float* sin_cache, const int* pos_ids,
    float* out_qkv, int n_tok, int H_q, int H_kv, int D, cudaStream_t stream
) {
    if (n_tok <= 0 || (H_q + 2 * H_kv) <= 0 || D <= 0) return;
    const int half = D / 2;
    if (half <= 0) return;

    const uintptr_t bits =
        (uintptr_t)qkv | (uintptr_t)out_qkv |
        (uintptr_t)cos_cache | (uintptr_t)sin_cache;

    if ((half % 4) == 0 && (bits & 15u) == 0) {
        launch_dispatch<4>(qkv, cos_cache, sin_cache, pos_ids, out_qkv, n_tok, H_q, H_kv, D, stream);
    } else if ((half % 2) == 0 && (bits & 7u) == 0) {
        launch_dispatch<2>(qkv, cos_cache, sin_cache, pos_ids, out_qkv, n_tok, H_q, H_kv, D, stream);
    } else {
        launch_dispatch<1>(qkv, cos_cache, sin_cache, pos_ids, out_qkv, n_tok, H_q, H_kv, D, stream);
    }
}
