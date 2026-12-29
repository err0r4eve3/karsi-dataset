// Step 6: Unrolled 3-head software-pipelined float4 preloading for H_tot=48, H_qk=40 (Cases 4-6)
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

__global__ __launch_bounds__(512) void fused_qkv_rope_fallback_kernel(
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
    int wid = tid >> 6;
    int lane = tid & 63;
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

__global__ __launch_bounds__(64) void fused_qkv_rope_f4_small_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ cos_c,
    const float* __restrict__ sin_c,
    const int* __restrict__ pos_ids,
    float* __restrict__ out_qkv,
    int n_tok, int H_qk, int H_tot
) {
    int h = blockIdx.x * 4 + (threadIdx.x >> 4);
    int t = blockIdx.y;
    if (h >= H_tot || t >= n_tok) return;

    int d4 = threadIdx.x & 15;
    const float4* src_f4 = reinterpret_cast<const float4*>(qkv + ((size_t)t * H_tot + h) * 128);
    float4* dst_f4 = reinterpret_cast<float4*>(out_qkv + ((size_t)t * H_tot + h) * 128);

    float4 x0 = src_f4[d4];
    float4 x1 = src_f4[16 + d4];

    if (h < H_qk) {
        int p = pos_ids[t];
        const float4* cc_f4 = reinterpret_cast<const float4*>(cos_c + (size_t)p * 64);
        const float4* ss_f4 = reinterpret_cast<const float4*>(sin_c + (size_t)p * 64);
        float4 c = cc_f4[d4];
        float4 s = ss_f4[d4];
        dst_f4[d4] = make_float4(
            x0.x * c.x - x1.x * s.x,
            x0.y * c.y - x1.y * s.y,
            x0.z * c.z - x1.z * s.z,
            x0.w * c.w - x1.w * s.w
        );
        dst_f4[16 + d4] = make_float4(
            x1.x * c.x + x0.x * s.x,
            x1.y * c.y + x0.y * s.y,
            x1.z * c.z + x0.z * s.z,
            x1.w * c.w + x0.w * s.w
        );
    } else {
        dst_f4[d4] = x0;
        dst_f4[16 + d4] = x1;
    }
}

// Specialized fast path for H_tot=48, H_qk=40: issue all 6 float4 QKV loads in parallel before compute
__global__ __launch_bounds__(256) void fused_qkv_rope_f4_48h_pipe_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ cos_c,
    const float* __restrict__ sin_c,
    const int* __restrict__ pos_ids,
    float* __restrict__ out_qkv,
    int n_tok
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;

    int tid = threadIdx.x;
    int d4 = tid & 15;
    int h0 = tid >> 4; // 0..15

    int p = pos_ids[t];
    const float4* cc_f4 = reinterpret_cast<const float4*>(cos_c + (size_t)p * 64);
    const float4* ss_f4 = reinterpret_cast<const float4*>(sin_c + (size_t)p * 64);
    const float* tok_in = qkv + (size_t)t * 48 * 128;
    float* tok_out = out_qkv + (size_t)t * 48 * 128;

    const float4* s0 = reinterpret_cast<const float4*>(tok_in + (size_t)h0 * 128);
    const float4* s1 = reinterpret_cast<const float4*>(tok_in + (size_t)(h0 + 16) * 128);
    const float4* s2 = reinterpret_cast<const float4*>(tok_in + (size_t)(h0 + 32) * 128);

    float4 c = cc_f4[d4];
    float4 s = ss_f4[d4];
    float4 x0a = s0[d4], x1a = s0[16 + d4];
    float4 x0b = s1[d4], x1b = s1[16 + d4];
    float4 x0c = s2[d4], x1c = s2[16 + d4];

    float4* o0 = reinterpret_cast<float4*>(tok_out + (size_t)h0 * 128);
    float4* o1 = reinterpret_cast<float4*>(tok_out + (size_t)(h0 + 16) * 128);
    float4* o2 = reinterpret_cast<float4*>(tok_out + (size_t)(h0 + 32) * 128);

    o0[d4] = make_float4(x0a.x * c.x - x1a.x * s.x, x0a.y * c.y - x1a.y * s.y, x0a.z * c.z - x1a.z * s.z, x0a.w * c.w - x1a.w * s.w);
    o0[16 + d4] = make_float4(x1a.x * c.x + x0a.x * s.x, x1a.y * c.y + x0a.y * s.y, x1a.z * c.z + x0a.z * s.z, x1a.w * c.w + x0a.w * s.w);

    o1[d4] = make_float4(x0b.x * c.x - x1b.x * s.x, x0b.y * c.y - x1b.y * s.y, x0b.z * c.z - x1b.z * s.z, x0b.w * c.w - x1b.w * s.w);
    o1[16 + d4] = make_float4(x1b.x * c.x + x0b.x * s.x, x1b.y * c.y + x0b.y * s.y, x1b.z * c.z + x0b.z * s.z, x1b.w * c.w + x0b.w * s.w);

    if (h0 < 8) {
        o2[d4] = make_float4(x0c.x * c.x - x1c.x * s.x, x0c.y * c.y - x1c.y * s.y, x0c.z * c.z - x1c.z * s.z, x0c.w * c.w - x1c.w * s.w);
        o2[16 + d4] = make_float4(x1c.x * c.x + x0c.x * s.x, x1c.y * c.y + x0c.y * s.y, x1c.z * c.z + x0c.z * s.z, x1c.w * c.w + x0c.w * s.w);
    } else {
        o2[d4] = x0c;
        o2[16 + d4] = x1c;
    }
}

__global__ __launch_bounds__(256) void fused_qkv_rope_f4_large_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ cos_c,
    const float* __restrict__ sin_c,
    const int* __restrict__ pos_ids,
    float* __restrict__ out_qkv,
    int n_tok, int H_qk, int H_tot
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;

    int tid = threadIdx.x;
    int d4 = tid & 15;
    int h_local = tid >> 4;

    int p = pos_ids[t];
    const float4* cc_f4 = reinterpret_cast<const float4*>(cos_c + (size_t)p * 64);
    const float4* ss_f4 = reinterpret_cast<const float4*>(sin_c + (size_t)p * 64);
    float4 c = cc_f4[d4];
    float4 s = ss_f4[d4];

    const float* tok_in = qkv + (size_t)t * H_tot * 128;
    float* tok_out = out_qkv + (size_t)t * H_tot * 128;

    for (int h_base = 0; h_base < H_tot; h_base += 16) {
        int h = h_base + h_local;
        if (h < H_tot) {
            const float4* src_f4 = reinterpret_cast<const float4*>(tok_in + (size_t)h * 128);
            float4* dst_f4 = reinterpret_cast<float4*>(tok_out + (size_t)h * 128);
            float4 x0 = src_f4[d4];
            float4 x1 = src_f4[16 + d4];
            if (h < H_qk) {
                dst_f4[d4] = make_float4(
                    x0.x * c.x - x1.x * s.x,
                    x0.y * c.y - x1.y * s.y,
                    x0.z * c.z - x1.z * s.z,
                    x0.w * c.w - x1.w * s.w
                );
                dst_f4[16 + d4] = make_float4(
                    x1.x * c.x + x0.x * s.x,
                    x1.y * c.y + x0.y * s.y,
                    x1.z * c.z + x0.z * s.z,
                    x1.w * c.w + x0.w * s.w
                );
            } else {
                dst_f4[d4] = x0;
                dst_f4[16 + d4] = x1;
            }
        }
    }
}

void launch_fused_qkv_rope(
    const float* qkv, const float* cos_cache, const float* sin_cache, const int* pos_ids,
    float* out_qkv, int n_tok, int H_q, int H_kv, int D, cudaStream_t stream
) {
    int H_qk = H_q + H_kv;
    int H_tot = H_q + 2 * H_kv;
    bool aligned16 = ((((uintptr_t)qkv | (uintptr_t)cos_cache | (uintptr_t)sin_cache | (uintptr_t)out_qkv) & 15u) == 0);
    if (aligned16 && D == 128 && (H_tot % 4 == 0)) {
        if (n_tok < 32) {
            dim3 grid(H_tot / 4, n_tok);
            fused_qkv_rope_f4_small_kernel<<<grid, 64, 0, stream>>>(
                qkv, cos_cache, sin_cache, pos_ids, out_qkv, n_tok, H_qk, H_tot
            );
        } else if (H_tot == 48 && H_qk == 40) {
            fused_qkv_rope_f4_48h_pipe_kernel<<<n_tok, 256, 0, stream>>>(
                qkv, cos_cache, sin_cache, pos_ids, out_qkv, n_tok
            );
        } else {
            fused_qkv_rope_f4_large_kernel<<<n_tok, 256, 0, stream>>>(
                qkv, cos_cache, sin_cache, pos_ids, out_qkv, n_tok, H_qk, H_tot
            );
        }
    } else {
        size_t smem_bytes = (size_t)D * sizeof(float);
        fused_qkv_rope_fallback_kernel<<<n_tok, 512, smem_bytes, stream>>>(
            qkv, cos_cache, sin_cache, pos_ids, out_qkv, n_tok, H_q, H_kv, D
        );
    }
}
