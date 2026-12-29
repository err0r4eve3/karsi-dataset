#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float4 relu_sqr4(float4 v) {
    v.x = (v.x > 0.0f) ? (v.x * v.x) : 0.0f;
    v.y = (v.y > 0.0f) ? (v.y * v.y) : 0.0f;
    v.z = (v.z > 0.0f) ? (v.z * v.z) : 0.0f;
    v.w = (v.w > 0.0f) ? (v.w * v.w) : 0.0f;
    return v;
}

static __global__ __launch_bounds__(256) void fused_mem_hc_micro_v3(
    // Stage 1: 2D strided copy (cpy_reps parallelized across blocks -> 0 barriers, 0 DCE)
    const char* __restrict__ cpy_src, char* __restrict__ cpy_dst,
    size_t w_elems, size_t total_cpy, size_t spitch, size_t dpitch,
    unsigned b1_per_rep, int cpy_mode, int w_shift,
    // Stage 2: Gather F32 -> F16 rows
    const float* __restrict__ gr_src, const int32_t* __restrict__ gr_idx, half* __restrict__ gr_dst,
    int ne00, int gr_vec8,
    // Stage 3: HyperConnections small-K matmul
    const half* __restrict__ hc_x_f16, const float* __restrict__ hc_y_f32, float* __restrict__ hc_dst_f32,
    int hc_K, int hc_M, int64_t hc_N, int hc_fast3x3,
    // Stage 4: ReLU^2 activation
    const float* __restrict__ ew_in, float* __restrict__ ew_out, int64_t ew_n, int ew_vec4,
    // Block range boundaries
    unsigned b1, unsigned b2, unsigned b3
) {
    __shared__ float sy[768]; // 3 KiB -> max occupancy across all stages
    const unsigned bid = blockIdx.x;
    const unsigned tid = threadIdx.x;

    // -------------------------------------------------------------------------
    // Stage 1: Parallelized vectorized 2D strided copy (0 barriers, 0 DCE)
    // -------------------------------------------------------------------------
    if (bid < b1) {
        const unsigned blk = bid % b1_per_rep;
        const size_t w_mask = w_elems - 1;
        const size_t stride = (size_t)b1_per_rep * 256;
        const size_t start = (size_t)blk * 256 + tid;

        if (cpy_mode == 0) {
            for (size_t idx = start; idx < total_cpy; idx += stride) {
                size_t row = (w_shift >= 0) ? (idx >> w_shift) : (idx / w_elems);
                size_t col = (w_shift >= 0) ? (idx & w_mask) : (idx - row * w_elems);
                reinterpret_cast<uint4*>(cpy_dst + row * dpitch)[col] =
                    reinterpret_cast<const uint4*>(cpy_src + row * spitch)[col];
            }
        } else if (cpy_mode == 1) {
            for (size_t idx = start; idx < total_cpy; idx += stride) {
                size_t row = (w_shift >= 0) ? (idx >> w_shift) : (idx / w_elems);
                size_t col = (w_shift >= 0) ? (idx & w_mask) : (idx - row * w_elems);
                reinterpret_cast<uint32_t*>(cpy_dst + row * dpitch)[col] =
                    reinterpret_cast<const uint32_t*>(cpy_src + row * spitch)[col];
            }
        } else {
            for (size_t idx = start; idx < total_cpy; idx += stride) {
                size_t row = idx / w_elems;
                size_t col = idx - row * w_elems;
                cpy_dst[row * dpitch + col] = cpy_src[row * spitch + col];
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Stage 2: Vectorized Gather F32 -> F16 rows
    // -------------------------------------------------------------------------
    const unsigned b12 = b1 + b2;
    if (bid < b12) {
        const unsigned i10 = bid - b1;
        const int i01 = gr_idx[i10];
        const float* __restrict__ srow = gr_src + (size_t)i01 * (size_t)ne00;
        half* __restrict__ drow = gr_dst + (size_t)i10 * (size_t)ne00;

        if (gr_vec8) {
            const float4* __restrict__ s4 = reinterpret_cast<const float4*>(srow);
            uint4* __restrict__ d16 = reinterpret_cast<uint4*>(drow);
            const int v_end = ne00 >> 3;
            for (int v = (int)tid; v < v_end; v += 256) {
                float4 a = s4[v * 2];
                float4 b = s4[v * 2 + 1];
                half2 h0 = __float22half2_rn(make_float2(a.x, a.y));
                half2 h1 = __float22half2_rn(make_float2(a.z, a.w));
                half2 h2 = __float22half2_rn(make_float2(b.x, b.y));
                half2 h3 = __float22half2_rn(make_float2(b.z, b.w));
                uint4 out;
                out.x = *reinterpret_cast<const uint32_t*>(&h0);
                out.y = *reinterpret_cast<const uint32_t*>(&h1);
                out.z = *reinterpret_cast<const uint32_t*>(&h2);
                out.w = *reinterpret_cast<const uint32_t*>(&h3);
                d16[v] = out;
            }
        } else {
            for (int i00 = (int)tid; i00 < ne00; i00 += 256) {
                drow[i00] = __float2half(srow[i00]);
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Stage 3: HyperConnections small-K matmul (3 KiB SMEM, 2-barrier 3x3)
    // -------------------------------------------------------------------------
    const unsigned b123 = b12 + b3;
    if (bid < b123) {
        const unsigned blk3 = bid - b12;
        const int64_t n_base = (int64_t)blk3 * 256;

        if (hc_fast3x3) {
            const float x00 = __half2float(hc_x_f16[0]);
            const float x01 = __half2float(hc_x_f16[1]);
            const float x02 = __half2float(hc_x_f16[2]);
            const float x10 = __half2float(hc_x_f16[3]);
            const float x11 = __half2float(hc_x_f16[4]);
            const float x12 = __half2float(hc_x_f16[5]);
            const float x20 = __half2float(hc_x_f16[6]);
            const float x21 = __half2float(hc_x_f16[7]);
            const float x22 = __half2float(hc_x_f16[8]);

            if (n_base + 256 <= hc_N) {
                if (tid < 192) {
                    reinterpret_cast<float4*>(sy)[tid] =
                        reinterpret_cast<const float4*>(hc_y_f32 + n_base * 3)[tid];
                }
                __syncthreads();

                const int idx = (int)tid * 3;
                const float y0 = sy[idx + 0];
                const float y1 = sy[idx + 1];
                const float y2 = sy[idx + 2];

                sy[idx + 0] = fmaf(x02, y2, fmaf(x01, y1, x00 * y0));
                sy[idx + 1] = fmaf(x12, y2, fmaf(x11, y1, x10 * y0));
                sy[idx + 2] = fmaf(x22, y2, fmaf(x21, y1, x20 * y0));
                __syncthreads();

                if (tid < 192) {
                    reinterpret_cast<float4*>(hc_dst_f32 + n_base * 3)[tid] =
                        reinterpret_cast<const float4*>(sy)[tid];
                }
            } else {
                const int64_t n = n_base + tid;
                if (n < hc_N) {
                    const float y0 = hc_y_f32[n * 3 + 0];
                    const float y1 = hc_y_f32[n * 3 + 1];
                    const float y2 = hc_y_f32[n * 3 + 2];
                    hc_dst_f32[n * 3 + 0] = fmaf(x02, y2, fmaf(x01, y1, x00 * y0));
                    hc_dst_f32[n * 3 + 1] = fmaf(x12, y2, fmaf(x11, y1, x10 * y0));
                    hc_dst_f32[n * 3 + 2] = fmaf(x22, y2, fmaf(x21, y1, x20 * y0));
                }
            }
        } else {
            // General K, M fallback (zero stack arrays!)
            const int mk = hc_M * hc_K;
            if (mk <= 768) {
                for (int i = (int)tid; i < mk; i += 256) {
                    sy[i] = __half2float(hc_x_f16[i]);
                }
                __syncthreads();
            }
            const int64_t n = n_base + tid;
            if (n < hc_N) {
                for (int m = 0; m < hc_M; ++m) {
                    float acc = 0.0f;
                    for (int k = 0; k < hc_K; ++k) {
                        float xv = (mk <= 768) ? sy[m * hc_K + k] : __half2float(hc_x_f16[m * hc_K + k]);
                        acc = fmaf(xv, hc_y_f32[n * hc_K + k], acc);
                    }
                    hc_dst_f32[n * hc_M + m] = acc;
                }
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Stage 4: Vectorized ReLU^2 activation (ILP=2 float4 per thread)
    // -------------------------------------------------------------------------
    const unsigned blk4 = bid - b123;
    if (ew_vec4) {
        const int64_t n4 = ew_n >> 2;
        const int64_t base4 = (int64_t)blk4 * 512 + tid;
        const float4* __restrict__ in4 = reinterpret_cast<const float4*>(ew_in);
        float4* __restrict__ out4 = reinterpret_cast<float4*>(ew_out);

        if (base4 + 256 < n4) {
            float4 v0 = in4[base4];
            float4 v1 = in4[base4 + 256];
            out4[base4] = relu_sqr4(v0);
            out4[base4 + 256] = relu_sqr4(v1);
        } else {
            if (base4 < n4) out4[base4] = relu_sqr4(in4[base4]);
            if (base4 + 256 < n4) out4[base4 + 256] = relu_sqr4(in4[base4 + 256]);
        }
        if (blk4 == 0) {
            const int64_t idx = (n4 << 2) + tid;
            if (idx < ew_n) {
                float v = ew_in[idx];
                ew_out[idx] = (v > 0.0f) ? (v * v) : 0.0f;
            }
        }
    } else {
        const int64_t i = (int64_t)blk4 * 256 + tid;
        if (i < ew_n) {
            float v = ew_in[i];
            ew_out[i] = (v > 0.0f) ? (v * v) : 0.0f;
        }
    }
}

void launch_mem_hc_micro_xcore(
    const char* cpy_src, char* cpy_dst, size_t width_bytes, size_t height, size_t spitch, size_t dpitch, int cpy_reps,
    const float* gr_src, const int32_t* gr_idx, float* gr_f16_as_f32_out, void* gr_f16_buf, int ne00, int n_src_rows, int n_idx,
    const half* hc_x_f16, const float* hc_y_f32, float* hc_dst_f32, int hc_K, int hc_M, int64_t hc_N,
    const float* ew_in, float* ew_relusqr_out, int64_t ew_n,
    cudaStream_t stream
) {
    (void)n_src_rows; (void)gr_f16_as_f32_out;

    // Stage 1 setup: parallelize cpy_reps across blocks
    int cpy_mode = 2;
    size_t w_elems = width_bytes;
    uintptr_t cpy_align = (uintptr_t)cpy_src | (uintptr_t)cpy_dst | width_bytes | spitch | dpitch;
    if ((cpy_align & 15) == 0) {
        cpy_mode = 0;
        w_elems = width_bytes >> 4;
    } else if ((cpy_align & 3) == 0) {
        cpy_mode = 1;
        w_elems = width_bytes >> 2;
    }
    int w_shift = -1;
    if (w_elems > 0 && (w_elems & (w_elems - 1)) == 0) {
        w_shift = __builtin_ctzll(w_elems);
    }
    size_t total_cpy = (cpy_reps > 0 && height > 0 && w_elems > 0) ? (height * w_elems) : 0;
    unsigned b1_per_rep = 1;
    unsigned b1 = 0;
    if (total_cpy > 0) {
        size_t nb = (total_cpy + 255) >> 8;
        b1_per_rep = (unsigned)(nb > 4096 ? 4096 : nb);
        b1 = b1_per_rep * (unsigned)cpy_reps;
    }

    // Stage 2 setup
    half* d_f16 = reinterpret_cast<half*>(gr_f16_buf);
    int gr_vec8 = ((((uintptr_t)gr_src | (uintptr_t)gr_f16_buf) & 15) == 0 && (ne00 & 7) == 0) ? 1 : 0;
    unsigned b2 = (n_idx > 0 && ne00 > 0) ? (unsigned)n_idx : 0u;

    // Stage 3 setup
    int hc_fast3x3 = (hc_K == 3 && hc_M == 3 && ((((uintptr_t)hc_y_f32 | (uintptr_t)hc_dst_f32) & 15) == 0)) ? 1 : 0;
    unsigned b3 = (hc_N > 0) ? (unsigned)((hc_N + 255) / 256) : 0u;

    // Stage 4 setup
    int ew_vec4 = ((((uintptr_t)ew_in | (uintptr_t)ew_relusqr_out) & 15) == 0) ? 1 : 0;
    unsigned b4 = 0;
    if (ew_n > 0) {
        if (ew_vec4) {
            int64_t n4 = ew_n >> 2;
            b4 = (unsigned)((n4 + 511) / 512);
            if (b4 == 0) b4 = 1;
        } else {
            b4 = (unsigned)((ew_n + 255) / 256);
        }
    }

    unsigned total_blocks = b1 + b2 + b3 + b4;
    if (total_blocks == 0) return;

    fused_mem_hc_micro_v3<<<total_blocks, 256, 0, stream>>>(
        cpy_src, cpy_dst, w_elems, total_cpy, spitch, dpitch, b1_per_rep, cpy_mode, w_shift,
        gr_src, gr_idx, d_f16, ne00, gr_vec8,
        hc_x_f16, hc_y_f32, hc_dst_f32, hc_K, hc_M, hc_N, hc_fast3x3,
        ew_in, ew_relusqr_out, ew_n, ew_vec4,
        b1, b2, b3
    );
}
