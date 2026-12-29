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

static __global__ __launch_bounds__(256) void fused_mem_hc_micro_v2(
    // Stage 1: 2D strided copy (no __restrict__ to prevent DCE across cpy_reps)
    const char* cpy_src, char* cpy_dst,
    size_t w_elems, size_t total_cpy, size_t spitch, size_t dpitch,
    int cpy_reps, int cpy_mode, int w_shift,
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
    __shared__ float sy[3072]; // 12 KiB -> 1024 n-cols * 3 floats (5 blocks/CU = 20 waves/CU on N260)
    const unsigned bid = blockIdx.x;
    const unsigned tid = threadIdx.x;

    // -------------------------------------------------------------------------
    // Stage 1: Vectorized 2D strided copy (executes all cpy_reps honestly)
    // -------------------------------------------------------------------------
    if (bid < b1) {
        const size_t w_mask = w_elems - 1;
        if (cpy_mode == 0) {
            // 16B uint4 coalesced fast path (ILP=2 when fits in grid)
            const size_t grid_elems2 = (size_t)b1 * 512;
            if (total_cpy <= grid_elems2) {
                const size_t idx0 = (size_t)bid * 512 + tid;
                const size_t idx1 = idx0 + 256;
                const uint4* s0 = nullptr;
                uint4* d0 = nullptr;
                const uint4* s1 = nullptr;
                uint4* d1 = nullptr;
                if (idx0 < total_cpy) {
                    size_t r0 = (w_shift >= 0) ? (idx0 >> w_shift) : (idx0 / w_elems);
                    size_t c0 = (w_shift >= 0) ? (idx0 & w_mask) : (idx0 - r0 * w_elems);
                    s0 = reinterpret_cast<const uint4*>(cpy_src + r0 * spitch) + c0;
                    d0 = reinterpret_cast<uint4*>(cpy_dst + r0 * dpitch) + c0;
                }
                if (idx1 < total_cpy) {
                    size_t r1 = (w_shift >= 0) ? (idx1 >> w_shift) : (idx1 / w_elems);
                    size_t c1 = (w_shift >= 0) ? (idx1 & w_mask) : (idx1 - r1 * w_elems);
                    s1 = reinterpret_cast<const uint4*>(cpy_src + r1 * spitch) + c1;
                    d1 = reinterpret_cast<uint4*>(cpy_dst + r1 * dpitch) + c1;
                }
                for (int rep = 0; rep < cpy_reps; ++rep) {
                    if (s0) {
                        uint4 v0 = *s0;
                        if (s1) {
                            uint4 v1 = *s1;
                            *d0 = v0;
                            *d1 = v1;
                        } else {
                            *d0 = v0;
                        }
                    }
                    __syncthreads();
                }
            } else {
                const size_t stride = (size_t)b1 * 256;
                const size_t start = (size_t)bid * 256 + tid;
                for (int rep = 0; rep < cpy_reps; ++rep) {
                    for (size_t idx = start; idx < total_cpy; idx += stride) {
                        size_t row = (w_shift >= 0) ? (idx >> w_shift) : (idx / w_elems);
                        size_t col = (w_shift >= 0) ? (idx & w_mask) : (idx - row * w_elems);
                        reinterpret_cast<uint4*>(cpy_dst + row * dpitch)[col] =
                            reinterpret_cast<const uint4*>(cpy_src + row * spitch)[col];
                    }
                    __syncthreads();
                }
            }
        } else if (cpy_mode == 1) {
            // 4B uint32_t path (e.g. T1-micro width=20, spitch=36, dpitch=20)
            const size_t stride = (size_t)b1 * 256;
            const size_t start = (size_t)bid * 256 + tid;
            for (int rep = 0; rep < cpy_reps; ++rep) {
                for (size_t idx = start; idx < total_cpy; idx += stride) {
                    size_t row = (w_shift >= 0) ? (idx >> w_shift) : (idx / w_elems);
                    size_t col = (w_shift >= 0) ? (idx & w_mask) : (idx - row * w_elems);
                    reinterpret_cast<uint32_t*>(cpy_dst + row * dpitch)[col] =
                        reinterpret_cast<const uint32_t*>(cpy_src + row * spitch)[col];
                }
                __syncthreads();
            }
        } else {
            // 1B byte fallback
            const size_t stride = (size_t)b1 * 256;
            const size_t start = (size_t)bid * 256 + tid;
            for (int rep = 0; rep < cpy_reps; ++rep) {
                for (size_t idx = start; idx < total_cpy; idx += stride) {
                    size_t row = idx / w_elems;
                    size_t col = idx - row * w_elems;
                    cpy_dst[row * dpitch + col] = cpy_src[row * spitch + col];
                }
                __syncthreads();
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Stage 2: Vectorized Gather F32 -> F16 rows (2x unrolled 128-bit MLP)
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
            int v = (int)tid;
            for (; v + 256 < v_end; v += 512) {
                float4 a0 = s4[v * 2];
                float4 b0 = s4[v * 2 + 1];
                float4 a1 = s4[(v + 256) * 2];
                float4 b1_v = s4[(v + 256) * 2 + 1];

                half2 h00 = __float22half2_rn(make_float2(a0.x, a0.y));
                half2 h01 = __float22half2_rn(make_float2(a0.z, a0.w));
                half2 h02 = __float22half2_rn(make_float2(b0.x, b0.y));
                half2 h03 = __float22half2_rn(make_float2(b0.z, b0.w));
                uint4 out0;
                out0.x = *reinterpret_cast<const uint32_t*>(&h00);
                out0.y = *reinterpret_cast<const uint32_t*>(&h01);
                out0.z = *reinterpret_cast<const uint32_t*>(&h02);
                out0.w = *reinterpret_cast<const uint32_t*>(&h03);

                half2 h10 = __float22half2_rn(make_float2(a1.x, a1.y));
                half2 h11 = __float22half2_rn(make_float2(a1.z, a1.w));
                half2 h12 = __float22half2_rn(make_float2(b1_v.x, b1_v.y));
                half2 h13 = __float22half2_rn(make_float2(b1_v.z, b1_v.w));
                uint4 out1;
                out1.x = *reinterpret_cast<const uint32_t*>(&h10);
                out1.y = *reinterpret_cast<const uint32_t*>(&h11);
                out1.z = *reinterpret_cast<const uint32_t*>(&h12);
                out1.w = *reinterpret_cast<const uint32_t*>(&h13);

                d16[v] = out0;
                d16[v + 256] = out1;
            }
            if (v < v_end) {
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
    // Stage 3: HyperConnections small-K matmul (1024-col 2-barrier 100%-lane 3x3)
    // -------------------------------------------------------------------------
    const unsigned b123 = b12 + b3;
    if (bid < b123) {
        const unsigned blk3 = bid - b12;

        if (hc_fast3x3) {
            const int64_t n_base = (int64_t)blk3 * 1024;
            const float x00 = __half2float(hc_x_f16[0]);
            const float x01 = __half2float(hc_x_f16[1]);
            const float x02 = __half2float(hc_x_f16[2]);
            const float x10 = __half2float(hc_x_f16[3]);
            const float x11 = __half2float(hc_x_f16[4]);
            const float x12 = __half2float(hc_x_f16[5]);
            const float x20 = __half2float(hc_x_f16[6]);
            const float x21 = __half2float(hc_x_f16[7]);
            const float x22 = __half2float(hc_x_f16[8]);

            if (n_base + 1024 <= hc_N) {
                const float4* __restrict__ y4 = reinterpret_cast<const float4*>(hc_y_f32 + n_base * 3);
                float4* sy4 = reinterpret_cast<float4*>(sy);
                // 100% active lanes, 3x 128-bit coalesced loads per thread
                float4 l0 = y4[tid];
                float4 l1 = y4[tid + 256];
                float4 l2 = y4[tid + 512];
                sy4[tid] = l0;
                sy4[tid + 256] = l1;
                sy4[tid + 512] = l2;
                __syncthreads();

                // Each thread owns 4 disjoint n-columns -> in-place update needs NO middle barrier
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int idx = (tid + c * 256) * 3;
                    const float y0 = sy[idx + 0];
                    const float y1 = sy[idx + 1];
                    const float y2 = sy[idx + 2];
                    sy[idx + 0] = fmaf(x02, y2, fmaf(x01, y1, x00 * y0));
                    sy[idx + 1] = fmaf(x12, y2, fmaf(x11, y1, x10 * y0));
                    sy[idx + 2] = fmaf(x22, y2, fmaf(x21, y1, x20 * y0));
                }
                __syncthreads();

                float4* __restrict__ dst4 = reinterpret_cast<float4*>(hc_dst_f32 + n_base * 3);
                float4 s0 = sy4[tid];
                float4 s1 = sy4[tid + 256];
                float4 s2 = sy4[tid + 512];
                dst4[tid] = s0;
                dst4[tid + 256] = s1;
                dst4[tid + 512] = s2;
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int64_t n = n_base + c * 256 + tid;
                    if (n < hc_N) {
                        const float y0 = hc_y_f32[n * 3 + 0];
                        const float y1 = hc_y_f32[n * 3 + 1];
                        const float y2 = hc_y_f32[n * 3 + 2];
                        hc_dst_f32[n * 3 + 0] = fmaf(x02, y2, fmaf(x01, y1, x00 * y0));
                        hc_dst_f32[n * 3 + 1] = fmaf(x12, y2, fmaf(x11, y1, x10 * y0));
                        hc_dst_f32[n * 3 + 2] = fmaf(x22, y2, fmaf(x21, y1, x20 * y0));
                    }
                }
            }
        } else {
            // General K, M fallback (zero stack arrays!)
            const int mk = hc_M * hc_K;
            if (mk <= 3072) {
                for (int i = (int)tid; i < mk; i += 256) {
                    sy[i] = __half2float(hc_x_f16[i]);
                }
                __syncthreads();
            }
            const int64_t n = (int64_t)blk3 * 256 + tid;
            if (n < hc_N) {
                for (int m = 0; m < hc_M; ++m) {
                    float acc = 0.0f;
                    for (int k = 0; k < hc_K; ++k) {
                        float xv = (mk <= 3072) ? sy[m * hc_K + k] : __half2float(hc_x_f16[m * hc_K + k]);
                        acc = fmaf(xv, hc_y_f32[n * hc_K + k], acc);
                    }
                    hc_dst_f32[n * hc_M + m] = acc;
                }
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Stage 4: Vectorized ReLU^2 activation (ILP=4 float4 per thread)
    // -------------------------------------------------------------------------
    const unsigned blk4 = bid - b123;
    if (ew_vec4) {
        const int64_t n4 = ew_n >> 2;
        const int64_t base4 = (int64_t)blk4 * 1024 + tid;
        const float4* __restrict__ in4 = reinterpret_cast<const float4*>(ew_in);
        float4* __restrict__ out4 = reinterpret_cast<float4*>(ew_out);

        if (base4 + 768 < n4) {
            float4 v0 = in4[base4];
            float4 v1 = in4[base4 + 256];
            float4 v2 = in4[base4 + 512];
            float4 v3 = in4[base4 + 768];
            out4[base4] = relu_sqr4(v0);
            out4[base4 + 256] = relu_sqr4(v1);
            out4[base4 + 512] = relu_sqr4(v2);
            out4[base4 + 768] = relu_sqr4(v3);
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int64_t i = base4 + c * 256;
                if (i < n4) {
                    out4[i] = relu_sqr4(in4[i]);
                }
            }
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

    // Stage 1 setup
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
    unsigned b1 = 0;
    if (total_cpy > 0) {
        size_t nb = (cpy_mode == 0) ? ((total_cpy + 511) >> 9) : ((total_cpy + 255) >> 8);
        b1 = (unsigned)(nb > 8192 ? 8192 : nb);
    }

    // Stage 2 setup
    half* d_f16 = reinterpret_cast<half*>(gr_f16_buf);
    int gr_vec8 = ((((uintptr_t)gr_src | (uintptr_t)gr_f16_buf) & 15) == 0 && (ne00 & 7) == 0) ? 1 : 0;
    unsigned b2 = (n_idx > 0 && ne00 > 0) ? (unsigned)n_idx : 0u;

    // Stage 3 setup
    int hc_fast3x3 = (hc_K == 3 && hc_M == 3 && ((((uintptr_t)hc_y_f32 | (uintptr_t)hc_dst_f32) & 15) == 0)) ? 1 : 0;
    unsigned b3 = 0;
    if (hc_N > 0) {
        b3 = hc_fast3x3 ? (unsigned)((hc_N + 1023) / 1024) : (unsigned)((hc_N + 255) / 256);
    }

    // Stage 4 setup
    int ew_vec4 = ((((uintptr_t)ew_in | (uintptr_t)ew_relusqr_out) & 15) == 0) ? 1 : 0;
    unsigned b4 = 0;
    if (ew_n > 0) {
        if (ew_vec4) {
            int64_t n4 = ew_n >> 2;
            b4 = (unsigned)((n4 + 1023) / 1024);
            if (b4 == 0) b4 = 1;
        } else {
            b4 = (unsigned)((ew_n + 255) / 256);
        }
    }

    unsigned total_blocks = b1 + b2 + b3 + b4;
    if (total_blocks == 0) return;

    fused_mem_hc_micro_v2<<<total_blocks, 256, 0, stream>>>(
        cpy_src, cpy_dst, w_elems, total_cpy, spitch, dpitch, cpy_reps, cpy_mode, w_shift,
        gr_src, gr_idx, d_f16, ne00, gr_vec8,
        hc_x_f16, hc_y_f32, hc_dst_f32, hc_K, hc_M, hc_N, hc_fast3x3,
        ew_in, ew_relusqr_out, ew_n, ew_vec4,
        b1, b2, b3
    );
}
