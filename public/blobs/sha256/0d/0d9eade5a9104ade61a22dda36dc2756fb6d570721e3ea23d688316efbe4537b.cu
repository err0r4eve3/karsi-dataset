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

// =============================================================================
// SMALL / MEDIUM REGIME (Cases 1..4 & T1-micro):
// Single-launch fused megakernel (1 launch = ~3.4 us, 0 spills, 3 KiB SMEM).
// Parallelizes Stage 1 cpy_reps across blocks (0 barriers, 0 DCE) for L2-resident copies.
// =============================================================================
static __global__ __launch_bounds__(256) void fused_mem_hc_small(
    const char* __restrict__ cpy_src, char* __restrict__ cpy_dst,
    size_t w_elems, size_t total_cpy, size_t spitch, size_t dpitch,
    unsigned b1_per_rep, int cpy_mode, int w_shift,
    const float* __restrict__ gr_src, const int32_t* __restrict__ gr_idx, half* __restrict__ gr_dst,
    int ne00, int gr_vec8,
    const half* __restrict__ hc_x_f16, const float* __restrict__ hc_y_f32, float* __restrict__ hc_dst_f32,
    int hc_K, int hc_M, int64_t hc_N, int hc_fast3x3,
    const float* __restrict__ ew_in, float* __restrict__ ew_out, int64_t ew_n, int ew_vec4,
    unsigned b1, unsigned b2, unsigned b3
) {
    __shared__ float sy[768]; // 3 KiB -> max occupancy across all stages
    const unsigned bid = blockIdx.x;
    const unsigned tid = threadIdx.x;

    // Stage 1: Parallelized 2D strided copy (0 barriers, 0 DCE)
    if (bid < b1) {
        const unsigned blk = bid % b1_per_rep;
        const size_t w_mask = w_elems - 1;
        const size_t stride = (size_t)b1_per_rep * 256;
        const size_t start = (size_t)blk * 256 + tid;
        const bool use_u32 = (total_cpy <= 0xFFFFFFFFULL);
        const uint32_t w32 = (uint32_t)w_elems;

        if (cpy_mode == 0) {
            for (size_t idx = start; idx < total_cpy; idx += stride) {
                size_t row, col;
                if (w_shift >= 0) {
                    row = idx >> w_shift;
                    col = idx & w_mask;
                } else if (use_u32) {
                    uint32_t i32 = (uint32_t)idx;
                    row = i32 / w32;
                    col = i32 - row * w32;
                } else {
                    row = idx / w_elems;
                    col = idx - row * w_elems;
                }
                reinterpret_cast<uint4*>(cpy_dst + row * dpitch)[col] =
                    reinterpret_cast<const uint4*>(cpy_src + row * spitch)[col];
            }
        } else if (cpy_mode == 1) {
            for (size_t idx = start; idx < total_cpy; idx += stride) {
                size_t row, col;
                if (w_shift >= 0) {
                    row = idx >> w_shift;
                    col = idx & w_mask;
                } else if (use_u32) {
                    uint32_t i32 = (uint32_t)idx;
                    row = i32 / w32;
                    col = i32 - row * w32;
                } else {
                    row = idx / w_elems;
                    col = idx - row * w_elems;
                }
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

    // Stage 2: Vectorized Gather F32 -> F16 rows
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

    // Stage 3: HyperConnections small-K matmul (3 KiB SMEM, 2-barrier 3x3)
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

    // Stage 4: Vectorized ReLU^2 activation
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

// =============================================================================
// LARGE REGIME (Cases 5..6): 4 dedicated, zero-spill, HBM-saturating kernels
// =============================================================================

// Large Stage 1: Tile-local cpy_reps (keeps tile hot in L1/L2, 0 B SMEM, precomputed ptrs, ILP=2)
static __global__ __launch_bounds__(256) void k_cpy_2d_large(
    const char* cpy_src, char* cpy_dst,
    size_t w_elems, size_t total_cpy, size_t spitch, size_t dpitch,
    int cpy_reps, int cpy_mode, int w_shift
) {
    const unsigned tid = threadIdx.x;
    const size_t w_mask = w_elems - 1;
    const bool use_u32 = (total_cpy <= 0xFFFFFFFFULL);
    const uint32_t w32 = (uint32_t)w_elems;

    if (cpy_mode == 0) {
        const size_t grid_elems2 = (size_t)gridDim.x * 512;
        if (total_cpy <= grid_elems2) {
            const size_t idx0 = (size_t)blockIdx.x * 512 + tid;
            const size_t idx1 = idx0 + 256;
            const uint4* s0 = nullptr;
            uint4* d0 = nullptr;
            const uint4* s1 = nullptr;
            uint4* d1 = nullptr;
            if (idx0 < total_cpy) {
                size_t r0, c0;
                if (w_shift >= 0) { r0 = idx0 >> w_shift; c0 = idx0 & w_mask; }
                else if (use_u32) { uint32_t i32 = (uint32_t)idx0; r0 = i32 / w32; c0 = i32 - r0 * w32; }
                else { r0 = idx0 / w_elems; c0 = idx0 - r0 * w_elems; }
                s0 = reinterpret_cast<const uint4*>(cpy_src + r0 * spitch) + c0;
                d0 = reinterpret_cast<uint4*>(cpy_dst + r0 * dpitch) + c0;
            }
            if (idx1 < total_cpy) {
                size_t r1, c1;
                if (w_shift >= 0) { r1 = idx1 >> w_shift; c1 = idx1 & w_mask; }
                else if (use_u32) { uint32_t i32 = (uint32_t)idx1; r1 = i32 / w32; c1 = i32 - r1 * w32; }
                else { r1 = idx1 / w_elems; c1 = idx1 - r1 * w_elems; }
                s1 = reinterpret_cast<const uint4*>(cpy_src + r1 * spitch) + c1;
                d1 = reinterpret_cast<uint4*>(cpy_dst + r1 * dpitch) + c1;
            }
            for (int rep = 0; rep < cpy_reps; ++rep) {
                if (s1) {
                    uint4 v0 = *s0;
                    uint4 v1 = *s1;
                    *d0 = v0;
                    *d1 = v1;
                } else if (s0) {
                    *d0 = *s0;
                }
                __syncthreads();
            }
        } else {
            const size_t stride = (size_t)gridDim.x * 256;
            const size_t start = (size_t)blockIdx.x * 256 + tid;
            for (int rep = 0; rep < cpy_reps; ++rep) {
                for (size_t idx = start; idx < total_cpy; idx += stride) {
                    size_t row, col;
                    if (w_shift >= 0) { row = idx >> w_shift; col = idx & w_mask; }
                    else if (use_u32) { uint32_t i32 = (uint32_t)idx; row = i32 / w32; col = i32 - row * w32; }
                    else { row = idx / w_elems; col = idx - row * w_elems; }
                    reinterpret_cast<uint4*>(cpy_dst + row * dpitch)[col] =
                        reinterpret_cast<const uint4*>(cpy_src + row * spitch)[col];
                }
                __syncthreads();
            }
        }
    } else if (cpy_mode == 1) {
        const size_t stride = (size_t)gridDim.x * 256;
        const size_t start = (size_t)blockIdx.x * 256 + tid;
        for (int rep = 0; rep < cpy_reps; ++rep) {
            for (size_t idx = start; idx < total_cpy; idx += stride) {
                size_t row, col;
                if (w_shift >= 0) { row = idx >> w_shift; col = idx & w_mask; }
                else if (use_u32) { uint32_t i32 = (uint32_t)idx; row = i32 / w32; col = i32 - row * w32; }
                else { row = idx / w_elems; col = idx - row * w_elems; }
                reinterpret_cast<uint32_t*>(cpy_dst + row * dpitch)[col] =
                    reinterpret_cast<const uint32_t*>(cpy_src + row * spitch)[col];
            }
            __syncthreads();
        }
    } else {
        const size_t stride = (size_t)gridDim.x * 256;
        const size_t start = (size_t)blockIdx.x * 256 + tid;
        for (int rep = 0; rep < cpy_reps; ++rep) {
            for (size_t idx = start; idx < total_cpy; idx += stride) {
                size_t row = idx / w_elems;
                size_t col = idx - row * w_elems;
                cpy_dst[row * dpitch + col] = cpy_src[row * spitch + col];
            }
            __syncthreads();
        }
    }
}

// Large Stage 2: 128 threads (2 Wave64) -> zero-divergence exact divider for ne00=2048,3072,4096
static __global__ __launch_bounds__(128) void k_get_rows_large(
    const float* __restrict__ gr_src, const int32_t* __restrict__ gr_idx, half* __restrict__ gr_dst,
    int ne00, int gr_vec8
) {
    const unsigned i10 = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const int i01 = gr_idx[i10];
    const float* __restrict__ srow = gr_src + (size_t)i01 * (size_t)ne00;
    half* __restrict__ drow = gr_dst + (size_t)i10 * (size_t)ne00;

    if (gr_vec8) {
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(srow);
        uint4* __restrict__ d16 = reinterpret_cast<uint4*>(drow);
        const int v_end = ne00 >> 3;
        int v = (int)tid;
        for (; v + 128 < v_end; v += 256) {
            float4 a0 = s4[v * 2];
            float4 b0 = s4[v * 2 + 1];
            float4 a1 = s4[(v + 128) * 2];
            float4 b1 = s4[(v + 128) * 2 + 1];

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
            half2 h12 = __float22half2_rn(make_float2(b1.x, b1.y));
            half2 h13 = __float22half2_rn(make_float2(b1.z, b1.w));
            uint4 out1;
            out1.x = *reinterpret_cast<const uint32_t*>(&h10);
            out1.y = *reinterpret_cast<const uint32_t*>(&h11);
            out1.z = *reinterpret_cast<const uint32_t*>(&h12);
            out1.w = *reinterpret_cast<const uint32_t*>(&h13);

            d16[v] = out0;
            d16[v + 128] = out1;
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
        for (int i00 = (int)tid; i00 < ne00; i00 += 128) {
            drow[i00] = __float2half(srow[i00]);
        }
    }
}

// Large Stage 3: 128 threads (2 Wave64) x 512 n-cols -> 6 KiB SMEM, 3x float4 MLP, 100% lanes, 2 barriers
static __global__ __launch_bounds__(128) void k_hc_3x3_large(
    const half* __restrict__ hc_x_f16, const float* __restrict__ hc_y_f32, float* __restrict__ hc_dst_f32,
    int hc_K, int hc_M, int64_t hc_N, int hc_fast3x3
) {
    __shared__ float sy[1536]; // 6 KiB -> 10 blocks/CU = 20 waves/CU
    const unsigned tid = threadIdx.x;

    if (hc_fast3x3) {
        const int64_t n_base = (int64_t)blockIdx.x * 512;
        const float x00 = __half2float(hc_x_f16[0]);
        const float x01 = __half2float(hc_x_f16[1]);
        const float x02 = __half2float(hc_x_f16[2]);
        const float x10 = __half2float(hc_x_f16[3]);
        const float x11 = __half2float(hc_x_f16[4]);
        const float x12 = __half2float(hc_x_f16[5]);
        const float x20 = __half2float(hc_x_f16[6]);
        const float x21 = __half2float(hc_x_f16[7]);
        const float x22 = __half2float(hc_x_f16[8]);

        if (n_base + 512 <= hc_N) {
            const float4* __restrict__ y4 = reinterpret_cast<const float4*>(hc_y_f32 + n_base * 3);
            float4* sy4 = reinterpret_cast<float4*>(sy);
            float4 l0 = y4[tid];
            float4 l1 = y4[tid + 128];
            float4 l2 = y4[tid + 256];
            sy4[tid] = l0;
            sy4[tid + 128] = l1;
            sy4[tid + 256] = l2;
            __syncthreads();

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int idx = ((int)tid + c * 128) * 3;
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
            float4 s1 = sy4[tid + 128];
            float4 s2 = sy4[tid + 256];
            dst4[tid] = s0;
            dst4[tid + 128] = s1;
            dst4[tid + 256] = s2;
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int64_t n = n_base + c * 128 + tid;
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
        const int mk = hc_M * hc_K;
        if (mk <= 1536) {
            for (int i = (int)tid; i < mk; i += 128) {
                sy[i] = __half2float(hc_x_f16[i]);
            }
            __syncthreads();
        }
        const int64_t n = (int64_t)blockIdx.x * 128 + tid;
        if (n < hc_N) {
            for (int m = 0; m < hc_M; ++m) {
                float acc = 0.0f;
                for (int k = 0; k < hc_K; ++k) {
                    float xv = (mk <= 1536) ? sy[m * hc_K + k] : __half2float(hc_x_f16[m * hc_K + k]);
                    acc = fmaf(xv, hc_y_f32[n * hc_K + k], acc);
                }
                hc_dst_f32[n * hc_M + m] = acc;
            }
        }
    }
}

// Large Stage 4: 0 B SMEM, ILP=4 float4 per thread
static __global__ __launch_bounds__(256) void k_relu_sqr_large(
    const float* __restrict__ ew_in, float* __restrict__ ew_out, int64_t ew_n, int ew_vec4
) {
    const unsigned tid = threadIdx.x;
    if (ew_vec4) {
        const int64_t n4 = ew_n >> 2;
        const int64_t base4 = (int64_t)blockIdx.x * 1024 + tid;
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
                if (i < n4) out4[i] = relu_sqr4(in4[i]);
            }
        }
        if (blockIdx.x == 0) {
            const int64_t idx = (n4 << 2) + tid;
            if (idx < ew_n) {
                float v = ew_in[idx];
                ew_out[idx] = (v > 0.0f) ? (v * v) : 0.0f;
            }
        }
    } else {
        const int64_t i = (int64_t)blockIdx.x * 256 + tid;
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

    // Stage 1 metadata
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

    // Stage 2, 3, 4 metadata
    half* d_f16 = reinterpret_cast<half*>(gr_f16_buf);
    int gr_vec8 = ((((uintptr_t)gr_src | (uintptr_t)gr_f16_buf) & 15) == 0 && (ne00 & 7) == 0) ? 1 : 0;
    int hc_fast3x3 = (hc_K == 3 && hc_M == 3 && ((((uintptr_t)hc_y_f32 | (uintptr_t)hc_dst_f32) & 15) == 0)) ? 1 : 0;
    int ew_vec4 = ((((uintptr_t)ew_in | (uintptr_t)ew_relusqr_out) & 15) == 0) ? 1 : 0;

    // Dispatch: small/medium (L2-resident, launch-bound: Cases 1..4 & T1-micro) -> 1 fused launch with parallel cpy_reps
    // Large (HBM-bound: Cases 5..6) -> 4 dedicated zero-spill kernels with tile-local cpy_reps
    const size_t cpy_bytes_once = height * width_bytes;
    const bool is_small = (hc_N <= 262144 && ew_n <= 1048576 && cpy_bytes_once <= 2097152);

    if (is_small) {
        unsigned b1_per_rep = 1;
        unsigned b1 = 0;
        if (total_cpy > 0) {
            size_t nb = (total_cpy + 255) >> 8;
            b1_per_rep = (unsigned)(nb > 2048 ? 2048 : nb);
            b1 = b1_per_rep * (unsigned)cpy_reps;
        }
        unsigned b2 = (n_idx > 0 && ne00 > 0) ? (unsigned)n_idx : 0u;
        unsigned b3 = (hc_N > 0) ? (unsigned)((hc_N + 255) / 256) : 0u;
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

        fused_mem_hc_small<<<total_blocks, 256, 0, stream>>>(
            cpy_src, cpy_dst, w_elems, total_cpy, spitch, dpitch, b1_per_rep, cpy_mode, w_shift,
            gr_src, gr_idx, d_f16, ne00, gr_vec8,
            hc_x_f16, hc_y_f32, hc_dst_f32, hc_K, hc_M, hc_N, hc_fast3x3,
            ew_in, ew_relusqr_out, ew_n, ew_vec4,
            b1, b2, b3
        );
    } else {
        if (total_cpy > 0) {
            size_t nb = (cpy_mode == 0) ? ((total_cpy + 511) >> 9) : ((total_cpy + 255) >> 8);
            unsigned b1 = (unsigned)(nb > 8192 ? 8192 : nb);
            k_cpy_2d_large<<<b1, 256, 0, stream>>>(
                cpy_src, cpy_dst, w_elems, total_cpy, spitch, dpitch, cpy_reps, cpy_mode, w_shift
            );
        }
        if (n_idx > 0 && ne00 > 0) {
            k_get_rows_large<<<(unsigned)n_idx, 128, 0, stream>>>(
                gr_src, gr_idx, d_f16, ne00, gr_vec8
            );
        }
        if (hc_N > 0) {
            unsigned b3 = hc_fast3x3 ? (unsigned)((hc_N + 511) / 512) : (unsigned)((hc_N + 127) / 128);
            k_hc_3x3_large<<<b3, 128, 0, stream>>>(
                hc_x_f16, hc_y_f32, hc_dst_f32, hc_K, hc_M, hc_N, hc_fast3x3
            );
        }
        if (ew_n > 0) {
            unsigned b4 = 0;
            if (ew_vec4) {
                int64_t n4 = ew_n >> 2;
                b4 = (unsigned)((n4 + 1023) / 1024);
                if (b4 == 0) b4 = 1;
            } else {
                b4 = (unsigned)((ew_n + 255) / 256);
            }
            k_relu_sqr_large<<<b4, 256, 0, stream>>>(
                ew_in, ew_relusqr_out, ew_n, ew_vec4
            );
        }
    }
}
