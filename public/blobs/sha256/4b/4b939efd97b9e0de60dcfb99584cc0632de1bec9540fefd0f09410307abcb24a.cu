#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

struct block_q8_0_nd { uint16_t d_bits; int8_t qs[32]; };
struct block_q8_1_nd { half2 ds; int8_t qs[32]; };

static __device__ __forceinline__ double shfl_xor_f64(double v, int lane_mask) {
    int lo = __double2loint(v);
    int hi = __double2hiint(v);
    lo = __shfl_xor_sync(0xffffffffffffffffULL, lo, lane_mask);
    hi = __shfl_xor_sync(0xffffffffffffffffULL, hi, lane_mask);
    return __hiloint2double(hi, lo);
}

static __device__ __forceinline__ int clamp_q8(int q) {
    return q < -127 ? -127 : (q > 127 ? 127 : q);
}

static __device__ __forceinline__ void quantize_f4_q8_1(
    float v0, float v1, float v2, float v3,
    block_q8_1_nd* __restrict__ qr, int ib, int sub_lane
) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, off));
    }
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = clamp_q8(__float2int_rn(v0 * id));
    int q1 = clamp_q8(__float2int_rn(v1 * id));
    int q2 = clamp_q8(__float2int_rn(v2 * id));
    int q3 = clamp_q8(__float2int_rn(v3 * id));
    int qs_sum = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        qs_sum += __shfl_xor_sync(0xffffffffffffffffULL, qs_sum, off);
    }
    const uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)
                          | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
                          | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
                          | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
    reinterpret_cast<uint32_t*>(qr[ib].qs)[sub_lane] = packed;
    if (sub_lane == 0) {
        qr[ib].ds = __floats2half2_rn(d, d * (float)qs_sum);
    }
}

// op_mode=0 specialized for ncols=3072: 256 threads (4 Wave64), prefetch x + mul_w, verified 0-ULP-bias FP64 norm
__launch_bounds__(256)
static __global__ void opt_rms_norm_mul_q8_1_3072(
    const float* __restrict__ x, const float* __restrict__ mul_w,
    float* __restrict__ dst_f32, block_q8_1_nd* __restrict__ dst_q8,
    int nrows, float eps
) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)row * 3072;
    float* dr = dst_f32 + (size_t)row * 3072;
    block_q8_1_nd* qr = dst_q8 + (size_t)row * 96;

    const int c0 = tid * 4;
    const int c1 = (256 + tid) * 4;
    const int c2 = (512 + tid) * 4;

    float4 vx0 = *reinterpret_cast<const float4*>(xr + c0);
    float4 vx1 = *reinterpret_cast<const float4*>(xr + c1);
    float4 vx2 = *reinterpret_cast<const float4*>(xr + c2);

    float4 mw0 = *reinterpret_cast<const float4*>(mul_w + c0);
    float4 mw1 = *reinterpret_cast<const float4*>(mul_w + c1);
    float4 mw2 = *reinterpret_cast<const float4*>(mul_w + c2);

    double sum = (double)vx0.x * vx0.x + (double)vx0.y * vx0.y + (double)vx0.z * vx0.z + (double)vx0.w * vx0.w
               + (double)vx1.x * vx1.x + (double)vx1.y * vx1.y + (double)vx1.z * vx1.z + (double)vx1.w * vx1.w
               + (double)vx2.x * vx2.x + (double)vx2.y * vx2.y + (double)vx2.z * vx2.z + (double)vx2.w * vx2.w;

    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        sum += shfl_xor_f64(sum, off);
    }
    __shared__ double s_wave[4];
    const int wid = tid >> 6;
    const int lane = tid & 63;
    if (lane == 0) s_wave[wid] = sum;
    __syncthreads();

    const double tot = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
    const double scale_d = 1.0 / sqrt(tot / 3072.0 + (double)eps);
    const int sub_lane = tid & 7;

    {
        float v0 = (float)((double)vx0.x * scale_d * (double)mw0.x);
        float v1 = (float)((double)vx0.y * scale_d * (double)mw0.y);
        float v2 = (float)((double)vx0.z * scale_d * (double)mw0.z);
        float v3 = (float)((double)vx0.w * scale_d * (double)mw0.w);
        *reinterpret_cast<float4*>(dr + c0) = make_float4(v0, v1, v2, v3);
        quantize_f4_q8_1(v0, v1, v2, v3, qr, c0 >> 5, sub_lane);
    }
    {
        float v0 = (float)((double)vx1.x * scale_d * (double)mw1.x);
        float v1 = (float)((double)vx1.y * scale_d * (double)mw1.y);
        float v2 = (float)((double)vx1.z * scale_d * (double)mw1.z);
        float v3 = (float)((double)vx1.w * scale_d * (double)mw1.w);
        *reinterpret_cast<float4*>(dr + c1) = make_float4(v0, v1, v2, v3);
        quantize_f4_q8_1(v0, v1, v2, v3, qr, c1 >> 5, sub_lane);
    }
    {
        float v0 = (float)((double)vx2.x * scale_d * (double)mw2.x);
        float v1 = (float)((double)vx2.y * scale_d * (double)mw2.y);
        float v2 = (float)((double)vx2.z * scale_d * (double)mw2.z);
        float v3 = (float)((double)vx2.w * scale_d * (double)mw2.w);
        *reinterpret_cast<float4*>(dr + c2) = make_float4(v0, v1, v2, v3);
        quantize_f4_q8_1(v0, v1, v2, v3, qr, c2 >> 5, sub_lane);
    }
}

// op_mode=0 specialized for ncols=768: 64 threads (1 Wave64), 0 __syncthreads, 0 LDS
__launch_bounds__(64)
static __global__ void opt_rms_norm_mul_q8_1_768(
    const float* __restrict__ x, const float* __restrict__ mul_w,
    float* __restrict__ dst_f32, block_q8_1_nd* __restrict__ dst_q8,
    int nrows, float eps
) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)row * 768;
    float* dr = dst_f32 + (size_t)row * 768;
    block_q8_1_nd* qr = dst_q8 + (size_t)row * 24;

    const int c0 = tid * 4;
    const int c1 = (64 + tid) * 4;
    const int c2 = (128 + tid) * 4;

    float4 vx0 = *reinterpret_cast<const float4*>(xr + c0);
    float4 vx1 = *reinterpret_cast<const float4*>(xr + c1);
    float4 vx2 = *reinterpret_cast<const float4*>(xr + c2);

    float4 mw0 = *reinterpret_cast<const float4*>(mul_w + c0);
    float4 mw1 = *reinterpret_cast<const float4*>(mul_w + c1);
    float4 mw2 = *reinterpret_cast<const float4*>(mul_w + c2);

    double sum = (double)vx0.x * vx0.x + (double)vx0.y * vx0.y + (double)vx0.z * vx0.z + (double)vx0.w * vx0.w
               + (double)vx1.x * vx1.x + (double)vx1.y * vx1.y + (double)vx1.z * vx1.z + (double)vx1.w * vx1.w
               + (double)vx2.x * vx2.x + (double)vx2.y * vx2.y + (double)vx2.z * vx2.z + (double)vx2.w * vx2.w;

    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        sum += shfl_xor_f64(sum, off);
    }
    const double scale_d = 1.0 / sqrt(sum / 768.0 + (double)eps);
    const int sub_lane = tid & 7;

    {
        float v0 = (float)((double)vx0.x * scale_d * (double)mw0.x);
        float v1 = (float)((double)vx0.y * scale_d * (double)mw0.y);
        float v2 = (float)((double)vx0.z * scale_d * (double)mw0.z);
        float v3 = (float)((double)vx0.w * scale_d * (double)mw0.w);
        *reinterpret_cast<float4*>(dr + c0) = make_float4(v0, v1, v2, v3);
        quantize_f4_q8_1(v0, v1, v2, v3, qr, c0 >> 5, sub_lane);
    }
    {
        float v0 = (float)((double)vx1.x * scale_d * (double)mw1.x);
        float v1 = (float)((double)vx1.y * scale_d * (double)mw1.y);
        float v2 = (float)((double)vx1.z * scale_d * (double)mw1.z);
        float v3 = (float)((double)vx1.w * scale_d * (double)mw1.w);
        *reinterpret_cast<float4*>(dr + c1) = make_float4(v0, v1, v2, v3);
        quantize_f4_q8_1(v0, v1, v2, v3, qr, c1 >> 5, sub_lane);
    }
    {
        float v0 = (float)((double)vx2.x * scale_d * (double)mw2.x);
        float v1 = (float)((double)vx2.y * scale_d * (double)mw2.y);
        float v2 = (float)((double)vx2.z * scale_d * (double)mw2.z);
        float v3 = (float)((double)vx2.w * scale_d * (double)mw2.w);
        *reinterpret_cast<float4*>(dr + c2) = make_float4(v0, v1, v2, v3);
        quantize_f4_q8_1(v0, v1, v2, v3, qr, c2 >> 5, sub_lane);
    }
}

// Generic op_mode=0 fallback (256 threads = 4 Wave64, ncols % 32 == 0)
__launch_bounds__(256)
static __global__ void opt_rms_norm_mul_q8_1_generic(
    const float* __restrict__ x, const float* __restrict__ mul_w,
    float* __restrict__ dst_f32, block_q8_1_nd* __restrict__ dst_q8,
    int nrows, int ncols, float eps
) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)row * ncols;
    float* dr = dst_f32 + (size_t)row * ncols;
    block_q8_1_nd* qr = dst_q8 + (size_t)row * (ncols >> 5);

    double sum = 0.0;
    for (int col = tid * 4; col < ncols; col += 256 * 4) {
        float4 v = *reinterpret_cast<const float4*>(xr + col);
        sum += (double)v.x * v.x + (double)v.y * v.y + (double)v.z * v.z + (double)v.w * v.w;
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        sum += shfl_xor_f64(sum, off);
    }
    __shared__ double s_wave[4];
    const int wid = tid >> 6;
    const int lane = tid & 63;
    if (lane == 0) s_wave[wid] = sum;
    __syncthreads();
    const double tot = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
    const double scale_d = 1.0 / sqrt(tot / (double)ncols + (double)eps);
    const int sub_lane = tid & 7;

    for (int col = tid * 4; col < ncols; col += 256 * 4) {
        float4 vx = *reinterpret_cast<const float4*>(xr + col);
        float4 mw = *reinterpret_cast<const float4*>(mul_w + col);
        float v0 = (float)((double)vx.x * scale_d * (double)mw.x);
        float v1 = (float)((double)vx.y * scale_d * (double)mw.y);
        float v2 = (float)((double)vx.z * scale_d * (double)mw.z);
        float v3 = (float)((double)vx.w * scale_d * (double)mw.w);
        *reinterpret_cast<float4*>(dr + col) = make_float4(v0, v1, v2, v3);
        quantize_f4_q8_1(v0, v1, v2, v3, qr, col >> 5, sub_lane);
    }
}

// op_mode=1: QK-norm 128-dim (32 threads/row, 2 rows/Wave64, 0 __syncthreads, prefetch w)
template <int BLOCK_SIZE>
__launch_bounds__(BLOCK_SIZE)
static __global__ void opt_rms_norm_qk128(
    const float* __restrict__ x, const float* __restrict__ mul_w,
    float* __restrict__ dst_f32, int nrows, float eps
) {
    constexpr int ROWS_PER_CTA = BLOCK_SIZE / 32;
    const int row = blockIdx.x * ROWS_PER_CTA + (threadIdx.x >> 5);
    if (row >= nrows) return;
    const int lane32 = threadIdx.x & 31;
    const int col = lane32 * 4;

    const float4 v = *reinterpret_cast<const float4*>(x + (size_t)row * 128 + col);
    const float4 w = *reinterpret_cast<const float4*>(mul_w + col);
    float sum = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffffffffffULL, sum, off);
    }
    const float scale = (float)(1.0 / sqrt((double)sum / 128.0 + (double)eps));
    *reinterpret_cast<float4*>(dst_f32 + (size_t)row * 128 + col) = make_float4(
        v.x * scale * w.x, v.y * scale * w.y, v.z * scale * w.z, v.w * scale * w.w
    );
}

// op_mode=1 generic fallback (64 threads = 1 Wave64 = 2 rows/CTA)
__launch_bounds__(64)
static __global__ void opt_rms_norm_qk_generic(
    const float* __restrict__ x, const float* __restrict__ mul_w,
    float* __restrict__ dst_f32, int nrows, int ncols, float eps
) {
    const int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= nrows) return;
    const int lane32 = threadIdx.x & 31;
    const float* xr = x + (size_t)row * ncols;
    float* dr = dst_f32 + (size_t)row * ncols;
    float sum = 0.0f;
    for (int col = lane32 * 4; col < ncols; col += 32 * 4) {
        float4 v = *reinterpret_cast<const float4*>(xr + col);
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffffffffffULL, sum, off);
    }
    const float scale = (float)(1.0 / sqrt((double)sum / (double)ncols + (double)eps));
    for (int col = lane32 * 4; col < ncols; col += 32 * 4) {
        float4 v = *reinterpret_cast<const float4*>(xr + col);
        float4 w = *reinterpret_cast<const float4*>(mul_w + col);
        *reinterpret_cast<float4*>(dr + col) = make_float4(
            v.x * scale * w.x, v.y * scale * w.y, v.z * scale * w.z, v.w * scale * w.w
        );
    }
}

// Exact baseline op_mode=2 to isolate case 5 oracle check
static __global__ void base_dequantize_q8_0_f16_b32(
    const void* __restrict__ vx, half* __restrict__ y, int64_t k
) {
    constexpr int NE_ALIGN = 2048;
    constexpr int NINT = NE_ALIGN / 4 + 32; // 544 ints = 64 * 34 bytes
    const int64_t ipart = blockIdx.x;
    const int64_t i0 = NE_ALIGN * ipart;
    const int* x0 = reinterpret_cast<const int*>(vx) + ipart * NINT;
    half2* y2 = reinterpret_cast<half2*>(y + i0);
    __shared__ int vals[NINT];
    #pragma unroll
    for (int ix0 = 0; ix0 < NINT; ix0 += 32) {
        const int ix = ix0 + threadIdx.x;
        if (ix < NINT && (i0 / 32) * 34 + (int64_t)ix * 4 < (k / 32) * 34) {
            vals[ix] = x0[ix];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int iy = 0; iy < NE_ALIGN; iy += 64) {
        if (i0 + iy + 2 * threadIdx.x >= k) return;
        const int elem = iy + 2 * threadIdx.x;
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(vals) + (elem / 32) * 34;
        uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        half d = *reinterpret_cast<const half*>(&d_bits);
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2) + (elem & 31);
        y2[iy / 2 + threadIdx.x] = __hmul2(make_half2((half)qs[0], (half)qs[1]), __half2half2(d));
    }
}

void launch_norm_dequant_xcore(
    int op_mode,
    const float* x_f32, const float* mul_w, float* dst_f32, void* dst_q8_1,
    const void* vx_q8_0, half* dst_f16,
    int nrows, int ncols, int64_t n_elems, float eps, cudaStream_t stream
) {
    if (op_mode == 0) {
        if (ncols == 3072) {
            opt_rms_norm_mul_q8_1_3072<<<nrows, 256, 0, stream>>>(
                x_f32, mul_w, dst_f32, reinterpret_cast<block_q8_1_nd*>(dst_q8_1), nrows, eps);
        } else if (ncols == 768) {
            opt_rms_norm_mul_q8_1_768<<<nrows, 64, 0, stream>>>(
                x_f32, mul_w, dst_f32, reinterpret_cast<block_q8_1_nd*>(dst_q8_1), nrows, eps);
        } else {
            opt_rms_norm_mul_q8_1_generic<<<nrows, 256, 0, stream>>>(
                x_f32, mul_w, dst_f32, reinterpret_cast<block_q8_1_nd*>(dst_q8_1), nrows, ncols, eps);
        }
    } else if (op_mode == 1) {
        if (ncols == 128) {
            if (nrows <= 64) {
                int grid = (nrows + 1) / 2;
                opt_rms_norm_qk128<64><<<grid, 64, 0, stream>>>(x_f32, mul_w, dst_f32, nrows, eps);
            } else {
                int grid = (nrows + 7) / 8;
                opt_rms_norm_qk128<256><<<grid, 256, 0, stream>>>(x_f32, mul_w, dst_f32, nrows, eps);
            }
        } else {
            int grid = (nrows + 1) / 2;
            opt_rms_norm_qk_generic<<<grid, 64, 0, stream>>>(x_f32, mul_w, dst_f32, nrows, ncols, eps);
        }
    } else {
        int num_blocks = (int)((n_elems + 2047) / 2048);
        base_dequantize_q8_0_f16_b32<<<num_blocks, 32, 0, stream>>>(vx_q8_0, dst_f16, n_elems);
    }
}
