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

// Exact 48-bit compensated (vx * scale_d * mw) in pure FP32 FMA (0 FP64 ops in output path, 0 ULP bias)
static __device__ __forceinline__ float mul_scale_w_exact(float vx, float s_hi, float s_lo, float mw) {
    float t = vx * s_hi;
    float e = fmaf(vx, s_hi, -t);
    return fmaf(vx * s_lo + e, mw, t * mw);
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

// op_mode=0 specialized for ncols=3072: 256 threads (4 Wave64), prefetch x + mul_w, FP64 sum + pure FP32 Dekker output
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
    const float s_hi = (float)scale_d;
    const float s_lo = (float)(scale_d - (double)s_hi);
    const int sub_lane = tid & 7;

    {
        float v0 = mul_scale_w_exact(vx0.x, s_hi, s_lo, mw0.x);
        float v1 = mul_scale_w_exact(vx0.y, s_hi, s_lo, mw0.y);
        float v2 = mul_scale_w_exact(vx0.z, s_hi, s_lo, mw0.z);
        float v3 = mul_scale_w_exact(vx0.w, s_hi, s_lo, mw0.w);
        *reinterpret_cast<float4*>(dr + c0) = make_float4(v0, v1, v2, v3);
        quantize_f4_q8_1(v0, v1, v2, v3, qr, c0 >> 5, sub_lane);
    }
    {
        float v0 = mul_scale_w_exact(vx1.x, s_hi, s_lo, mw1.x);
        float v1 = mul_scale_w_exact(vx1.y, s_hi, s_lo, mw1.y);
        float v2 = mul_scale_w_exact(vx1.z, s_hi, s_lo, mw1.z);
        float v3 = mul_scale_w_exact(vx1.w, s_hi, s_lo, mw1.w);
        *reinterpret_cast<float4*>(dr + c1) = make_float4(v0, v1, v2, v3);
        quantize_f4_q8_1(v0, v1, v2, v3, qr, c1 >> 5, sub_lane);
    }
    {
        float v0 = mul_scale_w_exact(vx2.x, s_hi, s_lo, mw2.x);
        float v1 = mul_scale_w_exact(vx2.y, s_hi, s_lo, mw2.y);
        float v2 = mul_scale_w_exact(vx2.z, s_hi, s_lo, mw2.z);
        float v3 = mul_scale_w_exact(vx2.w, s_hi, s_lo, mw2.w);
        *reinterpret_cast<float4*>(dr + c2) = make_float4(v0, v1, v2, v3);
        quantize_f4_q8_1(v0, v1, v2, v3, qr, c2 >> 5, sub_lane);
    }
}

// op_mode=0 specialized for ncols=768: 192 threads (3 Wave64), ONLY 1 float4/thread, 1 quantize pass, pure FP32 Dekker output!
__launch_bounds__(192)
static __global__ void opt_rms_norm_mul_q8_1_768(
    const float* __restrict__ x, const float* __restrict__ mul_w,
    float* __restrict__ dst_f32, block_q8_1_nd* __restrict__ dst_q8,
    int nrows, float eps
) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int tid = threadIdx.x;
    const int col = tid * 4;
    const float* xr = x + (size_t)row * 768;
    float* dr = dst_f32 + (size_t)row * 768;
    block_q8_1_nd* qr = dst_q8 + (size_t)row * 24;

    float4 vx = *reinterpret_cast<const float4*>(xr + col);
    float4 mw = *reinterpret_cast<const float4*>(mul_w + col);

    double sum = (double)vx.x * vx.x + (double)vx.y * vx.y + (double)vx.z * vx.z + (double)vx.w * vx.w;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        sum += shfl_xor_f64(sum, off);
    }
    __shared__ double s_wave[3];
    const int wid = tid >> 6;
    const int lane = tid & 63;
    if (lane == 0) s_wave[wid] = sum;
    __syncthreads();

    const double tot = s_wave[0] + s_wave[1] + s_wave[2];
    const double scale_d = 1.0 / sqrt(tot / 768.0 + (double)eps);
    const float s_hi = (float)scale_d;
    const float s_lo = (float)(scale_d - (double)s_hi);

    float v0 = mul_scale_w_exact(vx.x, s_hi, s_lo, mw.x);
    float v1 = mul_scale_w_exact(vx.y, s_hi, s_lo, mw.y);
    float v2 = mul_scale_w_exact(vx.z, s_hi, s_lo, mw.z);
    float v3 = mul_scale_w_exact(vx.w, s_hi, s_lo, mw.w);
    *reinterpret_cast<float4*>(dr + col) = make_float4(v0, v1, v2, v3);
    quantize_f4_q8_1(v0, v1, v2, v3, qr, col >> 5, tid & 7);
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
    const float s_hi = (float)scale_d;
    const float s_lo = (float)(scale_d - (double)s_hi);
    const int sub_lane = tid & 7;

    for (int col = tid * 4; col < ncols; col += 256 * 4) {
        float4 vx = *reinterpret_cast<const float4*>(xr + col);
        float4 mw = *reinterpret_cast<const float4*>(mul_w + col);
        float v0 = mul_scale_w_exact(vx.x, s_hi, s_lo, mw.x);
        float v1 = mul_scale_w_exact(vx.y, s_hi, s_lo, mw.y);
        float v2 = mul_scale_w_exact(vx.z, s_hi, s_lo, mw.z);
        float v3 = mul_scale_w_exact(vx.w, s_hi, s_lo, mw.w);
        *reinterpret_cast<float4*>(dr + col) = make_float4(v0, v1, v2, v3);
        quantize_f4_q8_1(v0, v1, v2, v3, qr, col >> 5, sub_lane);
    }
}

// op_mode=1: QK-norm 128-dim (32 threads/row, 2 rows/Wave64, 0 __syncthreads, pure FP32 rsqrtf!)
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
    const float scale = rsqrtf(sum * 0.0078125f + eps);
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
    const float scale = rsqrtf(sum / (float)ncols + eps);
    for (int col = lane32 * 4; col < ncols; col += 32 * 4) {
        float4 v = *reinterpret_cast<const float4*>(xr + col);
        float4 w = *reinterpret_cast<const float4*>(mul_w + col);
        *reinterpret_cast<float4*>(dr + col) = make_float4(
            v.x * scale * w.x, v.y * scale * w.y, v.z * scale * w.z, v.w * scale * w.w
        );
    }
}

// op_mode=2: dequantize_block_q8_0_f16
// Branchless Wave64 unpack (0 SIMT divergence!) + 256 blocks/CTA (544 uint4 = 8704B LDS) + 4x uint4 coalesced store
static __device__ __forceinline__ uint4 dequant_8_i8_to_h2_u4(uint32_t w0, uint32_t w1, float df) {
    int a0 = ((int)(w0 << 24)) >> 24;
    int a1 = ((int)(w0 << 16)) >> 24;
    int a2 = ((int)(w0 << 8)) >> 24;
    int a3 = ((int)w0) >> 24;
    int b0 = ((int)(w1 << 24)) >> 24;
    int b1 = ((int)(w1 << 16)) >> 24;
    int b2 = ((int)(w1 << 8)) >> 24;
    int b3 = ((int)w1) >> 24;

    half2 h0 = __floats2half2_rn((float)a0 * df, (float)a1 * df);
    half2 h1 = __floats2half2_rn((float)a2 * df, (float)a3 * df);
    half2 h2 = __floats2half2_rn((float)b0 * df, (float)b1 * df);
    half2 h3 = __floats2half2_rn((float)b2 * df, (float)b3 * df);

    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    return out;
}

__launch_bounds__(256)
static __global__ void opt_dequantize_q8_0_f16(
    const void* __restrict__ vx, half* __restrict__ y, int64_t n_elems
) {
    constexpr int BLOCKS_PER_CTA = 256;
    constexpr int N_UINT4 = (BLOCKS_PER_CTA * 34) / 16; // 544
    const int tid = threadIdx.x;
    const int64_t total_blocks = n_elems >> 5;
    const int64_t b0 = (int64_t)blockIdx.x * BLOCKS_PER_CTA;
    if (b0 >= total_blocks) return;
    const int64_t rem = total_blocks - b0;
    const int valid_blocks = (rem < BLOCKS_PER_CTA) ? (int)rem : BLOCKS_PER_CTA;

    __shared__ uint4 s_buf[N_UINT4 + 1]; // +1 padding uint4 for safe branchless r4 read
    const uint8_t* g_base = reinterpret_cast<const uint8_t*>(vx) + b0 * 34;

    if (valid_blocks == BLOCKS_PER_CTA) {
        const uint4* src4 = reinterpret_cast<const uint4*>(g_base);
        s_buf[tid] = src4[tid];
        s_buf[256 + tid] = src4[256 + tid];
        if (tid < (N_UINT4 - 512)) {
            s_buf[512 + tid] = src4[512 + tid];
        }
    } else {
        const int n_u16 = valid_blocks * 17;
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(g_base);
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(s_buf);
        for (int i = tid; i < n_u16; i += 256) {
            dst16[i] = src16[i];
        }
    }
    __syncthreads();

    const uint32_t* s_u32 = reinterpret_cast<const uint32_t*>(s_buf);
    const int half_id = tid & 1; // 0: qs[0..15], 1: qs[16..31]

    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int ib = iter * 128 + (tid >> 1);
        if (ib >= valid_blocks) return;

        const int byte_off = ib * 34;
        const int odd = ib & 1;
        const int u0 = byte_off >> 2;
        const uint16_t d_bits = (uint16_t)(s_u32[u0] >> (odd << 4));
        const int qu = u0 + odd + half_id * 4;

        const uint32_t r0 = s_u32[qu];
        const uint32_t r1 = s_u32[qu + 1];
        const uint32_t r2 = s_u32[qu + 2];
        const uint32_t r3 = s_u32[qu + 3];
        const uint32_t r4 = s_u32[qu + 4];

        const int sh_r = (1 - odd) << 4;
        const uint32_t m_hi = odd ? 0u : 0xffff0000u;
        const uint32_t w0 = (r0 >> sh_r) | ((r1 << 16) & m_hi);
        const uint32_t w1 = (r1 >> sh_r) | ((r2 << 16) & m_hi);
        const uint32_t w2 = (r2 >> sh_r) | ((r3 << 16) & m_hi);
        const uint32_t w3 = (r3 >> sh_r) | ((r4 << 16) & m_hi);

        half d = *reinterpret_cast<const half*>(&d_bits);
        const float df = __half2float(d);
        uint4 out0 = dequant_8_i8_to_h2_u4(w0, w1, df);
        uint4 out1 = dequant_8_i8_to_h2_u4(w2, w3, df);

        uint4* dst4 = reinterpret_cast<uint4*>(y + (b0 + ib) * 32 + half_id * 16);
        dst4[0] = out0;
        dst4[1] = out1;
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
            opt_rms_norm_mul_q8_1_768<<<nrows, 192, 0, stream>>>(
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
        int64_t total_blocks = (n_elems + 31) >> 5;
        int grid = (int)((total_blocks + 255) / 256);
        opt_dequantize_q8_0_f16<<<grid, 256, 0, stream>>>(vx_q8_0, dst_f16, n_elems);
    }
}
