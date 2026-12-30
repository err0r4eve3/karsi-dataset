#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

struct block_q8_0_nd { uint16_t d_bits; int8_t qs[32]; };
struct block_q8_1_nd { half2 ds; int8_t qs[32]; };

// Exact v4.2 production rms_norm_f32 + mul + quantize_q8_1 (uses blockDim=1024 for cols=3072, 256 for cols=768)
// Production hotspot: 52.34 ms (6435x, avg 8.13 us!) + 9.61 ms (1820x) in tg64_d0!
template <int BLOCK_SIZE>
static __global__ void base_rms_norm_mul_q8_1(
    const float* __restrict__ x, const float* __restrict__ mul_w,
    float* __restrict__ dst_f32, block_q8_1_nd* __restrict__ dst_q8,
    int nrows, int ncols, float eps
) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)row * ncols;
    float* dr = dst_f32 + (size_t)row * ncols;

    float sum = 0.0f;
    for (int col = tid; col < ncols; col += BLOCK_SIZE) {
        const float xi = xr[col];
        sum += xi * xi;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    __shared__ float s_sum[32];
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < BLOCK_SIZE / 32; ++w) tot += s_sum[w];
        s_sum[0] = rsqrtf(tot / (float)ncols + eps);
    }
    __syncthreads();
    const float scale = s_sum[0];

    const int nb = ncols / 32;
    block_q8_1_nd* qr = dst_q8 + (size_t)row * nb;
    // 8-lane groups own one 32-elem q8_1 block: 3+3 shuffles per 4 elems
    // (baseline: 10 shuffles per element) + packed 32-bit qs stores.
    const int hw = tid >> 5;          // 32-lane half-wave id inside the block
    const int grp = (tid & 31) >> 3;  // q8 block group 0..3 of this half-wave
    const int sub = tid & 7;          // 4-elem slice inside the q8 block
    const int bstride = (BLOCK_SIZE / 32) * 4;
    for (int base = hw * 4 + grp; base < nb; base += bstride) {
        const int col0 = base * 32 + sub * 4;
        const float4 xv = *reinterpret_cast<const float4*>(xr + col0);
        const float4 wv = *reinterpret_cast<const float4*>(mul_w + col0);
        const float4 vv = make_float4(xv.x * scale * wv.x, xv.y * scale * wv.y,
                                      xv.z * scale * wv.z, xv.w * scale * wv.w);
        *reinterpret_cast<float4*>(dr + col0) = vv;
        float amax = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)),
                           fmaxf(fabsf(vv.z), fabsf(vv.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 4));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q0 = __float2int_rn(vv.x * id);
        int q1 = __float2int_rn(vv.y * id);
        int q2 = __float2int_rn(vv.z * id);
        int q3 = __float2int_rn(vv.w * id);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        const uint32_t wq = (uint32_t)(uint8_t)q0 | ((uint32_t)(uint8_t)q1 << 8)
                          | ((uint32_t)(uint8_t)q2 << 16) | ((uint32_t)(uint8_t)q3 << 24);
        *reinterpret_cast<uint32_t*>(qr[base].qs + sub * 4) = wq;
        float qs_sum = (float)(q0 + q1 + q2 + q3);
        qs_sum += __shfl_xor_sync(0xffffffffffffffffULL, qs_sum, 1);
        qs_sum += __shfl_xor_sync(0xffffffffffffffffULL, qs_sum, 2);
        qs_sum += __shfl_xor_sync(0xffffffffffffffffULL, qs_sum, 4);
        if (sub == 0) qr[base].ds = __floats2half2_rn(d, d * qs_sum);
    }
}

// Exact v4.2 production rms_norm_f32<float, 32, 1, ...> (b=32 on Wave64 GPU -> 50% lanes idle!)
// Production hotspot: 44.48 ms in pp2048_d0 + 20.14 ms in tg64_d0!
static __global__ void base_rms_norm_qk128_w64(
    const float* __restrict__ x, const float* __restrict__ mul_w,
    float* __restrict__ dst_f32, int nrows, int ncols, float eps
) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int tid = threadIdx.x; // 0..63: one full Wave64 per row (was 32: 50% lanes idle)
    const float* xr = x + (size_t)row * ncols;
    float* dr = dst_f32 + (size_t)row * ncols;
    float sum = 0.0f;
    for (int col = tid * 4; col < ncols; col += 64 * 4) {
        float4 v = *reinterpret_cast<const float4*>(xr + col);
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffffffffffULL, sum, off);
    const float scale = rsqrtf(sum / (float)ncols + eps);
    for (int col = tid * 4; col < ncols; col += 64 * 4) {
        float4 v = *reinterpret_cast<const float4*>(xr + col);
        float4 w = *reinterpret_cast<const float4*>(mul_w + col);
        *reinterpret_cast<float4*>(dr + col) = make_float4(v.x * scale * w.x, v.y * scale * w.y, v.z * scale * w.z, v.w * scale * w.w);
    }
}

// Exact v4.2 production dequantize_block_q8_0_f16<false, false> (b=32 on Wave64 GPU -> 50% lanes idle!)
// Production hotspot: 22.69 ms in pp2048_d0!
static __global__ void base_dequantize_q8_0_f16_b32(
    const void* __restrict__ vx, half* __restrict__ y, int64_t k
) {
    constexpr int NE_ALIGN = 2048;
    constexpr int NINT = NE_ALIGN / 4 + 32; // 544 ints = 64 * 34 bytes
    constexpr int NVEC = NINT / 4;          // 136 int4 = 2176 B, 16B aligned part stride
    constexpr int NTH = 64;                 // full Wave64 (was 32 -> 50% lanes idle)
    const int64_t ipart = blockIdx.x;
    const int64_t i0 = NE_ALIGN * ipart;
    const int* x0 = reinterpret_cast<const int*>(vx) + ipart * NINT;
    half2* y2 = reinterpret_cast<half2*>(y + i0);
    __shared__ __align__(16) int vals[NINT];
    // q8_0 payload bytes valid inside this 2048-elem part
    const int64_t valid_b = (k / 32) * 34 - (i0 / 32) * 34;
    const int4* x4 = reinterpret_cast<const int4*>(x0);
    int4* v4 = reinterpret_cast<int4*>(vals);
    #pragma unroll
    for (int j0 = 0; j0 < NVEC; j0 += NTH) {
        const int j = j0 + threadIdx.x;
        if (j < NVEC) {
            if ((int64_t)16 * j + 16 <= valid_b) {
                v4[j] = x4[j]; // 128-bit coalesced staging load
            } else { // ragged tail: guard per int, never read past k
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int ix = 4 * j + q;
                    if (4 * (int64_t)ix < valid_b) vals[ix] = x0[ix];
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int iy = 0; iy < NE_ALIGN; iy += 2 * NTH) {
        if (i0 + iy + 2 * threadIdx.x >= k) return;
        const int elem = iy + 2 * threadIdx.x;
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(vals) + (elem / 32) * 34;
        uint16_t d_bits = *reinterpret_cast<const uint16_t*>(bp);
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
        if (ncols >= 1024) {
            base_rms_norm_mul_q8_1<1024><<<nrows, 1024, 0, stream>>>(
                x_f32, mul_w, dst_f32, reinterpret_cast<block_q8_1_nd*>(dst_q8_1), nrows, ncols, eps);
        } else {
            base_rms_norm_mul_q8_1<256><<<nrows, 256, 0, stream>>>(
                x_f32, mul_w, dst_f32, reinterpret_cast<block_q8_1_nd*>(dst_q8_1), nrows, ncols, eps);
        }
    } else if (op_mode == 1) {
        base_rms_norm_qk128_w64<<<nrows, 64, 0, stream>>>(x_f32, mul_w, dst_f32, nrows, ncols, eps);
    } else {
        int num_blocks = (int)((n_elems + 2047) / 2048);
        base_dequantize_q8_0_f16_b32<<<num_blocks, 64, 0, stream>>>(vx_q8_0, dst_f16, n_elems);
    }
}
