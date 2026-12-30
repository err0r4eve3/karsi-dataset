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
    for (int col = tid; col < ncols; col += BLOCK_SIZE) {
        float val = xr[col] * scale * mul_w[col];
        dr[col] = val;
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(val * id);
        int8_t qi = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
        float qs_sum = (float)qi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qs_sum += __shfl_xor_sync(0xffffffffu, qs_sum, off);
        const int ib = col >> 5;
        const int il = col & 31;
        qr[ib].qs[il] = qi;
        if (il == 0) qr[ib].ds = __floats2half2_rn(d, d * qs_sum);
    }
}

// Exact v4.2 production rms_norm_f32<float, 32, 1, ...> (b=32 on Wave64 GPU -> 50% lanes idle!)
// Production hotspot: 44.48 ms in pp2048_d0 + 20.14 ms in tg64_d0!
static __global__ void base_rms_norm_qk128_b32(
    const float* __restrict__ x, const float* __restrict__ mul_w,
    float* __restrict__ dst_f32, int nrows, int ncols, float eps
) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int tid = threadIdx.x; // 0..63: fill full Wave64 (baseline b32 idled 50% of lanes)
    const float* xr = x + (size_t)row * ncols;
    float* dr = dst_f32 + (size_t)row * ncols;
    float sum = 0.0f;
    for (int col = tid * 4; col < ncols; col += 64 * 4) {
        float4 v = *reinterpret_cast<const float4*>(xr + col);
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    __shared__ float s2[2];
    if ((tid & 31) == 0) s2[tid >> 5] = sum;
    __syncthreads();
    const float scale = rsqrtf((s2[0] + s2[1]) / (float)ncols + eps);
    for (int col = tid * 4; col < ncols; col += 64 * 4) {
        float4 v = *reinterpret_cast<const float4*>(xr + col);
        float4 w = *reinterpret_cast<const float4*>(mul_w + col);
        *reinterpret_cast<float4*>(dr + col) = make_float4(v.x * scale * w.x, v.y * scale * w.y, v.z * scale * w.z, v.w * scale * w.w);
    }
}

// Exact v4.2 production dequantize_block_q8_0_f16<false, false> (b=32 on Wave64 GPU -> 50% lanes idle!)
// Production hotspot: 22.69 ms in pp2048_d0!
template <int THREADS>
static __global__ void dequant_q8_0_f16_wide(
    const void* __restrict__ vx, half* __restrict__ y, int64_t k
) {
    constexpr int NE_ALIGN = 2048;
    constexpr int NINT = NE_ALIGN / 4 + 32; // 544 ints = 64 * 34 bytes
    const int64_t ipart = blockIdx.x;
    const int64_t i0 = NE_ALIGN * ipart;
    const int* x0 = reinterpret_cast<const int*>(vx) + ipart * NINT;
    half2* y2 = reinterpret_cast<half2*>(y + i0);
    __shared__ int vals[NINT];
    constexpr int NINT4 = NINT / 4; // 136 int4; part stride 2176 B stays 16B-aligned
    const int4* x4 = reinterpret_cast<const int4*>(x0);
    int4* vals4 = reinterpret_cast<int4*>(vals);
    const int64_t lim = (k / 32) * 34;
    const int64_t base_off = (i0 / 32) * 34;
    for (int i = threadIdx.x; i < NINT4; i += THREADS) {
        const int64_t boff = base_off + (int64_t)i * 16;
        if (boff + 16 <= lim) {
            vals4[i] = x4[i]; // 128-bit coalesced staging load
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ix = i * 4 + j;
                if (base_off + (int64_t)ix * 4 < lim) vals[ix] = x0[ix];
            }
        }
    }
    __syncthreads();
    for (int iy = 0; iy < NE_ALIGN; iy += 2 * THREADS) {
        if (i0 + iy + 2 * threadIdx.x >= k) return;
        const int elem = iy + 2 * threadIdx.x;
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(vals) + (elem / 32) * 34;
        uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        half d = *reinterpret_cast<const half*>(&d_bits);
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2) + (elem & 31);
        y2[iy / 2 + threadIdx.x] = __hmul2(make_half2((half)qs[0], (half)qs[1]), __half2half2(d));
    }
}

// Exact v4.2 production dequantize_block_q8_0_f16<false, false> (b=32 on Wave64 GPU -> 50% lanes idle!)
// Production hotspot: 22.69 ms in pp2048_d0! (kept bit-exact for small grids)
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

// Lean small-grid dequant: no shared staging, no barriers; each thread converts one q8_0
// pair (2 elems) via two 16-bit L2-cached global reads -> cheaper CTA launch + no sync.
static __global__ void dequant_q8_0_f16_lean(
    const void* __restrict__ vx, half* __restrict__ y, int64_t k
) {
    const int64_t e0 = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (e0 >= k) return;
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(vx) + (int64_t)(e0 >> 5) * 34;
    const half d = *reinterpret_cast<const half*>(bp); // 2B-aligned scale broadcast
    const uint16_t q2 = *reinterpret_cast<const uint16_t*>(bp + 2 + (int)(e0 & 31));
    const half2 m = __hmul2(make_half2((half)(int8_t)(q2 & 0xff), (half)(int8_t)(q2 >> 8)),
                            __half2half2(d));
    if (e0 + 1 < k) {
        reinterpret_cast<half2*>(y)[e0 >> 1] = m;
    } else {
        y[e0] = __low2half(m);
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
        base_rms_norm_qk128_b32<<<nrows, 64, 0, stream>>>(x_f32, mul_w, dst_f32, nrows, ncols, eps);
    } else {
        int num_blocks = (int)((n_elems + 2047) / 2048);
        if (n_elems >= ((int64_t)1 << 22)) {
            // large grids: wide CTAs lift the 16-blocks/SM 25% occupancy cap; int4 staging kills uncoalesced latency
            dequant_q8_0_f16_wide<256><<<num_blocks, 256, 0, stream>>>(vx_q8_0, dst_f16, n_elems);
        } else {
            // small grids: barrier-free direct variant avoids smem alloc + sync latency
            int lean_blocks = (int)((n_elems + 255) / 256);
            dequant_q8_0_f16_lean<<<lean_blocks, 128, 0, stream>>>(vx_q8_0, dst_f16, n_elems);
        }
    }
}
