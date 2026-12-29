#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

__device__ __forceinline__ double shfl_xor_double(double val, int offset) {
    uint32_t lo, hi;
    uint64_t bits;
    memcpy(&bits, &val, sizeof(bits));
    lo = (uint32_t)(bits & 0xffffffffULL);
    hi = (uint32_t)(bits >> 32);
    lo = __shfl_xor_sync(0xffffffffffffffffULL, lo, offset);
    hi = __shfl_xor_sync(0xffffffffffffffffULL, hi, offset);
    bits = ((uint64_t)hi << 32) | (uint64_t)lo;
    double out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

template <int BLOCK_SIZE>
__device__ __forceinline__ double block_reduce_sum_f64(double val, double* smem) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        val += shfl_xor_double(val, off);
    }
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wid = tid >> 6;
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();
    constexpr int NUM_WARPS = BLOCK_SIZE >> 6;
    double total = smem[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; ++w) {
        total += smem[w];
    }
    return total;
}

__global__ __launch_bounds__(256) void op6_fused_vec4_3072_hc3_kernel(
    const float* __restrict__ residual,
    const float* __restrict__ read_w,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    int n_tok,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int tid = threadIdx.x;

    const float w0 = read_w[0];
    const float w1 = read_w[1];
    const float w2 = read_w[2];

    const float4* __restrict__ r_base = reinterpret_cast<const float4*>(residual + (size_t)t * (3 * 3072));
    const float4* __restrict__ g_base = reinterpret_cast<const float4*>(gamma);
    float4* __restrict__ out_base = reinterpret_cast<float4*>(out + (size_t)t * 3072);

    const int idx0 = tid;
    const int idx1 = tid + 256;
    const int idx2 = tid + 512;

    const float4 a0 = r_base[idx0];
    const float4 a1 = r_base[idx1];
    const float4 a2 = r_base[idx2];

    const float4 b0 = r_base[768 + idx0];
    const float4 b1 = r_base[768 + idx1];
    const float4 b2 = r_base[768 + idx2];

    const float4 c0 = r_base[1536 + idx0];
    const float4 c1 = r_base[1536 + idx1];
    const float4 c2 = r_base[1536 + idx2];

    float4 s0, s1, s2;
    s0.x = a0.x * w0 + b0.x * w1 + c0.x * w2;
    s0.y = a0.y * w0 + b0.y * w1 + c0.y * w2;
    s0.z = a0.z * w0 + b0.z * w1 + c0.z * w2;
    s0.w = a0.w * w0 + b0.w * w1 + c0.w * w2;

    s1.x = a1.x * w0 + b1.x * w1 + c1.x * w2;
    s1.y = a1.y * w0 + b1.y * w1 + c1.y * w2;
    s1.z = a1.z * w0 + b1.z * w1 + c1.z * w2;
    s1.w = a1.w * w0 + b1.w * w1 + c1.w * w2;

    s2.x = a2.x * w0 + b2.x * w1 + c2.x * w2;
    s2.y = a2.y * w0 + b2.y * w1 + c2.y * w2;
    s2.z = a2.z * w0 + b2.z * w1 + c2.z * w2;
    s2.w = a2.w * w0 + b2.w * w1 + c2.w * w2;

    double sum_sq = 0.0;
    sum_sq += (double)s0.x * (double)s0.x + (double)s0.y * (double)s0.y
            + (double)s0.z * (double)s0.z + (double)s0.w * (double)s0.w;
    sum_sq += (double)s1.x * (double)s1.x + (double)s1.y * (double)s1.y
            + (double)s1.z * (double)s1.z + (double)s1.w * (double)s1.w;
    sum_sq += (double)s2.x * (double)s2.x + (double)s2.y * (double)s2.y
            + (double)s2.z * (double)s2.z + (double)s2.w * (double)s2.w;

    __shared__ double smem[4];
    const double total_sq = block_reduce_sum_f64<256>(sum_sq, smem);

    const float4 g0 = g_base[idx0];
    const float4 g1 = g_base[idx1];
    const float4 g2 = g_base[idx2];

    const float inv_rms = (float)(1.0 / sqrt(total_sq / 3072.0 + (double)eps));

    float4 o0, o1, o2;
    o0.x = (s0.x * inv_rms) * g0.x;
    o0.y = (s0.y * inv_rms) * g0.y;
    o0.z = (s0.z * inv_rms) * g0.z;
    o0.w = (s0.w * inv_rms) * g0.w;

    o1.x = (s1.x * inv_rms) * g1.x;
    o1.y = (s1.y * inv_rms) * g1.y;
    o1.z = (s1.z * inv_rms) * g1.z;
    o1.w = (s1.w * inv_rms) * g1.w;

    o2.x = (s2.x * inv_rms) * g2.x;
    o2.y = (s2.y * inv_rms) * g2.y;
    o2.z = (s2.z * inv_rms) * g2.z;
    o2.w = (s2.w * inv_rms) * g2.w;

    out_base[idx0] = o0;
    out_base[idx1] = o1;
    out_base[idx2] = o2;
}

__global__ __launch_bounds__(256) void op6_fused_vec4_smem_kernel(
    const float* __restrict__ residual,
    const float* __restrict__ read_w,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    int n_tok,
    int H_hc,
    int D,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int tid = threadIdx.x;
    const int D4 = D >> 2;

    extern __shared__ float smem_buf[];
    double* red_smem = reinterpret_cast<double*>(smem_buf);
    float4* row_smem = reinterpret_cast<float4*>(smem_buf + 8); // 8 floats = 32 bytes aligned

    const float4* __restrict__ r_tok = reinterpret_cast<const float4*>(residual + (size_t)t * H_hc * D);
    const float4* __restrict__ g_base = reinterpret_cast<const float4*>(gamma);
    float4* __restrict__ out_tok = reinterpret_cast<float4*>(out + (size_t)t * D);

    double sum_sq = 0.0;
    for (int i = tid; i < D4; i += 256) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int h = 0; h < H_hc; ++h) {
            const float w = read_w[h];
            const float4 v = r_tok[(size_t)h * D4 + i];
            s.x += v.x * w;
            s.y += v.y * w;
            s.z += v.z * w;
            s.w += v.w * w;
        }
        row_smem[i] = s;
        sum_sq += (double)s.x * (double)s.x + (double)s.y * (double)s.y
                + (double)s.z * (double)s.z + (double)s.w * (double)s.w;
    }

    const double total_sq = block_reduce_sum_f64<256>(sum_sq, red_smem);
    const float inv_rms = (float)(1.0 / sqrt(total_sq / (double)D + (double)eps));

    for (int i = tid; i < D4; i += 256) {
        const float4 s = row_smem[i];
        const float4 g = g_base[i];
        float4 o;
        o.x = (s.x * inv_rms) * g.x;
        o.y = (s.y * inv_rms) * g.y;
        o.z = (s.z * inv_rms) * g.z;
        o.w = (s.w * inv_rms) * g.w;
        out_tok[i] = o;
    }
}

__global__ __launch_bounds__(256) void op6_fused_generic_kernel(
    const float* __restrict__ residual,
    const float* __restrict__ read_w,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    int n_tok,
    int H_hc,
    int D,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int tid = threadIdx.x;

    const float* __restrict__ r_tok = residual + (size_t)t * H_hc * D;
    float* __restrict__ out_tok = out + (size_t)t * D;

    double sum_sq = 0.0;
    for (int d = tid; d < D; d += 256) {
        float s = 0.0f;
        for (int h = 0; h < H_hc; ++h) {
            s += r_tok[(size_t)h * D + d] * read_w[h];
        }
        sum_sq += (double)s * (double)s;
    }

    __shared__ double smem[4];
    const double total_sq = block_reduce_sum_f64<256>(sum_sq, smem);
    const float inv_rms = (float)(1.0 / sqrt(total_sq / (double)D + (double)eps));

    for (int d = tid; d < D; d += 256) {
        float s = 0.0f;
        for (int h = 0; h < H_hc; ++h) {
            s += r_tok[(size_t)h * D + d] * read_w[h];
        }
        out_tok[d] = (s * inv_rms) * gamma[d];
    }
}

void launch_op6_hc_rmsnorm(
    const float* residual, const float* read_w, const float* gamma,
    float* mixed, float* out,
    int n_tok, int H_hc, int D, float eps, cudaStream_t stream
) {
    (void)mixed;
    if (n_tok <= 0 || D <= 0) return;
    const bool aligned16 = (((uintptr_t)residual & 15) == 0) &&
                           (((uintptr_t)gamma & 15) == 0) &&
                           (((uintptr_t)out & 15) == 0);
    if (D == 3072 && H_hc == 3 && aligned16) {
        op6_fused_vec4_3072_hc3_kernel<<<n_tok, 256, 0, stream>>>(
            residual, read_w, gamma, out, n_tok, eps
        );
    } else if ((D & 3) == 0 && aligned16 && (size_t)D * sizeof(float) <= 48 * 1024) {
        size_t smem_bytes = 32 + (size_t)D * sizeof(float);
        op6_fused_vec4_smem_kernel<<<n_tok, 256, smem_bytes, stream>>>(
            residual, read_w, gamma, out, n_tok, H_hc, D, eps
        );
    } else {
        op6_fused_generic_kernel<<<n_tok, 256, 0, stream>>>(
            residual, read_w, gamma, out, n_tok, H_hc, D, eps
        );
    }
}
