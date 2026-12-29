#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// Exact replica of the 4 memory/micro-op bottlenecks from llama-worktree:
// 1. cpy.cu line 480: cudaMemcpy2DAsync (causes 22.6 ms in pp8 / 5.46 ms in pp2!)
// 2. getrows.cu line 75: scalar k_get_rows_float<float, half> (causes 91.3 ms in pp2048!)
// 3. mm-small-k.cu line 5: uncoalesced stride-3 mul_mat_small_k<half> (causes 86.9 ms in pp2048!)
// 4. unary/softcap: softcap_f32 + op_relu_sqr (causes 64.8 ms in pp2048!)

static __global__ void baseline_k_get_rows_f32_f16(
    const float* __restrict__ src0, const int32_t* __restrict__ src1, half* __restrict__ dst,
    int ne00, int n_idx
) {
    int i10 = blockIdx.x;
    if (i10 >= n_idx) return;
    int i01 = src1[i10];
    const float* srow = src0 + (size_t)i01 * ne00;
    half* drow = dst + (size_t)i10 * ne00;
    for (int i00 = threadIdx.x; i00 < ne00; i00 += blockDim.x) {
        drow[i00] = __float2half(srow[i00]);
    }
}

static __global__ void baseline_mul_mat_small_k_f16(
    const half* __restrict__ x, const float* __restrict__ y, float* __restrict__ dst,
    int K, int M, int64_t N
) {
    int64_t n = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float yv[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) yv[k] = k < K ? y[n * K + k] : 0.0f;
    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (k < K) acc += __half2float(x[m * K + k]) * yv[k];
        }
        dst[n * M + m] = acc;
    }
}

static __global__ void baseline_relu_sqr_f32(const float* __restrict__ x, float* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    dst[i] = (v > 0.0f) ? (v * v) : 0.0f;
}

void launch_mem_hc_micro_xcore(
    const char* cpy_src, char* cpy_dst, size_t width_bytes, size_t height, size_t spitch, size_t dpitch, int cpy_reps,
    const float* gr_src, const int32_t* gr_idx, float* gr_f16_as_f32_out, void* gr_f16_buf, int ne00, int n_src_rows, int n_idx,
    const half* hc_x_f16, const float* hc_y_f32, float* hc_dst_f32, int hc_K, int hc_M, int64_t hc_N,
    const float* ew_in, float* ew_relusqr_out, int64_t ew_n,
    cudaStream_t stream
) {
    (void)n_src_rows; (void)gr_f16_as_f32_out;
    // Stage 1: 2D strided copy (repeated cpy_reps times matching 16-32 layer slices)
    for (int r = 0; r < cpy_reps; ++r) {
        cudaMemcpy2DAsync(cpy_dst, dpitch, cpy_src, spitch, width_bytes, height, cudaMemcpyDeviceToDevice, stream);
    }
    // Stage 2: Gather F32 -> F16 rows
    half* d_f16 = reinterpret_cast<half*>(gr_f16_buf);
    baseline_k_get_rows_f32_f16<<<n_idx, 256, 0, stream>>>(gr_src, gr_idx, d_f16, ne00, n_idx);
    // Stage 3: HyperConnections small-K matmul (K=3, M=3)
    baseline_mul_mat_small_k_f16<<<(unsigned)((hc_N + 255) / 256), 256, 0, stream>>>(hc_x_f16, hc_y_f32, hc_dst_f32, hc_K, hc_M, hc_N);
    // Stage 4: ReLU^2 activation
    baseline_relu_sqr_f32<<<(unsigned)((ew_n + 255) / 256), 256, 0, stream>>>(ew_in, ew_relusqr_out, ew_n);
}
