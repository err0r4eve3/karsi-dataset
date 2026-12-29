// op3_dsa_sparse_fattn: NemoChonk (Mistral-5) MQA DSA Sparse Gather Attention baseline
// Exact dims: H_q=16, H_kv=1, D_k=256, D_v=256, top_k=2048
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float dsa_warp_sum64(float x) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

// Baseline: 1 wavefront (64 lanes) per (query_token, query_head), online softmax over sparse_indices[top_k]
__global__ void op3_dsa_control_kernel(
    const float* __restrict__ q,          // [n_q, H_q, D]
    const half* __restrict__ k_pool,      // [N_kv, D]
    const half* __restrict__ v_pool,      // [N_kv, D]
    const int32_t* __restrict__ indices,  // [n_q, top_k]
    float* __restrict__ out,              // [n_q, H_q, D]
    int n_q, int H_q, int D, int top_k, float scale
) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    if (h >= H_q || qi >= n_q) return;

    const int lane = threadIdx.x; // 0..63, 4 elems/lane for D=256
    const float* q_row = q + ((size_t)qi * H_q + h) * D;
    float q0 = q_row[lane], q1 = q_row[lane + 64], q2 = q_row[lane + 128], q3 = q_row[lane + 192];
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    const int32_t* idx_row = indices + (size_t)qi * top_k;
    for (int s = 0; s < top_k; ++s) {
        int kv_idx = idx_row[s];
        if (kv_idx < 0) continue;
        const half* k_row = k_pool + (size_t)kv_idx * D;
        const half* v_row = v_pool + (size_t)kv_idx * D;
        float dot = q0 * __half2float(k_row[lane])
                  + q1 * __half2float(k_row[lane + 64])
                  + q2 * __half2float(k_row[lane + 128])
                  + q3 * __half2float(k_row[lane + 192]);
        float score = dsa_warp_sum64(dot) * scale;
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        o0 = o0 * alpha + p * __half2float(v_row[lane]);
        o1 = o1 * alpha + p * __half2float(v_row[lane + 64]);
        o2 = o2 * alpha + p * __half2float(v_row[lane + 128]);
        o3 = o3 * alpha + p * __half2float(v_row[lane + 192]);
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float* o_row = out + ((size_t)qi * H_q + h) * D;
    o_row[lane]       = o0 * inv_l;
    o_row[lane + 64]  = o1 * inv_l;
    o_row[lane + 128] = o2 * inv_l;
    o_row[lane + 192] = o3 * inv_l;
}

void launch_op3_dsa(
    const float* q, const half* k_pool, const half* v_pool, const int32_t* indices, float* out,
    int n_q, int H_q, int D, int top_k, float scale, cudaStream_t stream
) {
    dim3 grid(H_q, n_q);
    dim3 block(64);
    op3_dsa_control_kernel<<<grid, block, 0, stream>>>(q, k_pool, v_pool, indices, out, n_q, H_q, D, top_k, scale);
}
