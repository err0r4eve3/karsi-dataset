// Step 4: Multi-head MQA shared latent KV tile in WSM across all H_q=16 heads
// 8 warps = 512 threads (2 heads/warp), TILE_N=8 tokens (10 KiB WSM), each warp loads 1 KV row via float4.
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

static __device__ __forceinline__ float mla_warp_sum64(float x) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffffffffffULL, x, offset, 64);
    }
    return x;
}

constexpr int TILE_N = 8;

__global__ void __launch_bounds__(512) mla_paged_decode_mqa_wsm_kernel(
    const float* __restrict__ q,
    const float* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ seq_lens,
    float* __restrict__ out,
    int B, int H_q, int D_lat, int D_rope, int page_size, int max_blocks, float sm_scale
) {
    int b = blockIdx.x;
    if (b >= B) return;

    int tid = threadIdx.x;   // 0..511
    int warp_id = tid >> 6;  // 0..7
    int lane = tid & 63;     // 0..63
    int D_qk = D_lat + D_rope; // 320
    int sl = seq_lens[b];

    __shared__ float smem_kv[TILE_N][320];

    int h0 = warp_id;
    int h1 = warp_id + 8;
    const float* q0_ptr = q + ((size_t)b * H_q + h0) * D_qk;
    const float* q1_ptr = q + ((size_t)b * H_q + h1) * D_qk;

    float4 q0l = *reinterpret_cast<const float4*>(q0_ptr + lane * 4);
    float4 q0r = (lane < 16) ? *reinterpret_cast<const float4*>(q0_ptr + 256 + lane * 4) : make_float4(0,0,0,0);
    float4 q1l = *reinterpret_cast<const float4*>(q1_ptr + lane * 4);
    float4 q1r = (lane < 16) ? *reinterpret_cast<const float4*>(q1_ptr + 256 + lane * 4) : make_float4(0,0,0,0);

    float4 acc0 = make_float4(0,0,0,0), acc1 = make_float4(0,0,0,0);
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    const int* bt_row = block_table + (size_t)b * max_blocks;

    for (int t0 = 0; t0 < sl; t0 += TILE_N) {
        int n_tok = sl - t0;
        if (n_tok > TILE_N) n_tok = TILE_N;

        if (warp_id < n_tok) {
            int t = t0 + warp_id;
            int phys = bt_row[t / page_size];
            int off = t % page_size;
            const float* kv = kv_cache + ((size_t)phys * page_size + off) * D_qk;
            *reinterpret_cast<float4*>(&smem_kv[warp_id][lane * 4]) =
                *reinterpret_cast<const float4*>(kv + lane * 4);
            if (lane < 16) {
                *reinterpret_cast<float4*>(&smem_kv[warp_id][256 + lane * 4]) =
                    *reinterpret_cast<const float4*>(kv + 256 + lane * 4);
            }
        }
        __syncthreads();

        for (int i = 0; i < n_tok; ++i) {
            float4 kl = *reinterpret_cast<const float4*>(&smem_kv[i][lane * 4]);
            float4 kr = (lane < 16) ? *reinterpret_cast<const float4*>(&smem_kv[i][256 + lane * 4]) : make_float4(0,0,0,0);

            float d0 = q0l.x * kl.x + q0l.y * kl.y + q0l.z * kl.z + q0l.w * kl.w
                     + q0r.x * kr.x + q0r.y * kr.y + q0r.z * kr.z + q0r.w * kr.w;
            float d1 = q1l.x * kl.x + q1l.y * kl.y + q1l.z * kl.z + q1l.w * kl.w
                     + q1r.x * kr.x + q1r.y * kr.y + q1r.z * kr.z + q1r.w * kr.w;

            float s0 = mla_warp_sum64(d0) * sm_scale;
            float s1 = mla_warp_sum64(d1) * sm_scale;

            float mn0 = fmaxf(m0, s0);
            float a0 = (l0 > 0.0f) ? expf(m0 - mn0) : 0.0f;
            float p0 = expf(s0 - mn0);
            l0 = l0 * a0 + p0;
            acc0.x = acc0.x * a0 + p0 * kl.x;
            acc0.y = acc0.y * a0 + p0 * kl.y;
            acc0.z = acc0.z * a0 + p0 * kl.z;
            acc0.w = acc0.w * a0 + p0 * kl.w;
            m0 = mn0;

            float mn1 = fmaxf(m1, s1);
            float a1 = (l1 > 0.0f) ? expf(m1 - mn1) : 0.0f;
            float p1 = expf(s1 - mn1);
            l1 = l1 * a1 + p1;
            acc1.x = acc1.x * a1 + p1 * kl.x;
            acc1.y = acc1.y * a1 + p1 * kl.y;
            acc1.z = acc1.z * a1 + p1 * kl.z;
            acc1.w = acc1.w * a1 + p1 * kl.w;
            m1 = mn1;
        }
        __syncthreads();
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    *reinterpret_cast<float4*>(out + ((size_t)b * H_q + h0) * D_lat + lane * 4) =
        make_float4(acc0.x * inv0, acc0.y * inv0, acc0.z * inv0, acc0.w * inv0);
    *reinterpret_cast<float4*>(out + ((size_t)b * H_q + h1) * D_lat + lane * 4) =
        make_float4(acc1.x * inv1, acc1.y * inv1, acc1.z * inv1, acc1.w * inv1);
}

void launch_mla_paged_decode(
    const float* q, const float* kv_cache, const int* block_table, const int* seq_lens,
    float* workspace, float* out,
    int B, int H_q, int D_latent, int D_rope, int page_size, int max_blocks_per_seq,
    float sm_scale, cudaStream_t stream
) {
    (void)workspace;
    dim3 grid(B);
    mla_paged_decode_mqa_wsm_kernel<<<grid, 512, 0, stream>>>(
        q, kv_cache, block_table, seq_lens, out,
        B, H_q, D_latent, D_rope, page_size, max_blocks_per_seq, sm_scale
    );
}
