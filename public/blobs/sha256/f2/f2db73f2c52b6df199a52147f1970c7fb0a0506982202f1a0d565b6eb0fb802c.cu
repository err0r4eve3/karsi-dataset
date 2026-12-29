#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

__device__ __forceinline__ float silu_mul_f(float x, float u) {
    return (x / (1.0f + expf(-x))) * u;
}

// Exact division idx / div for 0 <= idx < 2^31, with magic = ceil(2^32 / div).
__device__ __forceinline__ int fast_div(uint32_t idx, int div, uint64_t magic) {
    uint64_t q = ((uint64_t)idx * magic) >> 32;
    if (q * (uint64_t)div > (uint64_t)idx) --q;
    return (int)q;
}

// Flat vectorized path: D % 4 == 0, 16B aligned pointers, total_vec < 2^31.
// Each thread handles 2 float4 elements (ILP2) at stride blockDim for MLP.
__global__ void silu_mul_flat_vec4_kernel(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    uint32_t total_vec,
    int D4,
    uint64_t magic
) {
    const float4* __restrict__ gv = reinterpret_cast<const float4*>(gate_up);
    float4* __restrict__ ov = reinterpret_cast<float4*>(out);

    const uint32_t block = (uint32_t)blockDim.x;
    uint32_t i0 = (uint32_t)blockIdx.x * (block * 2u) + (uint32_t)threadIdx.x;
    uint32_t i1 = i0 + block;

    const bool v0 = i0 < total_vec;
    const bool v1 = i1 < total_vec;
    if (!v0 && !v1) return;

    float4 g0, u0, g1, u1;
    if (v0) {
        int t = fast_div(i0, D4, magic);
        uint32_t gi = i0 + (uint32_t)t * (uint32_t)D4;
        g0 = gv[gi];
        u0 = gv[gi + (uint32_t)D4];
    }
    if (v1) {
        int t = fast_div(i1, D4, magic);
        uint32_t gi = i1 + (uint32_t)t * (uint32_t)D4;
        g1 = gv[gi];
        u1 = gv[gi + (uint32_t)D4];
    }

    if (v0) {
        float4 r;
        r.x = silu_mul_f(g0.x, u0.x);
        r.y = silu_mul_f(g0.y, u0.y);
        r.z = silu_mul_f(g0.z, u0.z);
        r.w = silu_mul_f(g0.w, u0.w);
        ov[i0] = r;
    }
    if (v1) {
        float4 r;
        r.x = silu_mul_f(g1.x, u1.x);
        r.y = silu_mul_f(g1.y, u1.y);
        r.z = silu_mul_f(g1.z, u1.z);
        r.w = silu_mul_f(g1.w, u1.w);
        ov[i1] = r;
    }
}

// Flat scalar path: arbitrary D or unaligned pointers, total < 2^31.
__global__ void silu_mul_flat_f32_kernel(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    uint32_t total,
    int D,
    uint64_t magic
) {
    const uint32_t block = (uint32_t)blockDim.x;
    uint32_t i0 = (uint32_t)blockIdx.x * (block * 2u) + (uint32_t)threadIdx.x;
    uint32_t i1 = i0 + block;

    const bool v0 = i0 < total;
    const bool v1 = i1 < total;
    if (!v0 && !v1) return;

    float x0 = 0.0f, u0 = 0.0f, x1 = 0.0f, u1 = 0.0f;
    if (v0) {
        int t = fast_div(i0, D, magic);
        uint32_t gi = i0 + (uint32_t)t * (uint32_t)D;
        x0 = gate_up[gi];
        u0 = gate_up[gi + (uint32_t)D];
    }
    if (v1) {
        int t = fast_div(i1, D, magic);
        uint32_t gi = i1 + (uint32_t)t * (uint32_t)D;
        x1 = gate_up[gi];
        u1 = gate_up[gi + (uint32_t)D];
    }

    if (v0) out[i0] = silu_mul_f(x0, u0);
    if (v1) out[i1] = silu_mul_f(x1, u1);
}

// Safety fallback for gigantic totals (>= 2^31): 2D grid with y-stride loop.
__global__ void silu_mul_vec4_2d_kernel(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int n_tok,
    int D
) {
    int D4 = D >> 2;
    int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (d4 >= D4) return;

    for (int t = blockIdx.y; t < n_tok; t += gridDim.y) {
        const float4* base = reinterpret_cast<const float4*>(gate_up + (size_t)t * 2 * (size_t)D);
        float4 g = base[d4];
        float4 u = base[D4 + d4];

        float4 r;
        r.x = silu_mul_f(g.x, u.x);
        r.y = silu_mul_f(g.y, u.y);
        r.z = silu_mul_f(g.z, u.z);
        r.w = silu_mul_f(g.w, u.w);

        reinterpret_cast<float4*>(out + (size_t)t * (size_t)D)[d4] = r;
    }
}

__global__ void silu_mul_scalar_2d_kernel(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int n_tok,
    int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;

    for (int t = blockIdx.y; t < n_tok; t += gridDim.y) {
        float x = gate_up[(size_t)t * 2 * (size_t)D + (size_t)d];
        float u = gate_up[(size_t)t * 2 * (size_t)D + (size_t)D + (size_t)d];
        out[(size_t)t * (size_t)D + (size_t)d] = silu_mul_f(x, u);
    }
}

void launch_silu_and_mul(
    const float* gate_up, float* workspace, float* out,
    int n_tok, int D, cudaStream_t stream
) {
    (void)workspace;
    if (n_tok <= 0 || D <= 0) return;

    const int block = 256;
    const uint64_t total = (uint64_t)n_tok * (uint64_t)D;
    const bool aligned =
        ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0);

    if (total <= 0x7FFFFFFFull) {
        const uint64_t span = (uint64_t)block * 2ull;
        if ((D & 3) == 0 && aligned) {
            uint64_t total_vec = total >> 2;
            int D4 = D >> 2;
            uint64_t magic = ((1ull << 32) + (uint64_t)D4 - 1ull) / (uint64_t)D4;
            uint64_t blocks64 = (total_vec + span - 1ull) / span;
            uint32_t blocks = (blocks64 == 0ull) ? 1u : (uint32_t)blocks64;
            silu_mul_flat_vec4_kernel<<<blocks, block, 0, stream>>>(
                gate_up, out, (uint32_t)total_vec, D4, magic);
        } else {
            uint64_t magic = ((1ull << 32) + (uint64_t)D - 1ull) / (uint64_t)D;
            uint64_t blocks64 = (total + span - 1ull) / span;
            uint32_t blocks = (blocks64 == 0ull) ? 1u : (uint32_t)blocks64;
            silu_mul_flat_f32_kernel<<<blocks, block, 0, stream>>>(
                gate_up, out, (uint32_t)total, D, magic);
        }
        return;
    }

    // Gigantic-tensor safety fallback.
    int gy = (n_tok < 65535) ? n_tok : 65535;
    if ((D & 3) == 0 && aligned) {
        int D4 = D >> 2;
        int gx = (D4 + block - 1) / block;
        dim3 grid(gx, gy);
        silu_mul_vec4_2d_kernel<<<grid, block, 0, stream>>>(gate_up, out, n_tok, D);
    } else {
        int gx = (D + block - 1) / block;
        dim3 grid(gx, gy);
        silu_mul_scalar_2d_kernel<<<grid, block, 0, stream>>>(gate_up, out, n_tok, D);
    }
}
