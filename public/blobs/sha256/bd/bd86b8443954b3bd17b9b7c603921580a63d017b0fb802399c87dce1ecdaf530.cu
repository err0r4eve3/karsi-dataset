#include <cuda_runtime.h>
#include <stddef.h>

// ---------------------------------------------------------------------------
// Baseline fallback kernels (kept verbatim for any D without a register path)
// ---------------------------------------------------------------------------
__global__ void zero_state_kernel(float* state_ws, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) state_ws[i] = 0.0f;
}

__global__ void delta_rule_global_state_kernel(
    const float* q, const float* k, const float* v, const float* beta,
    float* state_ws, float* out, int BH, int T, int D, float scale
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;
    int dv = threadIdx.x;
    if (dv >= D) return;
    float* S = state_ws + (size_t)bh * D * D;
    for (int t = 0; t < T; ++t) {
        size_t base = ((size_t)bh * T + t) * D;
        const float* qt = q + base;
        const float* kt = k + base;
        const float* vt = v + base;
        float bt = beta[(size_t)bh * T + t];
        float pred = 0.0f;
        for (int dk = 0; dk < D; ++dk) {
            pred += S[dk * D + dv] * kt[dk];
        }
        float delta = bt * (vt[dv] - pred);
        for (int dk = 0; dk < D; ++dk) {
            S[dk * D + dv] += kt[dk] * delta;
        }
        __syncthreads();
        float oacc = 0.0f;
        for (int dk = 0; dk < D; ++dk) {
            oacc += S[dk * D + dv] * (qt[dk] * scale);
        }
        out[base + dv] = oacc;
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Scalar register-resident kernel (scored champion s0002, kept as the
// alignment-safe fallback path).
// ---------------------------------------------------------------------------
template <int DT>
__global__ void delta_rule_reg_kernel(
    const float* q, const float* k, const float* v, const float* beta,
    float* out, int BH, int T, float scale
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;
    int dv = threadIdx.x;
    if (dv >= DT) return;

    float sreg[DT];
#pragma unroll
    for (int i = 0; i < DT; ++i) sreg[i] = 0.0f;

    const size_t row0 = (size_t)bh * T;

    for (int t = 0; t < T; ++t) {
        const size_t base = (row0 + t) * DT;
        const float* qt = q + base;
        const float* kt = k + base;
        const float* vt = v + base;
        const float bt = beta[row0 + t];

        float pred = 0.0f;
#pragma unroll
        for (int dk = 0; dk < DT; ++dk) {
            pred += sreg[dk] * kt[dk];
        }

        float delta = bt * (vt[dv] - pred);

#pragma unroll
        for (int dk = 0; dk < DT; ++dk) {
            sreg[dk] += kt[dk] * delta;
        }

        float oacc = 0.0f;
#pragma unroll
        for (int dk = 0; dk < DT; ++dk) {
            oacc += sreg[dk] * (qt[dk] * scale);
        }
        out[base + dv] = oacc;
    }
}

// ---------------------------------------------------------------------------
// Vec4 register-resident kernel.
//
// Per lane: one state column in registers (float sreg[DT]).
// Differences vs the scalar register kernel:
//   * k/q accessed via float4 broadcast loads (all lanes read the same
//     address -> one wide broadcast transaction instead of 4 scalar ones).
//   * k is NOT staged across loops: the update loop re-loads the float4
//     chunks (guaranteed L1 hits), collapsing the live range and killing
//     the D=128 register spill flagged by the IR diagnostic.
//   * state-update and output dot are fused into a single ascending-dk
//     pass. For each dk the update happens before the output term reads
//     that same sreg[dk] element, and the output accumulation still runs
//     in ascending dk order => bitwise-identical FP32 results.
// ---------------------------------------------------------------------------
template <int DT>
__global__ void __launch_bounds__(DT >= 128 ? 128 : 64)
delta_rule_reg_vec4_kernel(
    const float* q, const float* k, const float* v, const float* beta,
    float* out, int BH, int T, float scale
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;
    int dv = threadIdx.x;
    if (dv >= DT) return;  // no cross-lane sync in this kernel: safe early exit

    float sreg[DT];
#pragma unroll
    for (int i = 0; i < DT; ++i) sreg[i] = 0.0f;

    const size_t row0 = (size_t)bh * T;
    const float* qbase = q + row0 * DT;
    const float* kbase = k + row0 * DT;
    const float* vbase = v + row0 * DT;
    const float* bbase = beta + row0;
    float* obase = out + row0 * DT;

    for (int t = 0; t < T; ++t) {
        const size_t off = (size_t)t * DT;
        const float* kt = kbase + off;
        const float* qt = qbase + off;
        const float bt = bbase[t];

        // predict: pred = S[:,dv] . k_t   (ascending dk, FP32 accumulate)
        float pred = 0.0f;
#pragma unroll
        for (int c = 0; c < DT / 4; ++c) {
            float4 k4 = *reinterpret_cast<const float4*>(kt + 4 * c);
            pred += sreg[4 * c + 0] * k4.x;
            pred += sreg[4 * c + 1] * k4.y;
            pred += sreg[4 * c + 2] * k4.z;
            pred += sreg[4 * c + 3] * k4.w;
        }

        float delta = bt * (vbase[off + dv] - pred);

        // fused state update + output dot:
        //   sreg[dk] += k[dk] * delta ;  oacc += sreg[dk] * (q[dk] * scale)
        // (per-dk update-before-read, ascending dk => same values, same order)
        float oacc = 0.0f;
#pragma unroll
        for (int c = 0; c < DT / 4; ++c) {
            float4 k4 = *reinterpret_cast<const float4*>(kt + 4 * c);
            float4 q4 = *reinterpret_cast<const float4*>(qt + 4 * c);
            sreg[4 * c + 0] += k4.x * delta;
            oacc += sreg[4 * c + 0] * (q4.x * scale);
            sreg[4 * c + 1] += k4.y * delta;
            oacc += sreg[4 * c + 1] * (q4.y * scale);
            sreg[4 * c + 2] += k4.z * delta;
            oacc += sreg[4 * c + 2] * (q4.z * scale);
            sreg[4 * c + 3] += k4.w * delta;
            oacc += sreg[4 * c + 3] * (q4.w * scale);
        }
        obase[off + dv] = oacc;
    }
}

static inline bool ptrs_16b_aligned(const void* q, const void* k,
                                    const void* v, const void* o) {
    return ((((uintptr_t)q) | ((uintptr_t)k) | ((uintptr_t)v) |
             ((uintptr_t)o)) & 0xF) == 0;
}

void launch_chunk_delta_rule_output(
    const float* q, const float* k, const float* v, const float* beta,
    float* state_ws, float* out,
    int B, int H, int n_chunks, int chunk_size, int D, float scale, cudaStream_t stream
) {
    int BH = B * H;
    int T = n_chunks * chunk_size;

    // Fast path: register-resident state for common head dims.
    // blockDim follows wave64 granularity: 64 lanes, or 2 waves when D=128.
    if ((D & 3) == 0 && ptrs_16b_aligned(q, k, v, out)) {
        switch (D) {
            case 16:
                delta_rule_reg_vec4_kernel<16><<<BH, 64, 0, stream>>>(
                    q, k, v, beta, out, BH, T, scale);
                return;
            case 32:
                delta_rule_reg_vec4_kernel<32><<<BH, 64, 0, stream>>>(
                    q, k, v, beta, out, BH, T, scale);
                return;
            case 64:
                delta_rule_reg_vec4_kernel<64><<<BH, 64, 0, stream>>>(
                    q, k, v, beta, out, BH, T, scale);
                return;
            case 128:
                delta_rule_reg_vec4_kernel<128><<<BH, 128, 0, stream>>>(
                    q, k, v, beta, out, BH, T, scale);
                return;
            default:
                break;
        }
    }

    // Scalar register path (unaligned or D in {16,32,64,128} handled above
    // only when aligned; this path also serves those D when misaligned).
    switch (D) {
        case 16:
            delta_rule_reg_kernel<16><<<BH, 64, 0, stream>>>(
                q, k, v, beta, out, BH, T, scale);
            return;
        case 32:
            delta_rule_reg_kernel<32><<<BH, 64, 0, stream>>>(
                q, k, v, beta, out, BH, T, scale);
            return;
        case 64:
            delta_rule_reg_kernel<64><<<BH, 64, 0, stream>>>(
                q, k, v, beta, out, BH, T, scale);
            return;
        case 128:
            delta_rule_reg_kernel<128><<<BH, 128, 0, stream>>>(
                q, k, v, beta, out, BH, T, scale);
            return;
        default:
            break;
    }

    // Fallback: baseline global-state path for unusual D.
    size_t sn = (size_t)BH * D * D;
    zero_state_kernel<<<(int)((sn + 255) / 256), 256, 0, stream>>>(state_ws, sn);
    delta_rule_global_state_kernel<<<BH, 64, 0, stream>>>(
        q, k, v, beta, state_ws, out, BH, T, D, scale);
}
