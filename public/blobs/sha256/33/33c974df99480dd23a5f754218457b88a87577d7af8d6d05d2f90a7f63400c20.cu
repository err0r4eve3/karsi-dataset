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
// Register-resident state kernel.
//
// Each lane owns one *column* dv of the DxD state matrix in registers
// (float sreg[DT]). Per timestep:
//   pred  = <sreg, k_t>          (ascending-dk FP32 accumulation, same order
//                                 and same ops as baseline => bitwise match)
//   delta = beta_t * (v_t[dv] - pred)
//   sreg += k_t * delta          (in-place register update)
//   out   = <sreg, q_t * scale>
//
// Consequences vs baseline:
//   * zero global traffic on state_ws (baseline did 3*D*D words per t-step)
//   * zero __syncthreads (columns are lane-private; no cross-lane coupling)
//   * zero_state_kernel launch skipped entirely on this path
//   * k_t / q_t loads are same-address per warp -> hardware broadcast
//   * v_t / out accesses are fully coalesced across lanes
// ---------------------------------------------------------------------------
template <int DT>
__global__ void delta_rule_reg_kernel(
    const float* q, const float* k, const float* v, const float* beta,
    float* out, int BH, int T, float scale
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;
    int dv = threadIdx.x;
    if (dv >= DT) return;  // no cross-lane sync in this kernel: safe early exit

    // Lane-private state column, initialized to zero (matches zero_state_kernel).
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

        // predict: pred = S[:,dv] . k_t   (dk ascending, FP32 accumulate)
        float pred = 0.0f;
#pragma unroll
        for (int dk = 0; dk < DT; ++dk) {
            pred += sreg[dk] * kt[dk];
        }

        float delta = bt * (vt[dv] - pred);

        // state update: S[:,dv] += k_t * delta
#pragma unroll
        for (int dk = 0; dk < DT; ++dk) {
            sreg[dk] += kt[dk] * delta;
        }

        // output: o = S[:,dv] . (q_t * scale)   (same op order as baseline)
        float oacc = 0.0f;
#pragma unroll
        for (int dk = 0; dk < DT; ++dk) {
            oacc += sreg[dk] * (qt[dk] * scale);
        }
        out[base + dv] = oacc;
    }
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
