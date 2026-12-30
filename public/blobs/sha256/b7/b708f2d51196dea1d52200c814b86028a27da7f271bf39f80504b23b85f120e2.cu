#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static constexpr float GDN_LOG2E = 1.44269504088896340736f;

struct gdn_replay_args {
    const float *   pk;
    const float *   pv;
    const float *   pgb;
    const int32_t * n_rep;
    int64_t         sk1, sk2, sk3;
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int64_t         n_pend;
    bool            keep;
    float *         st[4];
    int64_t         st2[4];
    int64_t         st3[4];
};

static __device__ __forceinline__ float gdn_fast_expf(float x) {
    return exp2f(x * GDN_LOG2E);
}

// 16-lane Wave64 kernel (4 cols/wave, 384 waves on S=1) for tiny S=1 decode (c1: 14.59us, 1.28x!)
template <bool replay>
__launch_bounds__(64)
static __global__ void xcore_gdn_128_wave64_16lane_kernel(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ curr_state,
        float * __restrict__ dst,
        float * __restrict__ state_out,
        const int64_t H,
        const int64_t n_tokens,
        const int64_t sq1, const int64_t sq2, const int64_t sq3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sb1, const int64_t sb2, const int64_t sb3,
        const uint3 neqk1_magic,
        const uint3 rq3_magic,
        const float scale,
        const bool v_upper64_zero,
        const gdn_replay_args rep) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const uint32_t col_blk  = blockIdx.z;
    const int      tid      = threadIdx.x;

    const int hw        = tid >> 5;
    const int hlane     = tid & 31;
    const int col_local = tid >> 4;
    const int col       = (int) col_blk * 4 + col_local;
    const int lane_c    = tid & 15;

    const uint32_t iq1 = (h_idx % neqk1_magic.z);
    const uint32_t iq3 = (sequence / rq3_magic.z);

    const int64_t head_st_off = ((int64_t) sequence * H + h_idx) * (128 * 128);
    const int64_t col_st_off  = head_st_off + (int64_t) col * 128;

    const float4 * st_in = reinterpret_cast<const float4 *>(curr_state + col_st_off);
    float4 s0 = st_in[lane_c];
    float4 s1 = st_in[lane_c + 16];

    __shared__ float4 sm_qk[2][32];
    __shared__ float  sm_v[4];
    __shared__ float  sm_sc[2];

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int tr = 0; tr < n_r; ++tr) {
            if (hw == 1) {
                const float * kt = pk + (int64_t) tr * rep.sk2 + hlane * 4;
                sm_qk[1][hlane] = ((((uintptr_t) kt) & 15u) == 0u)
                    ? reinterpret_cast<const float4 *>(kt)[0]
                    : make_float4(kt[0], kt[1], kt[2], kt[3]);
            } else if (tid < 4) {
                sm_v[tid] = pv[(int64_t) tr * rep.sv2 + (int) col_blk * 4 + tid];
            } else if (tid == 4) {
                sm_sc[0] = pgb[(int64_t) tr * rep.sg2];
            } else if (tid == 5) {
                sm_sc[1] = pgb[(int64_t) (rep.n_pend + tr) * rep.sg2];
            }
            __syncwarp();

            const float g_log    = sm_sc[0];
            const float beta_val = sm_sc[1];
            const float4 k0 = sm_qk[1][lane_c];
            const float4 k1 = sm_qk[1][lane_c + 16];

            float kv = s0.x*k0.x + s0.y*k0.y + s0.z*k0.z + s0.w*k0.w
                     + s1.x*k1.x + s1.y*k1.y + s1.z*k1.z + s1.w*k1.w;
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 8);
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 4);
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 2);
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 1);

            if (g_log == 0.0f) {
                const float delta = (sm_v[col_local] - kv) * beta_val;
                s0.x = fmaf(k0.x, delta, s0.x); s0.y = fmaf(k0.y, delta, s0.y); s0.z = fmaf(k0.z, delta, s0.z); s0.w = fmaf(k0.w, delta, s0.w);
                s1.x = fmaf(k1.x, delta, s1.x); s1.y = fmaf(k1.y, delta, s1.y); s1.z = fmaf(k1.z, delta, s1.z); s1.w = fmaf(k1.w, delta, s1.w);
            } else {
                const float g_val = gdn_fast_expf(g_log);
                const float delta = (sm_v[col_local] - g_val * kv) * beta_val;
                s0.x = fmaf(g_val, s0.x, k0.x * delta); s0.y = fmaf(g_val, s0.y, k0.y * delta); s0.z = fmaf(g_val, s0.z, k0.z * delta); s0.w = fmaf(g_val, s0.w, k0.w * delta);
                s1.x = fmaf(g_val, s1.x, k1.x * delta); s1.y = fmaf(g_val, s1.y, k1.y * delta); s1.z = fmaf(g_val, s1.z, k1.z * delta); s1.w = fmaf(g_val, s1.w, k1.w * delta);
            }
            __syncwarp();
        }

        if (rep.keep) {
            float4 * st_o = reinterpret_cast<float4 *>(state_out + col_st_off);
            st_o[lane_c]      = s0;
            st_o[lane_c + 16] = s1;
            if (v_upper64_zero && state_out != curr_state) {
                const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 * st_z = reinterpret_cast<float4 *>(state_out + col_st_off + 64 * 128);
                st_z[lane_c] = z4; st_z[lane_c + 16] = z4;
            }
        }
    }

    if (n_tokens > 0) {
        const float * q_base = q + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
        const float * k_base = k + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
        const float * v_base = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1;
        const int64_t gb_base = (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
        float * attn_data = dst + ((int64_t) sequence * n_tokens * H + h_idx) * 128;

        const bool qk_aligned = ((((uintptr_t) q_base | (uintptr_t) k_base) & 15u) == 0u) && ((sq2 & 3) == 0);
        const float * src0 = (hw == 0 ? q_base : k_base) + hlane * 4;
        float4 cur_qk = qk_aligned ? reinterpret_cast<const float4 *>(src0)[0]
                                   : make_float4(src0[0], src0[1], src0[2], src0[3]);

        for (int64_t t = 0; t < n_tokens; ++t) {
            sm_qk[hw][hlane] = cur_qk;

            float4 next_qk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t + 1 < n_tokens) {
                const float * src_n = (hw == 0 ? q_base : k_base) + (t + 1) * sq2 + hlane * 4;
                next_qk = qk_aligned ? reinterpret_cast<const float4 *>(src_n)[0]
                                     : make_float4(src_n[0], src_n[1], src_n[2], src_n[3]);
            }

            if (tid < 4) {
                sm_v[tid] = v_base[t * sv2 + (int) col_blk * 4 + tid];
            } else if (tid == 4) {
                sm_sc[0] = g[gb_base + t * sb2];
            } else if (tid == 5) {
                sm_sc[1] = beta[gb_base + t * sb2];
            }
            __syncwarp();

            const float g_log    = sm_sc[0];
            const float beta_val = sm_sc[1];
            const float v_cur    = sm_v[col_local];

            if constexpr (replay) {
                if (rep.st[0] != nullptr && t < rep.n_pend) {
                    if (col_blk == 0 && hw == 1 && h_idx < neqk1_magic.z) {
                        float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * 128;
                        reinterpret_cast<float4 *>(dk)[hlane] = sm_qk[1][hlane];
                    }
                    if (lane_c == 0) {
                        float * dv = rep.st[1] + sequence * rep.st3[1] + t * rep.st2[1] + h_idx * 128;
                        dv[col] = v_cur;
                        if (v_upper64_zero) dv[col + 64] = 0.0f;
                    }
                    if (col_blk == 0 && tid == 0) {
                        rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                        rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                    }
                }
            }

            const float4 k0 = sm_qk[1][lane_c];
            const float4 k1 = sm_qk[1][lane_c + 16];

            float kv = s0.x*k0.x + s0.y*k0.y + s0.z*k0.z + s0.w*k0.w
                     + s1.x*k1.x + s1.y*k1.y + s1.z*k1.z + s1.w*k1.w;
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 8);
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 4);
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 2);
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 1);

            if (g_log == 0.0f) {
                const float delta = (v_cur - kv) * beta_val;
                s0.x = fmaf(k0.x, delta, s0.x); s0.y = fmaf(k0.y, delta, s0.y); s0.z = fmaf(k0.z, delta, s0.z); s0.w = fmaf(k0.w, delta, s0.w);
                s1.x = fmaf(k1.x, delta, s1.x); s1.y = fmaf(k1.y, delta, s1.y); s1.z = fmaf(k1.z, delta, s1.z); s1.w = fmaf(k1.w, delta, s1.w);
            } else {
                const float g_val = gdn_fast_expf(g_log);
                const float delta = (v_cur - g_val * kv) * beta_val;
                s0.x = fmaf(g_val, s0.x, k0.x * delta); s0.y = fmaf(g_val, s0.y, k0.y * delta); s0.z = fmaf(g_val, s0.z, k0.z * delta); s0.w = fmaf(g_val, s0.w, k0.w * delta);
                s1.x = fmaf(g_val, s1.x, k1.x * delta); s1.y = fmaf(g_val, s1.y, k1.y * delta); s1.z = fmaf(g_val, s1.z, k1.z * delta); s1.w = fmaf(g_val, s1.w, k1.w * delta);
            }

            const float4 q0 = sm_qk[0][lane_c];
            const float4 q1 = sm_qk[0][lane_c + 16];
            float attn = s0.x*q0.x + s0.y*q0.y + s0.z*q0.z + s0.w*q0.w
                       + s1.x*q1.x + s1.y*q1.y + s1.z*q1.z + s1.w*q1.w;
            attn += __shfl_xor_sync(0xffffffffffffffffULL, attn, 8);
            attn += __shfl_xor_sync(0xffffffffffffffffULL, attn, 4);
            attn += __shfl_xor_sync(0xffffffffffffffffULL, attn, 2);
            attn += __shfl_xor_sync(0xffffffffffffffffULL, attn, 1);
            if (lane_c == 0) {
                attn_data[col] = attn * scale;
                if (v_upper64_zero) attn_data[col + 64] = 0.0f;
            }

            attn_data += 128 * H;
            if (t + 1 < n_tokens) {
                cur_qk = next_qk;
                __syncwarp();
            }
        }
    }

    if (!(replay && rep.keep)) {
        float4 * st_o = reinterpret_cast<float4 *>(state_out + col_st_off);
        st_o[lane_c]      = s0;
        st_o[lane_c + 16] = s1;
        if (v_upper64_zero && state_out != curr_state) {
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 * st_z = reinterpret_cast<float4 *>(state_out + col_st_off + 64 * 128);
            st_z[lane_c] = z4; st_z[lane_c + 16] = z4;
        }
    }
}

// 8-lane Wave64 kernel (8 cols/wave) for batched S>1 decode & multi-token non-WY (c2, c3)
template <bool replay>
__launch_bounds__(64)
static __global__ void xcore_gdn_128_wave64_8lane_kernel(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ curr_state,
        float * __restrict__ dst,
        float * __restrict__ state_out,
        const int64_t H,
        const int64_t n_tokens,
        const int64_t sq1, const int64_t sq2, const int64_t sq3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sb1, const int64_t sb2, const int64_t sb3,
        const uint3 neqk1_magic,
        const uint3 rq3_magic,
        const float scale,
        const bool v_upper64_zero,
        const gdn_replay_args rep) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const uint32_t col_blk  = blockIdx.z;
    const int      tid      = threadIdx.x;

    const int hw        = tid >> 5;
    const int hlane     = tid & 31;
    const int col_local = tid >> 3;
    const int col       = (int) col_blk * 8 + col_local;
    const int lane_c    = tid & 7;

    const uint32_t iq1 = (h_idx % neqk1_magic.z);
    const uint32_t iq3 = (sequence / rq3_magic.z);

    const int64_t head_st_off = ((int64_t) sequence * H + h_idx) * (128 * 128);
    const int64_t col_st_off  = head_st_off + (int64_t) col * 128;

    const float4 * st_in = reinterpret_cast<const float4 *>(curr_state + col_st_off);
    float4 s0 = st_in[lane_c];
    float4 s1 = st_in[lane_c + 8];
    float4 s2 = st_in[lane_c + 16];
    float4 s3 = st_in[lane_c + 24];

    __shared__ float4 sm_qk[2][32];
    __shared__ float  sm_v[8];
    __shared__ float  sm_sc[2];

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int tr = 0; tr < n_r; ++tr) {
            if (hw == 1) {
                const float * kt = pk + (int64_t) tr * rep.sk2 + hlane * 4;
                sm_qk[1][hlane] = ((((uintptr_t) kt) & 15u) == 0u)
                    ? reinterpret_cast<const float4 *>(kt)[0]
                    : make_float4(kt[0], kt[1], kt[2], kt[3]);
            } else if (tid < 8) {
                sm_v[tid] = pv[(int64_t) tr * rep.sv2 + (int) col_blk * 8 + tid];
            } else if (tid == 8) {
                sm_sc[0] = pgb[(int64_t) tr * rep.sg2];
            } else if (tid == 9) {
                sm_sc[1] = pgb[(int64_t) (rep.n_pend + tr) * rep.sg2];
            }
            __syncwarp();

            const float g_log    = sm_sc[0];
            const float beta_val = sm_sc[1];
            const float4 k0 = sm_qk[1][lane_c];
            const float4 k1 = sm_qk[1][lane_c + 8];
            const float4 k2 = sm_qk[1][lane_c + 16];
            const float4 k3 = sm_qk[1][lane_c + 24];

            float kv = s0.x*k0.x + s0.y*k0.y + s0.z*k0.z + s0.w*k0.w
                     + s1.x*k1.x + s1.y*k1.y + s1.z*k1.z + s1.w*k1.w
                     + s2.x*k2.x + s2.y*k2.y + s2.z*k2.z + s2.w*k2.w
                     + s3.x*k3.x + s3.y*k3.y + s3.z*k3.z + s3.w*k3.w;
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 4);
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 2);
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 1);

            if (g_log == 0.0f) {
                const float delta = (sm_v[col_local] - kv) * beta_val;
                s0.x = fmaf(k0.x, delta, s0.x); s0.y = fmaf(k0.y, delta, s0.y); s0.z = fmaf(k0.z, delta, s0.z); s0.w = fmaf(k0.w, delta, s0.w);
                s1.x = fmaf(k1.x, delta, s1.x); s1.y = fmaf(k1.y, delta, s1.y); s1.z = fmaf(k1.z, delta, s1.z); s1.w = fmaf(k1.w, delta, s1.w);
                s2.x = fmaf(k2.x, delta, s2.x); s2.y = fmaf(k2.y, delta, s2.y); s2.z = fmaf(k2.z, delta, s2.z); s2.w = fmaf(k2.w, delta, s2.w);
                s3.x = fmaf(k3.x, delta, s3.x); s3.y = fmaf(k3.y, delta, s3.y); s3.z = fmaf(k3.z, delta, s3.z); s3.w = fmaf(k3.w, delta, s3.w);
            } else {
                const float g_val = gdn_fast_expf(g_log);
                const float delta = (sm_v[col_local] - g_val * kv) * beta_val;
                s0.x = fmaf(g_val, s0.x, k0.x * delta); s0.y = fmaf(g_val, s0.y, k0.y * delta); s0.z = fmaf(g_val, s0.z, k0.z * delta); s0.w = fmaf(g_val, s0.w, k0.w * delta);
                s1.x = fmaf(g_val, s1.x, k1.x * delta); s1.y = fmaf(g_val, s1.y, k1.y * delta); s1.z = fmaf(g_val, s1.z, k1.z * delta); s1.w = fmaf(g_val, s1.w, k1.w * delta);
                s2.x = fmaf(g_val, s2.x, k2.x * delta); s2.y = fmaf(g_val, s2.y, k2.y * delta); s2.z = fmaf(g_val, s2.z, k2.z * delta); s2.w = fmaf(g_val, s2.w, k2.w * delta);
                s3.x = fmaf(g_val, s3.x, k3.x * delta); s3.y = fmaf(g_val, s3.y, k3.y * delta); s3.z = fmaf(g_val, s3.z, k3.z * delta); s3.w = fmaf(g_val, s3.w, k3.w * delta);
            }
            __syncwarp();
        }

        if (rep.keep) {
            float4 * st_o = reinterpret_cast<float4 *>(state_out + col_st_off);
            st_o[lane_c]      = s0;
            st_o[lane_c + 8]  = s1;
            st_o[lane_c + 16] = s2;
            st_o[lane_c + 24] = s3;
            if (v_upper64_zero && state_out != curr_state) {
                const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 * st_z = reinterpret_cast<float4 *>(state_out + col_st_off + 64 * 128);
                st_z[lane_c] = z4; st_z[lane_c + 8] = z4; st_z[lane_c + 16] = z4; st_z[lane_c + 24] = z4;
            }
        }
    }

    if (n_tokens > 0) {
        const float * q_base = q + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
        const float * k_base = k + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
        const float * v_base = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1;
        const int64_t gb_base = (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
        float * attn_data = dst + ((int64_t) sequence * n_tokens * H + h_idx) * 128;

        const bool qk_aligned = ((((uintptr_t) q_base | (uintptr_t) k_base) & 15u) == 0u) && ((sq2 & 3) == 0);
        const float * src0 = (hw == 0 ? q_base : k_base) + hlane * 4;
        float4 cur_qk = qk_aligned ? reinterpret_cast<const float4 *>(src0)[0]
                                   : make_float4(src0[0], src0[1], src0[2], src0[3]);

        for (int64_t t = 0; t < n_tokens; ++t) {
            sm_qk[hw][hlane] = cur_qk;

            float4 next_qk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t + 1 < n_tokens) {
                const float * src_n = (hw == 0 ? q_base : k_base) + (t + 1) * sq2 + hlane * 4;
                next_qk = qk_aligned ? reinterpret_cast<const float4 *>(src_n)[0]
                                     : make_float4(src_n[0], src_n[1], src_n[2], src_n[3]);
            }

            if (tid < 8) {
                sm_v[tid] = v_base[t * sv2 + (int) col_blk * 8 + tid];
            } else if (tid == 8) {
                sm_sc[0] = g[gb_base + t * sb2];
            } else if (tid == 9) {
                sm_sc[1] = beta[gb_base + t * sb2];
            }
            __syncwarp();

            const float g_log    = sm_sc[0];
            const float beta_val = sm_sc[1];

            if constexpr (replay) {
                if (rep.st[0] != nullptr && t < rep.n_pend) {
                    if (col_blk == 0 && hw == 1 && h_idx < neqk1_magic.z) {
                        float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * 128;
                        const float4 kv4 = sm_qk[1][hlane];
                        dk[hlane * 4 + 0] = kv4.x; dk[hlane * 4 + 1] = kv4.y;
                        dk[hlane * 4 + 2] = kv4.z; dk[hlane * 4 + 3] = kv4.w;
                    }
                    if (lane_c == 0) {
                        float * dv = rep.st[1] + sequence * rep.st3[1] + t * rep.st2[1] + h_idx * 128;
                        dv[col] = sm_v[col_local];
                        if (v_upper64_zero) dv[col + 64] = 0.0f;
                    }
                    if (col_blk == 0 && tid == 0) {
                        rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                        rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                    }
                }
            }

            const float4 k0 = sm_qk[1][lane_c];
            const float4 k1 = sm_qk[1][lane_c + 8];
            const float4 k2 = sm_qk[1][lane_c + 16];
            const float4 k3 = sm_qk[1][lane_c + 24];

            float kv = s0.x*k0.x + s0.y*k0.y + s0.z*k0.z + s0.w*k0.w
                     + s1.x*k1.x + s1.y*k1.y + s1.z*k1.z + s1.w*k1.w
                     + s2.x*k2.x + s2.y*k2.y + s2.z*k2.z + s2.w*k2.w
                     + s3.x*k3.x + s3.y*k3.y + s3.z*k3.z + s3.w*k3.w;
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 4);
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 2);
            kv += __shfl_xor_sync(0xffffffffffffffffULL, kv, 1);

            if (g_log == 0.0f) {
                const float delta = (sm_v[col_local] - kv) * beta_val;
                s0.x = fmaf(k0.x, delta, s0.x); s0.y = fmaf(k0.y, delta, s0.y); s0.z = fmaf(k0.z, delta, s0.z); s0.w = fmaf(k0.w, delta, s0.w);
                s1.x = fmaf(k1.x, delta, s1.x); s1.y = fmaf(k1.y, delta, s1.y); s1.z = fmaf(k1.z, delta, s1.z); s1.w = fmaf(k1.w, delta, s1.w);
                s2.x = fmaf(k2.x, delta, s2.x); s2.y = fmaf(k2.y, delta, s2.y); s2.z = fmaf(k2.z, delta, s2.z); s2.w = fmaf(k2.w, delta, s2.w);
                s3.x = fmaf(k3.x, delta, s3.x); s3.y = fmaf(k3.y, delta, s3.y); s3.z = fmaf(k3.z, delta, s3.z); s3.w = fmaf(k3.w, delta, s3.w);
            } else {
                const float g_val = gdn_fast_expf(g_log);
                const float delta = (sm_v[col_local] - g_val * kv) * beta_val;
                s0.x = fmaf(g_val, s0.x, k0.x * delta); s0.y = fmaf(g_val, s0.y, k0.y * delta); s0.z = fmaf(g_val, s0.z, k0.z * delta); s0.w = fmaf(g_val, s0.w, k0.w * delta);
                s1.x = fmaf(g_val, s1.x, k1.x * delta); s1.y = fmaf(g_val, s1.y, k1.y * delta); s1.z = fmaf(g_val, s1.z, k1.z * delta); s1.w = fmaf(g_val, s1.w, k1.w * delta);
                s2.x = fmaf(g_val, s2.x, k2.x * delta); s2.y = fmaf(g_val, s2.y, k2.y * delta); s2.z = fmaf(g_val, s2.z, k2.z * delta); s2.w = fmaf(g_val, s2.w, k2.w * delta);
                s3.x = fmaf(g_val, s3.x, k3.x * delta); s3.y = fmaf(g_val, s3.y, k3.y * delta); s3.z = fmaf(g_val, s3.z, k3.z * delta); s3.w = fmaf(g_val, s3.w, k3.w * delta);
            }

            const float4 q0 = sm_qk[0][lane_c];
            const float4 q1 = sm_qk[0][lane_c + 8];
            const float4 q2 = sm_qk[0][lane_c + 16];
            const float4 q3 = sm_qk[0][lane_c + 24];
            float attn = s0.x*q0.x + s0.y*q0.y + s0.z*q0.z + s0.w*q0.w
                       + s1.x*q1.x + s1.y*q1.y + s1.z*q1.z + s1.w*q1.w
                       + s2.x*q2.x + s2.y*q2.y + s2.z*q2.z + s2.w*q2.w
                       + s3.x*q3.x + s3.y*q3.y + s3.z*q3.z + s3.w*q3.w;
            attn += __shfl_xor_sync(0xffffffffffffffffULL, attn, 4);
            attn += __shfl_xor_sync(0xffffffffffffffffULL, attn, 2);
            attn += __shfl_xor_sync(0xffffffffffffffffULL, attn, 1);
            if (lane_c == 0) {
                attn_data[col] = attn * scale;
                if (v_upper64_zero) attn_data[col + 64] = 0.0f;
            }

            attn_data += 128 * H;
            if (t + 1 < n_tokens) {
                cur_qk = next_qk;
                __syncwarp();
            }
        }
    }

    if (!(replay && rep.keep)) {
        float4 * st_o = reinterpret_cast<float4 *>(state_out + col_st_off);
        st_o[lane_c]      = s0;
        st_o[lane_c + 8]  = s1;
        st_o[lane_c + 16] = s2;
        st_o[lane_c + 24] = s3;
        if (v_upper64_zero && state_out != curr_state) {
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 * st_z = reinterpret_cast<float4 *>(state_out + col_st_off + 64 * 128);
            st_z[lane_c] = z4; st_z[lane_c + 8] = z4; st_z[lane_c + 16] = z4; st_z[lane_c + 24] = z4;
        }
    }
}

struct alignas(128) XcoreGdnWyChunkBuf {
    uint2  W_frags[3][8][64];     // [bm][bi][lane]
    uint2  K_frags[3][8][64];     // [bm][bi][lane]
    uint2  Q_frags[3][8][64];     // [bq][bi][lane]
    uint2  A_qk_frags[6][64];     // packed lower-tri: bq*(bq+1)/2 + bm
    uint2  U_0_tiles[4][3][64];   // [bc=0..3][bm][lane], 4x fp16 packed
    float  exp_G_step[48];
    float  exp_G_end;
    float  _pad[15];
};

using xcore_gdn_v2u = __NATIVE_VECTOR__(2, uint32_t);

static __device__ __forceinline__ xcore_gdn_v2u xcore_gdn_u2_to_v2u(uint2 u) {
    xcore_gdn_v2u res;
    res[0] = u.x;
    res[1] = u.y;
    return res;
}

static __device__ __forceinline__ xcore_gdn_v2u xcore_gdn_pack_h4_aligned(const __half * ptr) {
    const uint2 u = *reinterpret_cast<const uint2 *>(ptr);
    xcore_gdn_v2u res;
    res[0] = u.x;
    res[1] = u.y;
    return res;
}

static __device__ __forceinline__ xcore_gdn_v2u xcore_gdn_pack_4_halves(
        __half h0, __half h1, __half h2, __half h3) {
    const __half2 p0 = __halves2half2(h0, h1);
    const __half2 p1 = __halves2half2(h2, h3);
    xcore_gdn_v2u res;
    res[0] = *reinterpret_cast<const uint32_t *>(&p0);
    res[1] = *reinterpret_cast<const uint32_t *>(&p1);
    return res;
}

template <bool has_rep_st>
__launch_bounds__(256)
static __global__ void xcore_gdn_wy_stage1_prep_kernel(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        XcoreGdnWyChunkBuf * __restrict__ ws_bufs,
        const int64_t H,
        const int64_t n_tokens,
        const int     num_chunks,
        const int64_t sq1, const int64_t sq2, const int64_t sq3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sb1, const int64_t sb2, const int64_t sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        const gdn_replay_args rep) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      cidx     = (int) blockIdx.z;
    const int      tid      = threadIdx.x;
    const int      wave     = tid >> 6;
    const int      lane     = tid & 63;
    const int      idx16    = lane & 15;
    const int      grp      = lane >> 4;

    const uint32_t iq1 = (h_idx % neqk1_magic.z);
    const uint32_t iq3 = (sequence / rq3_magic.z);

    const int64_t m_base = (int64_t) cidx * 48;
    const int     M_cur  = (m_base + 48 <= n_tokens) ? 48 : (int) (n_tokens - m_base);

    const float * q_base  = q + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * k_base  = k + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
    const float * v_base  = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1;
    const int64_t gb_base = (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;

    XcoreGdnWyChunkBuf * buf = ws_bufs + (((size_t) sequence * H + h_idx) * num_chunks + cidx);

    // Total LDS = 12672 + 18816 + 768 = 32,256 B (< 32 KiB -> 2 CTAs/CU), stride=49 eliminates bank conflicts
    __shared__ __half sm_k[48][132];
    __shared__ float  sm_LT[96][49];
    __shared__ float  sm_beta[48];
    __shared__ float  sm_G[48];
    __shared__ float  sm_beta_expG[48];
    __shared__ float  sm_exp_Gend_m_G[48];

    // 1. Single-pass load K & all 48 rows of Q + parallel Wave0 G scan
    __half (*sm_q)[132]        = reinterpret_cast<__half (*)[132]>(sm_LT);
    __half (*sm_aqk_w)[16][20] = reinterpret_cast<__half (*)[16][20]>(&sm_q[48][0]);

    const int hw    = tid >> 5;
    const int hlane = tid & 31;
    const bool qk_aligned = ((((uintptr_t) q_base | (uintptr_t) k_base) & 15u) == 0u) && ((sq2 & 3) == 0);
    for (int it = 0; it < 6; ++it) {
        const int m = hw * 6 + it;
        float4 kv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (m < M_cur) {
            const float * kp = k_base + (m_base + m) * sq2 + hlane * 4;
            const float * qp = q_base + (m_base + m) * sq2 + hlane * 4;
            kv4 = qk_aligned ? reinterpret_cast<const float4 *>(kp)[0]
                             : make_float4(kp[0], kp[1], kp[2], kp[3]);
            qv4 = qk_aligned ? reinterpret_cast<const float4 *>(qp)[0]
                             : make_float4(qp[0], qp[1], qp[2], qp[3]);
            if constexpr (has_rep_st) {
                if (cidx == 0 && m < rep.n_pend && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + m * rep.st2[0] + h_idx * 128;
                    reinterpret_cast<float4 *>(dk)[hlane] = kv4;
                }
            }
        }
        const __half2 kh01 = __floats2half2_rn(kv4.x, kv4.y);
        const __half2 kh23 = __floats2half2_rn(kv4.z, kv4.w);
        reinterpret_cast<uint2 *>(sm_k[m])[hlane] = make_uint2(
            *reinterpret_cast<const uint32_t *>(&kh01),
            *reinterpret_cast<const uint32_t *>(&kh23));
        const __half2 qh01 = __floats2half2_rn(qv4.x, qv4.y);
        const __half2 qh23 = __floats2half2_rn(qv4.z, qv4.w);
        reinterpret_cast<uint2 *>(sm_q[m])[hlane] = make_uint2(
            *reinterpret_cast<const uint32_t *>(&qh01),
            *reinterpret_cast<const uint32_t *>(&qh23));
    }

    if (wave == 0) {
        float bv = 0.0f;
        float g_log = 0.0f;
        if (lane < M_cur) {
            const int64_t gbi = gb_base + (m_base + lane) * sb2;
            bv = beta[gbi];
            g_log = g[gbi];
            if constexpr (has_rep_st) {
                if (cidx == 0 && lane < rep.n_pend) {
                    rep.st[2][sequence * rep.st3[2] + lane * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + lane * rep.st2[3] + h_idx] = bv;
                }
            }
        }
        const int hlane32 = lane & 31;
        float acc_g = g_log;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xffffffffffffffffULL, acc_g, off, 32);
            if (hlane32 >= off) acc_g += up;
        }
        if (lane < 48) sm_G[lane] = acc_g;
        __threadfence_block();
        if (lane >= 32 && lane < 48) {
            acc_g += sm_G[31];
            sm_G[lane] = acc_g;
        }
        __threadfence_block();
        if (lane < 48) {
            const float G_end_w = sm_G[47];
            const float eg = gdn_fast_expf(acc_g);
            sm_beta[lane] = bv;
            sm_beta_expG[lane] = bv * eg;
            sm_exp_Gend_m_G[lane] = gdn_fast_expf(G_end_w - acc_g);
            buf->exp_G_step[lane] = eg;
            if (lane == 47) buf->exp_G_end = eg;
        }
    }
    __syncthreads();

    // 2. Wave 0..2 compute 6-tile A_qk; Wave 3 overlaps Q_frags + half K_frags global writes
    if (wave < 3) {
        const int bq_list[3][2] = {{0, 2}, {1, 2}, {1, 2}};
        const int bm_list[3][2] = {{0, 0}, {0, 1}, {1, 2}};
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int bq = bq_list[wave][t];
            const int bm = bm_list[wave][t];
            v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int bk = 0; bk < 8; ++bk) {
                v2u a_frag = xcore_gdn_pack_h4_aligned(&sm_q[bq * 16 + idx16][bk * 16 + grp * 4]);
                v2u b_frag = xcore_gdn_pack_h4_aligned(&sm_k[bm * 16 + idx16][bk * 16 + grp * 4]);
                acc = __builtin_mxc_mma_16x16x16f16(a_frag, b_frag, acc);
            }
            const int   col_j = bm * 16 + idx16;
            const float Gj    = sm_G[col_j];
            #pragma unroll
            for (int vi = 0; vi < 4; ++vi) {
                const int r_loc = grp * 4 + vi;
                const int row_m = bq * 16 + r_loc;
                float val = 0.0f;
                if (row_m < M_cur && col_j <= row_m) {
                    val = gdn_fast_expf(sm_G[row_m] - Gj) * acc[vi];
                }
                sm_aqk_w[wave][r_loc][idx16] = __float2half(val);
            }
            __threadfence_block();
            const int aqk_idx = (bq * (bq + 1)) / 2 + bm;
            buf->A_qk_frags[aqk_idx][lane] = *reinterpret_cast<const uint2 *>(&sm_aqk_w[wave][idx16][grp * 4]);
        }
    } else {
        for (int bi = 0; bi < 8; ++bi) {
            for (int bq = 0; bq < 3; ++bq) {
                buf->Q_frags[bq][bi][lane] = *reinterpret_cast<const uint2 *>(&sm_q[bq * 16 + idx16][bi * 16 + grp * 4]);
            }
        }
        for (int bi = 0; bi < 4; ++bi) {
            const int i_col = bi * 16 + idx16;
            for (int bm = 0; bm < 3; ++bm) {
                const int m0 = bm * 16 + grp * 4;
                const float k0 = __half2float(sm_k[m0 + 0][i_col]) * sm_exp_Gend_m_G[m0 + 0];
                const float k1 = __half2float(sm_k[m0 + 1][i_col]) * sm_exp_Gend_m_G[m0 + 1];
                const float k2 = __half2float(sm_k[m0 + 2][i_col]) * sm_exp_Gend_m_G[m0 + 2];
                const float k3 = __half2float(sm_k[m0 + 3][i_col]) * sm_exp_Gend_m_G[m0 + 3];
                const __half2 p0 = __floats2half2_rn(k0, k1);
                const __half2 p1 = __floats2half2_rn(k2, k3);
                buf->K_frags[bm][bi][lane] = make_uint2(
                    *reinterpret_cast<const uint32_t *>(&p0),
                    *reinterpret_cast<const uint32_t *>(&p1));
            }
        }
    }
    __syncthreads();

    // 3. Wave 0..2 compute K @ K^T (6 lower-tri tiles -> sm_L); Wave 3 finishes K_frags
    float (*sm_L)[49] = &sm_LT[0];
    float (*sm_T)[49] = &sm_LT[48];

    if (wave < 3) {
        const int bi_list[3][2] = {{0, 2}, {1, 2}, {1, 2}};
        const int bj_list[3][2] = {{0, 0}, {0, 1}, {1, 2}};
        for (int t = 0; t < 2; ++t) {
            const int bi = bi_list[wave][t];
            const int bj = bj_list[wave][t];
            v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int bk = 0; bk < 8; ++bk) {
                v2u a_frag = xcore_gdn_pack_h4_aligned(&sm_k[bi * 16 + idx16][bk * 16 + grp * 4]);
                v2u b_frag = xcore_gdn_pack_h4_aligned(&sm_k[bj * 16 + idx16][bk * 16 + grp * 4]);
                acc = __builtin_mxc_mma_16x16x16f16(a_frag, b_frag, acc);
            }
            const int   col_j = bj * 16 + idx16;
            const float Gj    = sm_G[col_j];
            #pragma unroll
            for (int vi = 0; vi < 4; ++vi) {
                const int row_m = bi * 16 + grp * 4 + vi;
                float val = 0.0f;
                if (row_m > col_j) {
                    val = sm_beta[row_m] * gdn_fast_expf(sm_G[row_m] - Gj) * acc[vi];
                } else if (row_m == col_j) {
                    val = 1.0f;
                }
                sm_L[row_m][col_j] = val;
            }
        }
    } else {
        for (int bi = 4; bi < 8; ++bi) {
            const int i_col = bi * 16 + idx16;
            for (int bm = 0; bm < 3; ++bm) {
                const int m0 = bm * 16 + grp * 4;
                const float k0 = __half2float(sm_k[m0 + 0][i_col]) * sm_exp_Gend_m_G[m0 + 0];
                const float k1 = __half2float(sm_k[m0 + 1][i_col]) * sm_exp_Gend_m_G[m0 + 1];
                const float k2 = __half2float(sm_k[m0 + 2][i_col]) * sm_exp_Gend_m_G[m0 + 2];
                const float k3 = __half2float(sm_k[m0 + 3][i_col]) * sm_exp_Gend_m_G[m0 + 3];
                const __half2 p0 = __floats2half2_rn(k0, k1);
                const __half2 p1 = __floats2half2_rn(k2, k3);
                buf->K_frags[bm][bi][lane] = make_uint2(
                    *reinterpret_cast<const uint32_t *>(&p0),
                    *reinterpret_cast<const uint32_t *>(&p1));
            }
        }
    }
    __syncthreads();

    // 4. Invert 48x48 unit lower-triangular L in exact FP32 -> sm_T[48][49]
    // Analytic 4x4 block inverse + sm_L upper-tri scratch -> 3 fences (was 9) & 4 syncs (was 5)
    if (wave < 3) {
        const int base = wave * 16;
        {
            const int b = (lane >> 4) * 4;
            const int r = (lane >> 2) & 3;
            const int c = lane & 3;
            float val = 0.0f;
            if (r == c) {
                val = 1.0f;
            } else if (r > c) {
                const int rb = base + b;
                if (r == c + 1) {
                    val = -sm_L[rb + r][rb + c];
                } else if (r == 2 && c == 0) {
                    val = fmaf(sm_L[rb + 2][rb + 1], sm_L[rb + 1][rb + 0], -sm_L[rb + 2][rb + 0]);
                } else if (r == 3 && c == 1) {
                    val = fmaf(sm_L[rb + 3][rb + 2], sm_L[rb + 2][rb + 1], -sm_L[rb + 3][rb + 1]);
                } else {
                    const float l10 = sm_L[rb + 1][rb + 0];
                    const float l20 = sm_L[rb + 2][rb + 0];
                    const float l21 = sm_L[rb + 2][rb + 1];
                    const float l30 = sm_L[rb + 3][rb + 0];
                    const float l31 = sm_L[rb + 3][rb + 1];
                    const float l32 = sm_L[rb + 3][rb + 2];
                    const float t20 = fmaf(l21, l10, -l20);
                    val = -(fmaf(l32, t20, fmaf(-l31, l10, l30)));
                }
            }
            sm_T[base + b + r][base + b + c] = val;
        }
        __threadfence_block();

        if (lane < 32) {
            const int b = (lane >> 4) * 8;
            const int r = 4 + ((lane >> 2) & 3);
            const int c = lane & 3;
            float m = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) m = fmaf(sm_L[base + b + r][base + b + p], sm_T[base + b + p][base + b + c], m);
            sm_L[base + b + c][base + b + r] = m;
        }
        __threadfence_block();
        if (lane < 32) {
            const int b = (lane >> 4) * 8;
            const int r = 4 + ((lane >> 2) & 3);
            const int c = lane & 3;
            float s = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) s = fmaf(sm_T[base + b + r][base + b + 4 + p], sm_L[base + b + c][base + b + 4 + p], s);
            sm_T[base + b + r][base + b + c] = -s;
            sm_T[base + b + c][base + b + r] = 0.0f;
        }
        __threadfence_block();

        {
            const int r = 8 + (lane >> 3);
            const int c = lane & 7;
            float m = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) m = fmaf(sm_L[base + r][base + p], sm_T[base + p][base + c], m);
            sm_L[base + c][base + r] = m;
            __threadfence_block();
            float s = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) s = fmaf(sm_T[base + r][base + 8 + p], sm_L[base + c][base + 8 + p], s);
            sm_T[base + r][base + c] = -s;
            sm_T[base + c][base + r] = 0.0f;
        }
    }
    __syncthreads();

    const int r16 = tid >> 4;
    const int c16 = tid & 15;
    {
        float m10 = 0.0f;
        float m21 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            m10 = fmaf(sm_L[16 + r16][p], sm_T[p][c16], m10);
            m21 = fmaf(sm_L[32 + r16][16 + p], sm_T[16 + p][16 + c16], m21);
        }
        sm_L[r16][16 + c16] = m10;
        sm_L[r16][32 + c16] = m21;
    }
    __syncthreads();
    {
        float t10 = 0.0f;
        float t21 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            t10 = fmaf(sm_T[16 + r16][16 + p], sm_L[p][16 + c16], t10);
            t21 = fmaf(sm_T[32 + r16][32 + p], sm_L[p][32 + c16], t21);
        }
        sm_T[16 + r16][c16]      = -t10;
        sm_T[32 + r16][16 + c16] = -t21;
    }
    __syncthreads();
    {
        float m20 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            m20 = fmaf(sm_L[32 + r16][p], sm_T[p][c16], m20);
            m20 = fmaf(sm_L[32 + r16][16 + p], sm_T[16 + p][c16], m20);
        }
        sm_L[r16][16 + c16] = m20;
    }
    __syncthreads();
    {
        float t20 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            t20 = fmaf(sm_T[32 + r16][32 + p], sm_L[p][16 + c16], t20);
        }
        sm_T[32 + r16][c16] = -t20;
    }
    __syncthreads();

    // 5a. Convert sm_T -> sm_T_f16[48][52] (0 bank conflict! 4992 B in sm_LT[0..])
    __half (*sm_T_f16)[52] = reinterpret_cast<__half (*)[52]>(sm_L);
    for (int idx = tid; idx < 48 * 24; idx += 256) {
        const int m  = idx / 24;
        const int p2 = (idx - m * 24) * 2;
        const float v0 = (p2 <= m) ? sm_T[m][p2] : 0.0f;
        const float v1 = (p2 + 1 <= m) ? sm_T[m][p2 + 1] : 0.0f;
        const __half2 h2 = __floats2half2_rn(v0, v1);
        *reinterpret_cast<uint32_t *>(&sm_T_f16[m][p2]) = *reinterpret_cast<const uint32_t *>(&h2);
    }
    __syncthreads();

    // 5b. Scale sm_k -> transposed sm_K_bg_T[128][52] (13312 B at sm_LT + 5120 B, total 18432 B <= 18816 B)
    __half (*sm_K_bg_T)[52] = reinterpret_cast<__half (*)[52]>(reinterpret_cast<char *>(sm_LT) + 5120);
    for (int idx = tid; idx < 48 * 64; idx += 256) {
        const int   m  = idx >> 6;
        const int   i2 = (idx & 63) * 2;
        const float sc = sm_beta_expG[m];
        const __half2 hk = *reinterpret_cast<const __half2 *>(&sm_k[m][i2]);
        const float2  fk = __half22float2(hk);
        sm_K_bg_T[i2 + 0][m] = __float2half(fk.x * sc);
        sm_K_bg_T[i2 + 1][m] = __float2half(fk.y * sc);
    }
    __syncthreads();

    // 6. W = T @ K_bg via aligned 64-bit LDS loads (0 bank conflict!) -> wave-local sm_tile (over sm_k) -> W_frags
    __half (*sm_tile)[16][20] = reinterpret_cast<__half (*)[16][20]>(sm_k);
    for (int bi_off = 0; bi_off < 2; ++bi_off) {
        const int bi = wave * 2 + bi_off;
        for (int bm = 0; bm < 3; ++bm) {
            v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int bp = 0; bp <= bm; ++bp) {
                v2u a_frag = xcore_gdn_pack_h4_aligned(&sm_T_f16[bm * 16 + idx16][bp * 16 + grp * 4]);
                v2u b_frag = xcore_gdn_pack_h4_aligned(&sm_K_bg_T[bi * 16 + idx16][bp * 16 + grp * 4]);
                acc = __builtin_mxc_mma_16x16x16f16(a_frag, b_frag, acc);
            }
            #pragma unroll
            for (int vi = 0; vi < 4; ++vi) {
                sm_tile[wave][grp * 4 + vi][idx16] = __float2half(acc[vi]);
            }
            __threadfence_block();
            buf->W_frags[bm][bi][lane] = *reinterpret_cast<const uint2 *>(&sm_tile[wave][idx16][grp * 4]);
        }
    }
    __syncthreads();

    // 7. Load V_b = diag(beta) * V[:, 0..63] via 128-bit float4 loads -> transposed sm_V_T[64][52] (over sm_K_bg_T)
    __half (*sm_V_T)[52] = sm_K_bg_T;
    const bool v_aligned = ((((uintptr_t) v_base) & 15u) == 0u) && ((sv2 & 3) == 0);
    const int v_row_base = tid >> 4;
    const int v_c4       = (tid & 15) * 4;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int m = it * 16 + v_row_base;
        float4 vv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (m < M_cur) {
            const float * vp = v_base + (m_base + m) * sv2 + v_c4;
            vv4 = v_aligned ? reinterpret_cast<const float4 *>(vp)[0]
                            : make_float4(vp[0], vp[1], vp[2], vp[3]);
            if constexpr (has_rep_st) {
                if (cidx == 0 && m < rep.n_pend) {
                    float * dv = rep.st[1] + sequence * rep.st3[1] + m * rep.st2[1] + h_idx * 128;
                    reinterpret_cast<float4 *>(dv + v_c4)[0]      = vv4;
                    reinterpret_cast<float4 *>(dv + v_c4 + 64)[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            const float bm_val = sm_beta[m];
            vv4.x *= bm_val; vv4.y *= bm_val; vv4.z *= bm_val; vv4.w *= bm_val;
        }
        sm_V_T[v_c4 + 0][m] = __float2half(vv4.x);
        sm_V_T[v_c4 + 1][m] = __float2half(vv4.y);
        sm_V_T[v_c4 + 2][m] = __float2half(vv4.z);
        sm_V_T[v_c4 + 3][m] = __float2half(vv4.w);
    }
    __syncthreads();

    // 8. Compute U_0 = T @ V_b via aligned 64-bit LDS loads from sm_V_T[64][52] -> packed fp16 U_0_tiles
    {
        const int bc = wave;
        for (int bm = 0; bm < 3; ++bm) {
            v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int bp = 0; bp <= bm; ++bp) {
                v2u a_frag = xcore_gdn_pack_h4_aligned(&sm_T_f16[bm * 16 + idx16][bp * 16 + grp * 4]);
                v2u b_frag = xcore_gdn_pack_h4_aligned(&sm_V_T[bc * 16 + idx16][bp * 16 + grp * 4]);
                acc = __builtin_mxc_mma_16x16x16f16(a_frag, b_frag, acc);
            }
            const __half2 u01 = __floats2half2_rn(acc[0], acc[1]);
            const __half2 u23 = __floats2half2_rn(acc[2], acc[3]);
            buf->U_0_tiles[bc][bm][lane] = make_uint2(
                *reinterpret_cast<const uint32_t *>(&u01),
                *reinterpret_cast<const uint32_t *>(&u23));
        }
    }
}

// 4-Wave K-Split Stage 2 with V_SPLIT=8 (192 CTAs for 104 APs, 17.75 KiB LDS -> 3 CTAs/CU)
template <bool has_replay>
__launch_bounds__(256)
static __global__ void xcore_gdn_wy_stage2_4wave_ksplit_kernel(
        const XcoreGdnWyChunkBuf * __restrict__ ws_bufs,
        const float * __restrict__ curr_state,
        float * __restrict__ dst,
        float * __restrict__ state_out,
        const int64_t H,
        const int64_t n_tokens,
        const int     num_chunks,
        const uint3   neqk1_magic,
        const float   scale,
        const gdn_replay_args rep) {
    using v2u = __NATIVE_VECTOR__(2, uint32_t);
    using v4f = __NATIVE_VECTOR__(4, float);

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const uint32_t col_blk  = blockIdx.z;
    const int      tid      = threadIdx.x;
    const int      wave     = tid >> 6;
    const int      lane     = tid & 63;
    const int      idx16    = lane & 15;
    const int      grp      = lane >> 4;

    const int     bi0         = wave * 2;
    const int     bi1         = bi0 + 1;
    const int     col_base    = (int) col_blk * 8;
    const int     u_bc        = (int) (col_blk >> 1);
    const int     u_half      = (int) (col_blk & 1);
    const int64_t head_st_off = ((int64_t) sequence * H + h_idx) * (128 * 128);

    __shared__ __half sm_S[16][132];
    __shared__ __half sm_U_T[16][52];
    __shared__ float4 sm_red[4][6][32];

    for (int i = tid; i < 8 * 132; i += 256) {
        sm_S[8 + (i / 132)][i % 132] = __float2half(0.0f);
    }
    for (int i = tid; i < 8 * 52; i += 256) {
        sm_U_T[8 + (i / 52)][i % 52] = __float2half(0.0f);
    }

    v4f s0 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f s1 = {0.0f, 0.0f, 0.0f, 0.0f};
    if (grp < 2) {
        #pragma unroll
        for (int vi = 0; vi < 4; ++vi) {
            const int64_t row_off = head_st_off + (int64_t) (col_base + grp * 4 + vi) * 128;
            s0[vi] = curr_state[row_off + bi0 * 16 + idx16];
            s1[vi] = curr_state[row_off + bi1 * 16 + idx16];
        }
    }

    if constexpr (has_replay) {
        const uint32_t iq1 = (h_idx % neqk1_magic.z);
        const int      n_r = rep.n_rep[sequence];
        const float *  pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float *  pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float *  pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;
        float (*sm_kv)[4][16] = reinterpret_cast<float (*)[4][16]>(sm_red);

        for (int tr = 0; tr < n_r; ++tr) {
            const int db = tr & 1;
            const float * kt = pk + (int64_t) tr * rep.sk2;
            const float k0 = kt[bi0 * 16 + idx16];
            const float k1 = kt[bi1 * 16 + idx16];
            const float g_log    = pgb[(int64_t) tr * rep.sg2];
            const float beta_val = pgb[(int64_t) (rep.n_pend + tr) * rep.sg2];
            const float g_val    = (g_log == 0.0f) ? 1.0f : gdn_fast_expf(g_log);

            if (grp < 2) {
                #pragma unroll
                for (int vi = 0; vi < 4; ++vi) {
                    float kv_p = s0[vi] * k0 + s1[vi] * k1;
                    kv_p += __shfl_xor_sync(0xffffffffffffffffULL, kv_p, 8);
                    kv_p += __shfl_xor_sync(0xffffffffffffffffULL, kv_p, 4);
                    kv_p += __shfl_xor_sync(0xffffffffffffffffULL, kv_p, 2);
                    kv_p += __shfl_xor_sync(0xffffffffffffffffULL, kv_p, 1);
                    if (idx16 == 0) sm_kv[db][wave][grp * 4 + vi] = kv_p;
                }
            }
            __syncthreads();

            if (grp < 2) {
                #pragma unroll
                for (int vi = 0; vi < 4; ++vi) {
                    const int r = grp * 4 + vi;
                    const float kv = sm_kv[db][0][r] + sm_kv[db][1][r] + sm_kv[db][2][r] + sm_kv[db][3][r];
                    const float v_col = pv[(int64_t) tr * rep.sv2 + col_base + r];
                    const float delta = (v_col - g_val * kv) * beta_val;
                    s0[vi] = fmaf(g_val, s0[vi], k0 * delta);
                    s1[vi] = fmaf(g_val, s1[vi], k1 * delta);
                }
            }
        }
    }
    __syncthreads();

    const XcoreGdnWyChunkBuf * seq_head_bufs = ws_bufs + ((size_t) sequence * H + h_idx) * num_chunks;
    float * dst_seq_head = dst + ((int64_t) sequence * n_tokens * H + h_idx) * 128;

    for (int cidx = 0; cidx < num_chunks; ++cidx) {
        const XcoreGdnWyChunkBuf * buf = seq_head_bufs + cidx;

        const uint2 w0_0 = buf->W_frags[0][bi0][lane];
        const uint2 w1_0 = buf->W_frags[1][bi0][lane];
        const uint2 w2_0 = buf->W_frags[2][bi0][lane];
        const uint2 q0_0 = buf->Q_frags[0][bi0][lane];
        const uint2 q1_0 = buf->Q_frags[1][bi0][lane];
        const uint2 q2_0 = buf->Q_frags[2][bi0][lane];

        if (grp < 2) {
            #pragma unroll
            for (int vi = 0; vi < 4; ++vi) {
                const int r = grp * 4 + vi;
                sm_S[r][bi0 * 16 + idx16] = __float2half(s0[vi]);
                sm_S[r][bi1 * 16 + idx16] = __float2half(s1[vi]);
            }
        }
        __threadfence_block();

        v4f ws0 = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f ws1 = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f ws2 = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f qs0 = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f qs1 = {0.0f, 0.0f, 0.0f, 0.0f};
        v4f qs2 = {0.0f, 0.0f, 0.0f, 0.0f};

        {
            v2u b_s0 = xcore_gdn_pack_h4_aligned(&sm_S[idx16][bi0 * 16 + grp * 4]);
            ws0 = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(w0_0), b_s0, ws0);
            ws1 = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(w1_0), b_s0, ws1);
            ws2 = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(w2_0), b_s0, ws2);
            const uint2 w0_1 = buf->W_frags[0][bi1][lane];
            const uint2 w1_1 = buf->W_frags[1][bi1][lane];
            const uint2 w2_1 = buf->W_frags[2][bi1][lane];
            qs0 = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(q0_0), b_s0, qs0);
            qs1 = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(q1_0), b_s0, qs1);
            qs2 = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(q2_0), b_s0, qs2);
            const uint2 q0_1 = buf->Q_frags[0][bi1][lane];
            const uint2 q1_1 = buf->Q_frags[1][bi1][lane];
            const uint2 q2_1 = buf->Q_frags[2][bi1][lane];
            v2u b_s1 = xcore_gdn_pack_h4_aligned(&sm_S[idx16][bi1 * 16 + grp * 4]);
            ws0 = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(w0_1), b_s1, ws0);
            ws1 = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(w1_1), b_s1, ws1);
            ws2 = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(w2_1), b_s1, ws2);
            qs0 = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(q0_1), b_s1, qs0);
            qs1 = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(q1_1), b_s1, qs1);
            qs2 = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(q2_1), b_s1, qs2);
        }

        if (idx16 < 8) {
            const int ridx = grp * 8 + idx16;
            sm_red[wave][0][ridx] = make_float4(ws0[0], ws0[1], ws0[2], ws0[3]);
            sm_red[wave][1][ridx] = make_float4(ws1[0], ws1[1], ws1[2], ws1[3]);
            sm_red[wave][2][ridx] = make_float4(ws2[0], ws2[1], ws2[2], ws2[3]);
            sm_red[wave][3][ridx] = make_float4(qs0[0], qs0[1], qs0[2], qs0[3]);
            sm_red[wave][4][ridx] = make_float4(qs1[0], qs1[1], qs1[2], qs1[3]);
            sm_red[wave][5][ridx] = make_float4(qs2[0], qs2[1], qs2[2], qs2[3]);
        }
        __syncthreads();

        const float g_end = buf->exp_G_end;
        const uint2 k0_0  = buf->K_frags[0][bi0][lane];
        const uint2 k0_1  = buf->K_frags[0][bi1][lane];

        v4f out_w = {0.0f, 0.0f, 0.0f, 0.0f};
        if (wave < 3 && idx16 < 8) {
            const int bm   = wave;
            const int ridx = grp * 8 + idx16;
            const float4 w0 = sm_red[0][bm][ridx];
            const float4 w1 = sm_red[1][bm][ridx];
            const float4 w2 = sm_red[2][bm][ridx];
            const float4 w3 = sm_red[3][bm][ridx];
            const float4 q0 = sm_red[0][3 + bm][ridx];
            const float4 q1 = sm_red[1][3 + bm][ridx];
            const float4 q2 = sm_red[2][3 + bm][ridx];
            const float4 q3 = sm_red[3][3 + bm][ridx];

            const uint2 u_p = buf->U_0_tiles[u_bc][bm][lane + (u_half << 3)];
            const float2 u_lo = __half22float2(*reinterpret_cast<const __half2 *>(&u_p.x));
            const float2 u_hi = __half22float2(*reinterpret_cast<const __half2 *>(&u_p.y));
            const float u_arr[4]  = {u_lo.x, u_lo.y, u_hi.x, u_hi.y};
            const float ws_arr[4] = {w0.x+w1.x+w2.x+w3.x, w0.y+w1.y+w2.y+w3.y, w0.z+w1.z+w2.z+w3.z, w0.w+w1.w+w2.w+w3.w};
            const float qs_arr[4] = {q0.x+q1.x+q2.x+q3.x, q0.y+q1.y+q2.y+q3.y, q0.z+q1.z+q2.z+q3.z, q0.w+q1.w+q2.w+q3.w};

            #pragma unroll
            for (int vi = 0; vi < 4; ++vi) {
                const int r = grp * 4 + vi;
                sm_U_T[idx16][bm * 16 + r] = __float2half(u_arr[vi] - ws_arr[vi]);
                out_w[vi] = qs_arr[vi] * buf->exp_G_step[bm * 16 + r];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int vi = 0; vi < 4; ++vi) {
            s0[vi] *= g_end;
            s1[vi] *= g_end;
        }

        {
            const uint2 k1_0 = buf->K_frags[1][bi0][lane];
            const uint2 k1_1 = buf->K_frags[1][bi1][lane];
            v2u a_u0 = xcore_gdn_pack_h4_aligned(&sm_U_T[idx16][0 * 16 + grp * 4]);
            s0 = __builtin_mxc_mma_16x16x16f16(a_u0, xcore_gdn_u2_to_v2u(k0_0), s0);
            s1 = __builtin_mxc_mma_16x16x16f16(a_u0, xcore_gdn_u2_to_v2u(k0_1), s1);
            if (wave < 3) {
                const int aqk_idx = (wave * (wave + 1)) / 2 + 0;
                out_w = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(buf->A_qk_frags[aqk_idx][lane]), a_u0, out_w);
            }
            const uint2 k2_0 = buf->K_frags[2][bi0][lane];
            const uint2 k2_1 = buf->K_frags[2][bi1][lane];
            v2u a_u1 = xcore_gdn_pack_h4_aligned(&sm_U_T[idx16][1 * 16 + grp * 4]);
            s0 = __builtin_mxc_mma_16x16x16f16(a_u1, xcore_gdn_u2_to_v2u(k1_0), s0);
            s1 = __builtin_mxc_mma_16x16x16f16(a_u1, xcore_gdn_u2_to_v2u(k1_1), s1);
            if (wave >= 1 && wave < 3) {
                const int aqk_idx = (wave * (wave + 1)) / 2 + 1;
                out_w = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(buf->A_qk_frags[aqk_idx][lane]), a_u1, out_w);
            }
            v2u a_u2 = xcore_gdn_pack_h4_aligned(&sm_U_T[idx16][2 * 16 + grp * 4]);
            s0 = __builtin_mxc_mma_16x16x16f16(a_u2, xcore_gdn_u2_to_v2u(k2_0), s0);
            s1 = __builtin_mxc_mma_16x16x16f16(a_u2, xcore_gdn_u2_to_v2u(k2_1), s1);
            if (wave == 2) {
                const int aqk_idx = (wave * (wave + 1)) / 2 + 2;
                out_w = __builtin_mxc_mma_16x16x16f16(xcore_gdn_u2_to_v2u(buf->A_qk_frags[aqk_idx][lane]), a_u2, out_w);
            }
        }

        if (wave < 3 && idx16 < 8) {
            const int64_t m_base = (int64_t) cidx * 48 + wave * 16;
            const int     col_o  = col_base + idx16;
            #pragma unroll
            for (int vi = 0; vi < 4; ++vi) {
                const int r = grp * 4 + vi;
                if (m_base + r < n_tokens) {
                    float * op = dst_seq_head + (m_base + r) * (128 * H);
                    op[col_o]      = out_w[vi] * scale;
                    op[col_o + 64] = 0.0f;
                }
            }
        }
    }

    if (grp < 2) {
        #pragma unroll
        for (int vi = 0; vi < 4; ++vi) {
            const int64_t row_off = head_st_off + (int64_t) (col_base + grp * 4 + vi) * 128;
            state_out[row_off + bi0 * 16 + idx16] = s0[vi];
            state_out[row_off + bi1 * 16 + idx16] = s1[vi];
        }

        if (state_out != curr_state) {
            #pragma unroll
            for (int vi = 0; vi < 4; ++vi) {
                const int64_t row_off = head_st_off + (int64_t) (64 + col_base + grp * 4 + vi) * 128;
                state_out[row_off + bi0 * 16 + idx16] = 0.0f;
                state_out[row_off + bi1 * 16 + idx16] = 0.0f;
            }
        }
    }
}

void launch_gdn_wy_replay_xcore(
    const float* q, const float* k, const float* v, const float* g, const float* beta,
    const float* state_in, float* dst, float* state_out,
    const float* pend_k, const float* pend_v, const float* pend_gb, const int32_t* n_rep,
    float* st_out0, float* st_out1, float* st_out2, float* st_out3,
    void* workspace, size_t workspace_bytes,
    int T_raw, int S, int use_replay, int n_pend, int keep_flag, int write_st,
    float scale, cudaStream_t stream
) {
    constexpr int64_t H = 24;
    const int64_t n_tokens = (int64_t)T_raw * 3;
    const int64_t sq1 = 128, sq2 = 128 * H, sq3 = n_tokens * sq2;
    const int64_t sv1 = 128, sv2 = 128 * H, sv3 = n_tokens * sv2;
    const int64_t sb1 = 1,   sb2 = H,       sb3 = n_tokens * H;
    const uint3 neqk1_magic = make_uint3(0, 0, (uint32_t)H);
    const uint3 rq3_magic   = make_uint3(0, 0, 1u);

    gdn_replay_args rep{};
    rep.pk = pend_k; rep.pv = pend_v; rep.pgb = pend_gb; rep.n_rep = n_rep;
    rep.sk1 = 128; rep.sk2 = 128 * H; rep.sk3 = (int64_t)n_pend * 128 * H;
    rep.sv1 = 128; rep.sv2 = 128 * H; rep.sv3 = (int64_t)n_pend * 128 * H;
    rep.sg1 = 1;   rep.sg2 = H;       rep.sg3 = (int64_t)(2 * n_pend) * H;
    rep.n_pend = n_pend;
    rep.keep = (keep_flag != 0);
    if (write_st && st_out0) {
        rep.st[0] = st_out0; rep.st2[0] = 128 * H; rep.st3[0] = (int64_t)n_pend * 128 * H;
        rep.st[1] = st_out1; rep.st2[1] = 128 * H; rep.st3[1] = (int64_t)n_pend * 128 * H;
        rep.st[2] = st_out2; rep.st2[2] = H;       rep.st3[2] = (int64_t)n_pend * H;
        rep.st[3] = st_out3; rep.st2[3] = H;       rep.st3[3] = (int64_t)n_pend * H;
    }

    const int num_chunks = (int)((n_tokens + 47) / 48);
    const size_t need_ws = (size_t)S * H * num_chunks * sizeof(XcoreGdnWyChunkBuf);
    if (n_tokens >= 48 && !rep.keep && need_ws <= workspace_bytes) {
        XcoreGdnWyChunkBuf* ws_bufs = reinterpret_cast<XcoreGdnWyChunkBuf*>(workspace);
        dim3 g1((uint32_t)H, (uint32_t)S, (uint32_t)num_chunks);
        dim3 g2((uint32_t)H, (uint32_t)S, 8u);
        if (write_st && st_out0 && n_pend > 0) {
            xcore_gdn_wy_stage1_prep_kernel<true><<<g1, 256, 0, stream>>>(
                q, k, v, g, beta, ws_bufs, H, n_tokens, num_chunks,
                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, rep);
        } else {
            xcore_gdn_wy_stage1_prep_kernel<false><<<g1, 256, 0, stream>>>(
                q, k, v, g, beta, ws_bufs, H, n_tokens, num_chunks,
                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, rep);
        }
        if (use_replay && n_pend > 0) {
            xcore_gdn_wy_stage2_4wave_ksplit_kernel<true><<<g2, 256, 0, stream>>>(
                ws_bufs, state_in, dst, state_out, H, n_tokens, num_chunks, neqk1_magic, scale, rep);
        } else {
            xcore_gdn_wy_stage2_4wave_ksplit_kernel<false><<<g2, 256, 0, stream>>>(
                ws_bufs, state_in, dst, state_out, H, n_tokens, num_chunks, neqk1_magic, scale, rep);
        }
        return;
    }

    const bool do_replay = (use_replay != 0) && (n_pend > 0 || rep.keep);
    if (S == 1 && n_tokens <= 24) {
        dim3 gx16((uint32_t)H, (uint32_t)S, 16u);
        if (do_replay) {
            xcore_gdn_128_wave64_16lane_kernel<true><<<gx16, 64, 0, stream>>>(
                q, k, v, g, beta, state_in, dst, state_out, H, n_tokens,
                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, true, rep);
        } else {
            xcore_gdn_128_wave64_16lane_kernel<false><<<gx16, 64, 0, stream>>>(
                q, k, v, g, beta, state_in, dst, state_out, H, n_tokens,
                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, true, rep);
        }
        return;
    }

    dim3 gx8((uint32_t)H, (uint32_t)S, 8u);
    if (do_replay) {
        xcore_gdn_128_wave64_8lane_kernel<true><<<gx8, 64, 0, stream>>>(
            q, k, v, g, beta, state_in, dst, state_out, H, n_tokens,
            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, true, rep);
    } else {
        xcore_gdn_128_wave64_8lane_kernel<false><<<gx8, 64, 0, stream>>>(
            q, k, v, g, beta, state_in, dst, state_out, H, n_tokens,
            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, true, rep);
    }
}
