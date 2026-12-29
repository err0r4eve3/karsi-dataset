import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, indices_ptr,
    out_ptr, lse_ptr,
    sm_scale,
    stride_qn_b, stride_qn_h,
    stride_qp_b, stride_qp_h,
    stride_ckv_p,
    stride_kpe_p,
    stride_o_b, stride_o_h,
    stride_l_b,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    H: tl.constexpr = 16
    D: tl.constexpr = 512
    DP: tl.constexpr = 64
    BLOCK_D: tl.constexpr = 64

    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    offs_dp = tl.arange(0, DP)
    offs_n = tl.arange(0, BLOCK_N)

    page_beg = tl.load(indptr_ptr + b)
    page_end = tl.load(indptr_ptr + b + 1)
    L = page_end - page_beg

    if L <= 0:
        z = tl.zeros([H, D], dtype=tl.float32).to(tl.bfloat16)
        tl.store(out_ptr + b * stride_o_b + offs_h[:, None] * stride_o_h + offs_d[None, :], z)
        tl.store(lse_ptr + b * stride_l_b + offs_h,
                 tl.full([H], float("-inf"), dtype=tl.float32))
    else:
        qp = tl.load(q_pe_ptr + b * stride_qp_b + offs_h[:, None] * stride_qp_h + offs_dp[None, :])

        acc = tl.zeros([H, D], dtype=tl.float32)
        m_i = tl.full([H], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([H], dtype=tl.float32)

        scale = sm_scale * 1.4426950408889634

        for start_n in range(0, L, BLOCK_N):
            n_offs = start_n + offs_n
            mask_n = n_offs < L
            kv_idx = tl.load(indices_ptr + page_beg + n_offs, mask=mask_n, other=0).to(tl.int64)

            s = tl.zeros([H, BLOCK_N], dtype=tl.float32)
            for d0 in tl.static_range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D)
                q_c = tl.load(q_nope_ptr + b * stride_qn_b + offs_h[:, None] * stride_qn_h + d_offs[None, :])
                k_c = tl.load(ckv_ptr + kv_idx[:, None] * stride_ckv_p + d_offs[None, :],
                              mask=mask_n[:, None], other=0.0)
                s += tl.dot(q_c, tl.trans(k_c))

            kp = tl.load(kpe_ptr + kv_idx[:, None] * stride_kpe_p + offs_dp[None, :],
                         mask=mask_n[:, None], other=0.0)
            s += tl.dot(qp, tl.trans(kp))
            s = s * scale
            s = tl.where(mask_n[None, :], s, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            kc_full = tl.load(ckv_ptr + kv_idx[:, None] * stride_ckv_p + offs_d[None, :],
                              mask=mask_n[:, None], other=0.0)
            acc += tl.dot(p.to(tl.bfloat16), kc_full)
            m_i = m_new

        out = acc / l_i[:, None]
        lse = m_i + tl.log2(l_i)
        tl.store(out_ptr + b * stride_o_b + offs_h[:, None] * stride_o_h + offs_d[None, :],
                 out.to(tl.bfloat16))
        tl.store(lse_ptr + b * stride_l_b + offs_h, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    device = q_nope.device

    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    BLOCK_N = 32
    grid = (batch_size,)
    _mla_decode_kernel[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse,
        float(sm_scale),
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv_cache.stride(0),
        kpe_cache.stride(0),
        output.stride(0), output.stride(1),
        lse.stride(0),
        BLOCK_N=BLOCK_N,
        num_warps=8,
        num_stages=1,
    )
    return output, lse
