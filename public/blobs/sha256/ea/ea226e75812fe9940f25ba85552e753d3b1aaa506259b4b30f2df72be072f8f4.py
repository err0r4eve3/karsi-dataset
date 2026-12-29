import math
import torch
import triton
import triton.language as tl


@triton.jit
def _dsa_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, idx_ptr, out_ptr, lse_ptr,
    sm_scale,
    stride_qt, stride_qh,
    stride_qpt, stride_qph,
    stride_cp, stride_cr,
    stride_kp, stride_kr,
    stride_it,
    stride_ot, stride_oh,
    stride_lt, stride_lh,
    num_tokens, topk, total_rows,
    H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
    PAGE: tl.constexpr, BLOCK_N: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    t = tl.program_id(0)
    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    offs_dp = tl.arange(0, DP)

    qn = tl.load(q_nope_ptr + t * stride_qt + offs_h[:, None] * stride_qh + offs_d[None, :])
    qp = tl.load(q_pe_ptr + t * stride_qpt + offs_h[:, None] * stride_qph + offs_dp[None, :])

    qk_scale = sm_scale * LOG2E
    m_i = tl.full([H], float("-inf"), tl.float32)
    l_i = tl.zeros([H], tl.float32)
    acc = tl.zeros([H, D], tl.float32)

    for start in range(0, topk, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        in_range = offs_n < topk
        idx = tl.load(idx_ptr + t * stride_it + offs_n, mask=in_range, other=-1)
        valid = (idx >= 0) & (idx < total_rows) & in_range
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            safe = tl.where(valid, idx, 0)
            page = safe // PAGE
            row = safe % PAGE
            base = page * stride_cp + row * stride_cr
            kc = tl.load(
                ckv_ptr + base[:, None] + offs_d[None, :],
                mask=valid[:, None], other=0.0,
            )
            kp = tl.load(
                kpe_ptr + page[:, None] * stride_kp + row[:, None] * stride_kr + offs_dp[None, :],
                mask=valid[:, None], other=0.0,
            )

            s = tl.dot(qn, tl.trans(kc)) + tl.dot(qp, tl.trans(kp))
            s = s * qk_scale
            s = tl.where(valid[None, :], s, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            alpha = tl.where(m_i == float("-inf"), 0.0, alpha)
            p = tl.exp2(s - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(tl.bfloat16), kc, acc)
            m_i = m_new

    l_safe = tl.where(l_i > 0, l_i, 1.0)
    lse = tl.where(l_i > 0, m_i + tl.log2(l_safe), float("-inf"))
    o = acc / l_safe[:, None]
    tl.store(out_ptr + t * stride_ot + offs_h[:, None] * stride_oh + offs_d[None, :],
             o.to(tl.bfloat16))
    tl.store(lse_ptr + t * stride_lt + offs_h * stride_lh, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    num_pages, page_size, _ = ckv_cache.shape
    topk = sparse_indices.shape[-1]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 64
    assert topk == 2048
    assert sparse_indices.shape[0] == num_tokens
    assert ckv_cache.shape[1] == page_size

    device = q_nope.device
    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=device)

    grid = (num_tokens,)
    _dsa_kernel[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv_cache.stride(0), ckv_cache.stride(1),
        kpe_cache.stride(0), kpe_cache.stride(1),
        sparse_indices.stride(0),
        out.stride(0), out.stride(1),
        lse.stride(0), lse.stride(1),
        num_tokens, topk, num_pages * page_size,
        H=num_qo_heads, D=head_dim_ckv, DP=head_dim_kpe,
        PAGE=page_size, BLOCK_N=32,
        num_warps=8, num_stages=1,
    )
    return out, lse
