import math
import torch
import triton
import triton.language as tl


@triton.jit
def _dsa_logits_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, idx_ptr, logits_ptr,
    sm_scale,
    stride_qt, stride_qh, stride_qpt, stride_qph,
    stride_cp, stride_cr, stride_kp, stride_kr,
    stride_it, stride_lt, stride_lh,
    topk, total_rows,
    H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
    PAGE: tl.constexpr, BLOCK_N: tl.constexpr, BD: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    t = tl.program_id(0)
    nb = tl.program_id(1)
    offs_h = tl.arange(0, H)
    offs_dp = tl.arange(0, DP)
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    in_range = offs_n < topk
    idx = tl.load(idx_ptr + t * stride_it + offs_n, mask=in_range, other=-1)
    valid = (idx >= 0) & (idx < total_rows) & in_range
    s = tl.full([H, BLOCK_N], float("-inf"), tl.float32)
    if tl.sum(valid.to(tl.int32), axis=0) > 0:
        safe = tl.where(valid, idx, 0)
        page = safe // PAGE
        row = safe % PAGE
        base = page * stride_cp + row * stride_cr
        s = tl.zeros([H, BLOCK_N], tl.float32)
        for d0 in range(0, D, BD):
            offs_dc = d0 + tl.arange(0, BD)
            qn_c = tl.load(q_nope_ptr + t * stride_qt + offs_h[:, None] * stride_qh + offs_dc[None, :])
            kc_c = tl.load(
                ckv_ptr + base[:, None] + offs_dc[None, :],
                mask=valid[:, None], other=0.0,
            )
            s = tl.dot(qn_c, tl.trans(kc_c), s)
        qp = tl.load(q_pe_ptr + t * stride_qpt + offs_h[:, None] * stride_qph + offs_dp[None, :])
        kp = tl.load(
            kpe_ptr + page[:, None] * stride_kp + row[:, None] * stride_kr + offs_dp[None, :],
            mask=valid[:, None], other=0.0,
        )
        s = s + tl.dot(qp, tl.trans(kp))
        s = s * (sm_scale * LOG2E)
        s = tl.where(valid[None, :], s, float("-inf"))
    tl.store(logits_ptr + t * stride_lt + offs_h[:, None] * stride_lh + offs_n[None, :],
             s, mask=in_range[None, :])


@triton.jit
def _dsa_pv_kernel(
    ckv_ptr, idx_ptr, logits_ptr, out_ptr, lse_ptr,
    stride_cp, stride_cr, stride_cd,
    stride_it,
    stride_lt, stride_lh,
    stride_ot, stride_oh, stride_od,
    stride_lse_t, stride_lse_h,
    topk, total_rows,
    H: tl.constexpr, D: tl.constexpr,
    PAGE: tl.constexpr, BLOCK_N: tl.constexpr, DSPLIT: tl.constexpr,
):
    t = tl.program_id(0)
    pid_d = tl.program_id(1)
    DC: tl.constexpr = D // DSPLIT
    offs_h = tl.arange(0, H)
    offs_d = pid_d * DC + tl.arange(0, DC)

    m_i = tl.full([H], float("-inf"), tl.float32)
    l_i = tl.zeros([H], tl.float32)
    acc = tl.zeros([H, DC], tl.float32)

    for start in range(0, topk, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        in_range = offs_n < topk
        s = tl.load(logits_ptr + t * stride_lt + offs_h[:, None] * stride_lh + offs_n[None, :],
                    mask=in_range[None, :], other=float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_safe))
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        m_i = m_new

        idx = tl.load(idx_ptr + t * stride_it + offs_n, mask=in_range, other=-1)
        valid = (idx >= 0) & (idx < total_rows) & in_range
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            safe = tl.where(valid, idx, 0)
            base = (safe // PAGE) * stride_cp + (safe % PAGE) * stride_cr
            kc = tl.load(
                ckv_ptr + base[:, None] + offs_d[None, :] * stride_cd,
                mask=valid[:, None], other=0.0,
            )
            acc = tl.dot(p.to(tl.bfloat16), kc, acc)

    l_safe = tl.where(l_i > 0, l_i, 1.0)
    lse = tl.where(l_i > 0, m_i + tl.log2(l_safe), float("-inf"))
    o = acc / l_safe[:, None]
    tl.store(out_ptr + t * stride_ot + offs_h[:, None] * stride_oh + offs_d[None, :] * stride_od,
             o.to(tl.bfloat16))
    if pid_d == 0:
        tl.store(lse_ptr + t * stride_lse_t + offs_h * stride_lse_h, lse)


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

    logits = torch.empty((num_tokens, num_qo_heads, topk), dtype=torch.float32, device=device)

    grid_a = (num_tokens, triton.cdiv(topk, 64))
    _dsa_logits_kernel[grid_a](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, logits, sm_scale,
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv_cache.stride(0), ckv_cache.stride(1),
        kpe_cache.stride(0), kpe_cache.stride(1),
        sparse_indices.stride(0),
        logits.stride(0), logits.stride(1),
        topk, num_pages * page_size,
        H=num_qo_heads, D=head_dim_ckv, DP=head_dim_kpe,
        PAGE=page_size, BLOCK_N=64, BD=128,
        num_warps=4, num_stages=2,
    )

    grid_b = (num_tokens, 4)
    _dsa_pv_kernel[grid_b](
        ckv_cache, sparse_indices, logits, out, lse,
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        sparse_indices.stride(0),
        logits.stride(0), logits.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        topk, num_pages * page_size,
        H=num_qo_heads, D=head_dim_ckv, PAGE=page_size,
        BLOCK_N=128, DSPLIT=4,
        num_warps=4, num_stages=1,
    )
    return out, lse
