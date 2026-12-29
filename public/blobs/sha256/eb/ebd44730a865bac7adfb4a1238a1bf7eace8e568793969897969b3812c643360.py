import math
import torch
import triton
import triton.language as tl

HEADS_PER_CTA = 8
TOPK_BLOCK = 128


@triton.jit
def _dsa_fwd(
    Q_NOPE, Q_PE, CKV, KPE, IDX,
    OUT, LSE,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_t, stride_ckv_d,
    stride_kpe_p, stride_kpe_t, stride_kpe_d,
    stride_idx_b,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    sm_scale,
    num_heads: tl.constexpr,
    head_dim_ckv: tl.constexpr,
    head_dim_kpe: tl.constexpr,
    page_size: tl.constexpr,
    topk: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_h = pid_h * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
    offs_k = tl.arange(0, TOPK_BLOCK)

    d_qn = tl.arange(0, head_dim_ckv)
    qn = tl.load(
        Q_NOPE + pid_b.to(tl.int64) * stride_qn_b + offs_h[:, None] * stride_qn_h + d_qn[None, :] * stride_qn_d,
        mask=offs_h[:, None] < num_heads, other=0.0,
    ).to(tl.float32)
    d_qp = tl.arange(0, head_dim_kpe)
    qp = tl.load(
        Q_PE + pid_b.to(tl.int64) * stride_qp_b + offs_h[:, None] * stride_qp_h + d_qp[None, :] * stride_qp_d,
        mask=offs_h[:, None] < num_heads, other=0.0,
    ).to(tl.float32)

    m_i = tl.full([HEADS_PER_CTA], -float("inf"), tl.float32)
    l_i = tl.zeros([HEADS_PER_CTA], tl.float32)
    acc = tl.zeros([HEADS_PER_CTA, head_dim_ckv], tl.float32)

    for k0 in tl.range(0, topk, TOPK_BLOCK):
        idx = tl.load(
            IDX + pid_b.to(tl.int64) * stride_idx_b + k0 + offs_k,
            mask=k0 + offs_k < topk, other=-1,
        )
        valid = idx >= 0
        safe = tl.where(valid, idx, 0)
        page = safe // page_size
        slot = safe % page_size

        base_c = page.to(tl.int64) * stride_ckv_p + slot * stride_ckv_t
        base_p = page.to(tl.int64) * stride_kpe_p + slot * stride_kpe_t

        kc = tl.load(
            CKV + base_c[None, :, None] + d_qn[None, None, :] * stride_ckv_d,
            mask=valid[None, :, None],
            other=0.0,
        ).to(tl.float32)
        kp = tl.load(
            KPE + base_p[None, :, None] + d_qp[None, None, :] * stride_kpe_d,
            mask=valid[None, :, None],
            other=0.0,
        ).to(tl.float32)

        logit = tl.sum(qn[:, None, :] * kc, axis=2) + tl.sum(qp[:, None, :] * kp, axis=2)
        inrange = (k0 + offs_k) < topk
        logit = tl.where(valid[None, :] & inrange[None, :], logit * sm_scale, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(logit, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp(logit - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * kc, axis=1)
        m_i = m_new

    heads_ok = offs_h < num_heads
    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / l_safe[:, None]

    tl.store(
        OUT + pid_b.to(tl.int64) * stride_out_b + offs_h[:, None] * stride_out_h + d_qn[None, :] * stride_out_d,
        out.to(OUT.dtype.element_ty),
        mask=heads_ok[:, None],
    )
    lse_val = tl.log2(l_safe) + m_i
    tl.store(
        LSE + pid_b.to(tl.int64) * stride_lse_b + offs_h * stride_lse_h,
        lse_val,
        mask=heads_ok,
    )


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

    device = q_nope.device

    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=device)

    grid = (num_tokens, num_qo_heads // HEADS_PER_CTA)
    _dsa_fwd[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices,
        out, lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        sm_scale,
        num_heads=num_qo_heads,
        head_dim_ckv=head_dim_ckv,
        head_dim_kpe=head_dim_kpe,
        page_size=page_size,
        topk=topk,
        TOPK_BLOCK=TOPK_BLOCK,
        HEADS_PER_CTA=HEADS_PER_CTA,
        num_warps=4,
    )

    return out, lse
