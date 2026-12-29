import math
import torch
import triton
import triton.language as tl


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
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_h = pid_h * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
    offs_k = tl.arange(0, TOPK_BLOCK)

    # ---- load queries (fp32) ----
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
            mask=valid[None, :, None] & (d_qn[None, None, :] < head_dim_ckv),
            other=0.0,
        ).to(tl.float32)
        kp = tl.load(
            KPE + base_p[None, :, None] + d_qp[None, None, :] * stride_kpe_d,
            mask=valid[None, :, None] & (d_qp[None, None, :] < head_dim_kpe),
            other=0.0,
        ).to(tl.float32)

        logit = tl.sum(qn[:, None, :] * kc, axis=2) + tl.sum(qp[:, None, :] * kp, axis=2)
        logit = tl.where(valid[None, :] & (k0 + offs_k < topk)[None, :], logit * sm_scale, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(logit, axis=1))
        p = tl.exp(logit - m_new[:, None])
        alpha = tl.exp(m_i - m_new)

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
    assert sparse_indices.shape[-1] == topk
    assert ckv_cache.shape[1] == page_size

    device = q_nope.device

    Kc_all = ckv_cache.reshape(-1, head_dim_ckv).to(torch.float32)
    Kp_all = kpe_cache.reshape(-1, head_dim_kpe).to(torch.float32)

    invalid_mask = sparse_indices == -1
    safe_indices = sparse_indices.clone()
    safe_indices[invalid_mask] = 0

    Kc = Kc_all[safe_indices.long()]  # [num_tokens, topk, head_dim_ckv]
    Kp = Kp_all[safe_indices.long()]  # [num_tokens, topk, head_dim_kpe]

    qn = q_nope.to(torch.float32)
    qp = q_pe.to(torch.float32)

    logits = qn @ Kc.transpose(-1, -2) + qp @ Kp.transpose(-1, -2)
    logits_scaled = logits * sm_scale
    logits_scaled.masked_fill_(invalid_mask.unsqueeze(1), float("-inf"))

    lse = torch.logsumexp(logits_scaled, dim=-1) / math.log(2.0)

    attn = torch.softmax(logits_scaled, dim=-1)
    output = (attn @ Kc).to(torch.bfloat16)


