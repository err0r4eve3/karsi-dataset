import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _dsa_attn_fwd(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, idx_ptr,
    out_ptr, lse_ptr,
    sm_scale,
    stride_qn_t, stride_qn_h, stride_qn_d,
    stride_qp_t, stride_qp_h, stride_qp_d,
    stride_kc_p, stride_kc_s, stride_kc_d,
    stride_kp_p, stride_kp_s, stride_kp_d,
    stride_idx_t, stride_idx_k,
    stride_out_t, stride_out_h, stride_out_d,
    stride_lse_t, stride_lse_h,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    token = tl.program_id(0)
    heads = tl.arange(0, 16)
    d0 = tl.arange(0, 256)
    d1 = 256 + d0
    dpe = tl.arange(0, 64)

    q_base = q_nope_ptr + token * stride_qn_t + heads[:, None] * stride_qn_h
    qn0 = tl.load(q_base + d0[None, :] * stride_qn_d)
    qn1 = tl.load(q_base + d1[None, :] * stride_qn_d)
    qp_base = q_pe_ptr + token * stride_qp_t + heads[:, None] * stride_qp_h
    qp = tl.load(qp_base + dpe[None, :] * stride_qp_d)

    m_i = tl.full([16], float("-inf"), tl.float32)
    l_i = tl.zeros([16], tl.float32)
    acc0 = tl.zeros([16, 256], tl.float32)
    acc1 = tl.zeros([16, 256], tl.float32)

    scale2 = sm_scale * LOG2E

    for start in range(0, TOPK, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        idx = tl.load(idx_ptr + token * stride_idx_t + offs * stride_idx_k)
        if tl.max(idx, 0) >= 0:
            valid = idx >= 0
            safe = tl.where(valid, idx, 0)
            pg = safe // PAGE_SIZE
            slot = safe % PAGE_SIZE
            kc_base = ckv_ptr + pg.to(tl.int64) * stride_kc_p + slot.to(tl.int64) * stride_kc_s
            kp_base = kpe_ptr + pg.to(tl.int64) * stride_kp_p + slot.to(tl.int64) * stride_kp_s
            kp = tl.load(kp_base[:, None] + dpe[None, :] * stride_kp_d, mask=valid[:, None], other=0.0)
            logits = tl.dot(qn0, tl.trans(tl.load(kc_base[:, None] + d0[None, :] * stride_kc_d, mask=valid[:, None], other=0.0)))
            logits += tl.dot(qn1, tl.trans(tl.load(kc_base[:, None] + d1[None, :] * stride_kc_d, mask=valid[:, None], other=0.0)))
            logits += tl.dot(qp, tl.trans(kp))
            logits = logits * scale2
            logits = tl.where(valid[None, :], logits, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(logits, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            p = tl.exp2(logits - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            p_bf = p.to(tl.bfloat16)
            acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, tl.load(kc_base[:, None] + d0[None, :] * stride_kc_d, mask=valid[:, None], other=0.0))
            acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, tl.load(kc_base[:, None] + d1[None, :] * stride_kc_d, mask=valid[:, None], other=0.0))
            m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    out0 = acc0 / l_safe[:, None]
    out1 = acc1 / l_safe[:, None]
    lse = m_i + tl.log2(l_i)

    out_base = out_ptr + token * stride_out_t + heads[:, None] * stride_out_h
    tl.store(out_base + d0[None, :] * stride_out_d, out0.to(tl.bfloat16))
    tl.store(out_base + d1[None, :] * stride_out_d, out1.to(tl.bfloat16))
    tl.store(lse_ptr + token * stride_lse_t + heads * stride_lse_h, lse)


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
    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), device=device, dtype=torch.bfloat16)
    lse = torch.empty((num_tokens, num_qo_heads), device=device, dtype=torch.float32)
    if num_tokens == 0:
        return out, lse

    grid = (num_tokens,)
    _dsa_attn_fwd[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices,
        out, lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        TOPK=2048,
        PAGE_SIZE=64,
        BLOCK_N=16,
        num_warps=8,
        num_stages=1,
    )
    return out, lse
