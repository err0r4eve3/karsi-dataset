import torch
import triton
import triton.language as tl

HEADS = tl.constexpr(16)
DC = tl.constexpr(512)
DP = tl.constexpr(64)
TOPK = tl.constexpr(2048)
BLOCK_N = tl.constexpr(32)
LOG2E = tl.constexpr(1.4426950408889634)
NEG = tl.constexpr(-1e30)


@triton.jit
def _dsa_attn(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, idx_ptr, out_ptr, lse_ptr,
    sm_scale,
    stride_qt, stride_qh, stride_qd,
    stride_qpt, stride_qph, stride_qpd,
    stride_cp, stride_cs, stride_cd,
    stride_kp, stride_ks, stride_kd,
    stride_it, stride_in,
    stride_ot, stride_oh, stride_od,
    stride_lt, stride_lh,
):
    t = tl.program_id(0)
    offs_h = tl.arange(0, HEADS)
    offs_d = tl.arange(0, DC)
    offs_p = tl.arange(0, DP)

    qn = tl.load(
        q_nope_ptr
        + t * stride_qt
        + offs_h[:, None] * stride_qh
        + offs_d[None, :] * stride_qd
    )
    qp = tl.load(
        q_pe_ptr
        + t * stride_qpt
        + offs_h[:, None] * stride_qph
        + offs_p[None, :] * stride_qpd
    )

    m_i = tl.full([HEADS], NEG, tl.float32)
    l_i = tl.zeros([HEADS], tl.float32)
    acc = tl.zeros([HEADS, DC], tl.float32)

    for start in range(0, TOPK, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        idx = tl.load(idx_ptr + t * stride_it + offs_n * stride_in)
        if tl.max(idx, axis=0) >= 0:
            valid = idx >= 0
            safe = tl.where(valid, idx, 0)
            page = safe >> 6
            slot = safe & 63

            kc = tl.load(
                ckv_ptr
                + page[:, None] * stride_cp
                + slot[:, None] * stride_cs
                + offs_d[None, :] * stride_cd,
                mask=valid[:, None],
                other=0.0,
            )
            kp = tl.load(
                kpe_ptr
                + page[:, None] * stride_kp
                + slot[:, None] * stride_ks
                + offs_p[None, :] * stride_kd,
                mask=valid[:, None],
                other=0.0,
            )

            logits = tl.dot(qn, tl.trans(kc)) + tl.dot(qp, tl.trans(kp))
            logits = logits * sm_scale
            logits = tl.where(valid[None, :], logits, NEG)

            blk_max = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, blk_max)
            alpha = tl.exp2((m_i - m_new) * LOG2E)
            p = tl.exp2((logits - m_new[:, None]) * LOG2E)
            p = tl.where(valid[None, :], p, 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kc)

            m_i = m_new
            l_i = l_new

    out = acc / l_i[:, None]
    lse = m_i * LOG2E + tl.log2(l_i)

    tl.store(
        out_ptr
        + t * stride_ot
        + offs_h[:, None] * stride_oh
        + offs_d[None, :] * stride_od,
        out.to(out_ptr.dtype.element_ty),
    )
    tl.store(
        lse_ptr + t * stride_lt + offs_h * stride_lh,
        lse,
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
    assert sparse_indices.shape[0] == num_tokens
    assert sparse_indices.shape[-1] == topk
    assert ckv_cache.shape[1] == page_size

    device = q_nope.device

    out = torch.empty(
        (num_tokens, num_qo_heads, head_dim_ckv),
        device=device,
        dtype=torch.bfloat16,
    )
    lse = torch.empty(
        (num_tokens, num_qo_heads),
        device=device,
        dtype=torch.float32,
    )

    grid = (num_tokens,)
    _dsa_attn[grid](
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        sparse_indices,
        out,
        lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        num_warps=8,
        num_stages=1,
    )

    return out, lse
