import torch
import triton
import triton.language as tl


@triton.jit
def _mla_paged_decode(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, idx_ptr,
    out_ptr, lse_ptr,
    qk_scale,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_o_b, stride_o_h, stride_o_d,
    stride_lse_b, stride_lse_h,
    HEADS: tl.constexpr, D_NOPE: tl.constexpr, D_PE: tl.constexpr,
    BLOCK_N: tl.constexpr, SPLIT: tl.constexpr,
):
    b = tl.program_id(0)
    sp = tl.program_id(1)

    beg = tl.load(indptr_ptr + b)
    end = tl.load(indptr_ptr + b + 1)
    L = tl.maximum(end - beg, 0)

    h = tl.arange(0, HEADS)
    dn = tl.arange(0, D_NOPE)
    dpe = tl.arange(0, D_PE)

    qn = tl.load(
        q_nope_ptr + b * stride_qn_b + h[:, None] * stride_qn_h + dn[None, :] * stride_qn_d
    )
    qp = tl.load(
        q_pe_ptr + b * stride_qp_b + h[:, None] * stride_qp_h + dpe[None, :] * stride_qp_d
    )

    m_i = tl.full([HEADS], float("-inf"), tl.float32)
    l_i = tl.zeros([HEADS], tl.float32)
    acc = tl.zeros([HEADS, D_NOPE], tl.float32)

    nblocks = tl.cdiv(L, BLOCK_N)
    nmy = tl.maximum(tl.cdiv(nblocks - sp, SPLIT), 0)

    for i in range(nmy):
        nb = sp + i * SPLIT
        offs = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < L
        tok = tl.load(idx_ptr + beg + offs, mask=mask, other=0)
        kc = tl.load(
            ckv_ptr + tok[:, None] * stride_ckv_p + dn[None, :] * stride_ckv_d,
            mask=mask[:, None], other=0.0,
        )
        kp = tl.load(
            kpe_ptr + tok[:, None] * stride_kpe_p + dpe[None, :] * stride_kpe_d,
            mask=mask[:, None], other=0.0,
        )
        sc = tl.dot(qn, tl.trans(kc)) + tl.dot(qp, tl.trans(kp))
        sc = sc * qk_scale
        sc = tl.where(mask[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        p_hi = p.to(tl.bfloat16)
        p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_hi, kc) + tl.dot(p_lo, kc)
        m_i = m_new

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / safe_l[:, None]
    lse_v = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
    tl.store(
        out_ptr + b * stride_o_b + h[:, None] * stride_o_h + dn[None, :] * stride_o_d,
        out.to(tl.bfloat16),
    )
    tl.store(lse_ptr + b * stride_lse_b + h * stride_lse_h, lse_v)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]
    num_kv_indices = kv_indices.shape[0]

    # Check constants
    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1

    # Check constraints
    assert len_indptr == batch_size + 1
    assert num_kv_indices == kv_indptr[-1].item()

    device = q_nope.device

    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    # Fold log2(e) into the qk scale so online softmax runs in exp2 domain;
    # lse (log2-based) is then m + log2(l).
    qk_scale = sm_scale * 1.4426950408889634

    grid = (batch_size, 1)
    _mla_paged_decode[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse,
        qk_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        HEADS=16, D_NOPE=512, D_PE=64,
        BLOCK_N=32, SPLIT=1,
        num_warps=8, num_stages=1,
    )
    return output, lse
