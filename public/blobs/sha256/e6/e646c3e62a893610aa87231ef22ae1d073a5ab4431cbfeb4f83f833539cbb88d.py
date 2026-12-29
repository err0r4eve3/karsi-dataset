import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    Qn_ptr, Qp_ptr, CKV_ptr, KPE_ptr, Indptr_ptr, Indices_ptr,
    Out_ptr, Lse_ptr,
    stride_qn_b, stride_qn_h,
    stride_qp_b, stride_qp_h,
    stride_ckv, stride_kpe,
    sm_scale,
    d_nope_rt,
    num_heads: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_PE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BK: tl.constexpr,
):
    b = tl.program_id(0)
    start = tl.load(Indptr_ptr + b)
    end = tl.load(Indptr_ptr + b + 1)
    L = end - start

    h = tl.arange(0, num_heads)
    d = tl.arange(0, D_NOPE)
    dp = tl.arange(0, D_PE)

    qp = tl.load(Qp_ptr + b * stride_qp_b + h[:, None] * stride_qp_h + dp[None, :])

    acc = tl.zeros([num_heads, D_NOPE], dtype=tl.float32)
    m_i = tl.full([num_heads], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([num_heads], dtype=tl.float32)

    scale2 = sm_scale * 1.4426950408889634
    n_iter = tl.cdiv(L, BLOCK_N)

    for it in range(0, n_iter):
        offs = start + it * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < end
        idx = tl.load(Indices_ptr + offs, mask=mask, other=0).to(tl.int64)
        kbase = idx[:, None] * stride_ckv
        qk = tl.zeros([num_heads, BLOCK_N], dtype=tl.float32)
        for k0 in range(0, d_nope_rt, BK):
            dk = k0 + tl.arange(0, BK)
            qchunk = tl.load(
                Qn_ptr + b * stride_qn_b + h[:, None] * stride_qn_h + dk[None, :]
            )
            kchunk = tl.load(
                CKV_ptr + kbase + dk[None, :], mask=mask[:, None], other=0.0
            )
            qk += tl.dot(qchunk, tl.trans(kchunk))
        k_pe = tl.load(
            KPE_ptr + idx[:, None] * stride_kpe + dp[None, :],
            mask=mask[:, None],
            other=0.0,
        )
        qk += tl.dot(qp, tl.trans(k_pe))
        qk = qk * scale2
        qk = tl.where(mask[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        k_nope = tl.load(
            CKV_ptr + kbase + d[None, :], mask=mask[:, None], other=0.0
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k_nope)
        m_i = m_new

    has_tok = l_i > 0.0
    inv_l = tl.where(has_tok, 1.0 / l_i, 0.0)
    out = acc * inv_l[:, None]
    lse = tl.where(has_tok, m_i + tl.log2(l_i), -float("inf"))

    tl.store(
        Out_ptr + b * num_heads * D_NOPE + h[:, None] * D_NOPE + d[None, :],
        out.to(tl.bfloat16),
    )
    tl.store(Lse_ptr + b * num_heads + h, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1
    assert len_indptr == batch_size + 1

    device = q_nope.device
    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    BLOCK_N = 32
    _mla_decode_kernel[(batch_size,)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse,
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv_cache.stride(0), kpe_cache.stride(0),
        sm_scale,
        head_dim_ckv,
        num_heads=num_qo_heads,
        D_NOPE=head_dim_ckv,
        D_PE=head_dim_kpe,
        BLOCK_N=BLOCK_N,
        BK=64,
        num_warps=4,
        num_stages=1,
    )
    return output, lse
