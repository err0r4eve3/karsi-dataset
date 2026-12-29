import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_ptr,
    kpe_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    out_ptr,
    lse_ptr,
    sm_scale,
    stride_qn_b,
    stride_qn_h,
    stride_qn_d,
    stride_qp_b,
    stride_qp_h,
    stride_qp_d,
    stride_ckv_p,
    stride_ckv_d,
    stride_kpe_p,
    stride_kpe_d,
    stride_out_b,
    stride_out_h,
    stride_out_d,
    stride_lse_b,
    stride_lse_h,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
):
    b = tl.program_id(0)
    kv_beg = tl.load(kv_indptr_ptr + b)
    kv_end = tl.load(kv_indptr_ptr + b + 1)
    kv_len = kv_end - kv_beg

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_dp = tl.arange(0, BLOCK_DPE)

    qn = tl.load(
        q_nope_ptr
        + b * stride_qn_b
        + offs_h[:, None] * stride_qn_h
        + offs_d[None, :] * stride_qn_d
    )
    qp = tl.load(
        q_pe_ptr
        + b * stride_qp_b
        + offs_h[:, None] * stride_qp_h
        + offs_dp[None, :] * stride_qp_d
    )

    scale2 = sm_scale * 1.4426950408889634

    m_i = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

    for start_n in range(0, kv_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < kv_len
        page_idx = tl.load(kv_indices_ptr + kv_beg + offs_n, mask=mask_n, other=0)
        page_idx = page_idx.to(tl.int64)
        kc = tl.load(
            ckv_ptr
            + page_idx[:, None] * stride_ckv_p
            + offs_d[None, :] * stride_ckv_d,
            mask=mask_n[:, None],
            other=0.0,
        )
        kp = tl.load(
            kpe_ptr
            + page_idx[:, None] * stride_kpe_p
            + offs_dp[None, :] * stride_kpe_d,
            mask=mask_n[:, None],
            other=0.0,
        )

        logits_t = tl.dot(kc, tl.trans(qn)) + tl.dot(kp, tl.trans(qp))
        logits = tl.trans(logits_t) * scale2
        logits = tl.where(mask_n[None, :], logits, -float("inf"))

        m_ij = tl.max(logits, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(logits - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kc)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = acc * inv_l[:, None]
    tl.store(
        out_ptr
        + b * stride_out_b
        + offs_h[:, None] * stride_out_h
        + offs_d[None, :] * stride_out_d,
        out.to(tl.bfloat16),
    )
    lse = tl.where(l_i > 0.0, m_i + tl.log2(l_i), -float("inf"))
    tl.store(lse_ptr + b * stride_lse_b + offs_h * stride_lse_h, lse)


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

    device = q_nope.device
    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    _mla_decode_kernel[(batch_size,)](
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        kv_indptr,
        kv_indices,
        output,
        lse,
        float(sm_scale),
        q_nope.stride(0),
        q_nope.stride(1),
        q_nope.stride(2),
        q_pe.stride(0),
        q_pe.stride(1),
        q_pe.stride(2),
        ckv_cache.stride(0),
        ckv_cache.stride(2),
        kpe_cache.stride(0),
        kpe_cache.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        lse.stride(0),
        lse.stride(1),
        BLOCK_N=32,
        BLOCK_H=16,
        BLOCK_D=512,
        BLOCK_DPE=64,
        num_warps=8,
        num_stages=1,
    )
    return output, lse
