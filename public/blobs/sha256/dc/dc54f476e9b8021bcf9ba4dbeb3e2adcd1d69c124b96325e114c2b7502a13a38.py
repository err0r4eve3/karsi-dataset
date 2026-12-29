import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    qn_ptr, qp_ptr, kc_ptr, kp_ptr, indptr_ptr, indices_ptr, out_ptr, lse_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_kc_t, stride_kc_d,
    stride_kp_t, stride_kp_d,
    stride_indptr, stride_indices,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    sm_scale,
    D: tl.constexpr, D_PE: tl.constexpr, HEADS: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, LOG2E: tl.constexpr,
):
    b = tl.program_id(0)
    offs_h = tl.arange(0, HEADS)
    offs_d = tl.arange(0, D)
    offs_dp = tl.arange(0, D_PE)

    qp = tl.load(
        qp_ptr + b * stride_qp_b + offs_h[:, None] * stride_qp_h + offs_dp[None, :] * stride_qp_d
    )
    offs_k = tl.arange(0, BLOCK_K)

    scale = sm_scale * LOG2E
    start = tl.load(indptr_ptr + b * stride_indptr)
    end = tl.load(indptr_ptr + (b + 1) * stride_indptr)
    n_tok = end - start

    m_i = tl.full([HEADS], -float("inf"), tl.float32)
    l_i = tl.zeros([HEADS], tl.float32)
    acc = tl.zeros([HEADS, D], tl.float32)

    offs_n0 = tl.arange(0, BLOCK_N)
    for blk in range(0, n_tok, BLOCK_N):
        offs_n = blk + offs_n0
        mask_n = offs_n < n_tok
        tok = tl.load(indices_ptr + (start + offs_n) * stride_indices, mask=mask_n, other=0)
        kp = tl.load(
            kp_ptr + tok[:, None] * stride_kp_t + offs_dp[None, :] * stride_kp_d,
            mask=mask_n[:, None], other=0.0,
        )
        qk = tl.dot(qp, tl.trans(kp))
        for k0 in range(0, D, BLOCK_K):
            offs_kd = k0 + offs_k
            qn_k = tl.load(
                qn_ptr + b * stride_qn_b + offs_h[:, None] * stride_qn_h + offs_kd[None, :] * stride_qn_d
            )
            kc_k = tl.load(
                kc_ptr + tok[:, None] * stride_kc_t + offs_kd[None, :] * stride_kc_d,
                mask=mask_n[:, None], other=0.0,
            )
            qk += tl.dot(qn_k, tl.trans(kc_k))
        qk = qk * scale
        qk = tl.where(mask_n[None, :], qk, -float("inf"))
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        kc = tl.load(
            kc_ptr + tok[:, None] * stride_kc_t + offs_d[None, :] * stride_kc_d,
            mask=mask_n[:, None], other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kc)
        m_i = m_new

    valid = l_i > 0.0
    l_safe = tl.where(valid, l_i, 1.0)
    acc = acc / l_safe[:, None]
    lse = tl.where(valid, m_i + tl.log(l_safe) * LOG2E, -float("inf"))
    out = acc.to(tl.bfloat16)

    tl.store(
        out_ptr + b * stride_out_b + offs_h[:, None] * stride_out_h + offs_d[None, :] * stride_out_d,
        out,
    )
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
    assert num_kv_indices == kv_indptr[-1].item()

    device = q_nope.device
    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty(
        (batch_size, num_qo_heads), dtype=torch.float32, device=device
    )

    if batch_size > 0:
        BLOCK_N = 16
        _mla_decode_kernel[(batch_size,)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            output, lse,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            float(sm_scale),
            D=head_dim_ckv, D_PE=head_dim_kpe, HEADS=num_qo_heads,
            BLOCK_N=BLOCK_N, BLOCK_K=64, LOG2E=1.4426950408889634,
            num_warps=8, num_stages=1,
        )

    return output, lse
