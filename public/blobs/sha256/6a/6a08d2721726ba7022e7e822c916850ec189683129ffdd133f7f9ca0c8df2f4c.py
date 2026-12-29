import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr,
    kv_indptr_ptr, kv_indices_ptr,
    out_ptr, lse_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_o_b, stride_o_h, stride_o_d,
    sm_scale_log2e,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    D_PE: tl.constexpr,
):
    b = tl.program_id(0)
    beg = tl.load(kv_indptr_ptr + b)
    end = tl.load(kv_indptr_ptr + b + 1)
    L = end - beg

    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    offs_pe = tl.arange(0, D_PE)

    m_i = tl.full([H], -float("inf"), tl.float32)
    l_i = tl.zeros([H], tl.float32)
    acc = tl.zeros([H, D], tl.float32)

    for start in range(0, L, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < L
        tok = tl.load(kv_indices_ptr + beg + offs_n, mask=mask_n, other=0)

        qk = tl.zeros([H, BLOCK_N], tl.float32)
        for k0 in range(0, D, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            qn_k = tl.load(q_nope_ptr + b * stride_qn_b
                           + offs_h[:, None] * stride_qn_h
                           + offs_k[None, :] * stride_qn_d)
            kc_k = tl.load(ckv_ptr + tok[:, None] * stride_ckv_p
                           + offs_k[None, :] * stride_ckv_d,
                           mask=mask_n[:, None], other=0.0)
            qk += tl.dot(qn_k, tl.trans(kc_k), out_dtype=tl.float32)

        qp = tl.load(q_pe_ptr + b * stride_qp_b
                     + offs_h[:, None] * stride_qp_h
                     + offs_pe[None, :] * stride_qp_d)
        kp = tl.load(kpe_ptr + tok[:, None] * stride_kpe_p
                     + offs_pe[None, :] * stride_kpe_d,
                     mask=mask_n[:, None], other=0.0)
        qk += tl.dot(qp, tl.trans(kp), out_dtype=tl.float32)
        qk = qk * sm_scale_log2e
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        kc = tl.load(ckv_ptr + tok[:, None] * stride_ckv_p
                     + offs_d[None, :] * stride_ckv_d,
                     mask=mask_n[:, None], other=0.0)
        acc = acc + tl.dot(p.to(tl.bfloat16), kc, out_dtype=tl.float32)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = acc * inv_l[:, None]
    out = tl.where(l_i[:, None] > 0.0, out, 0.0)
    lse_safe = tl.where(l_i > 0.0, l_i, 1.0)
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(lse_safe), -float("inf"))

    tl.store(out_ptr + b * stride_o_b
             + offs_h[:, None] * stride_o_h
             + offs_d[None, :] * stride_o_d,
             out.to(tl.bfloat16))
    tl.store(lse_ptr + b * H + offs_h, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    device = q_nope.device

    output = torch.zeros(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.full(
        (batch_size, num_qo_heads), -float("inf"), dtype=torch.float32, device=device
    )

    BLOCK_N = 32
    _mla_decode_kernel[(batch_size,)](
        q_nope, q_pe, ckv_cache, kpe_cache,
        kv_indptr, kv_indices,
        output, lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        float(sm_scale) * 1.4426950408889634,
        BLOCK_N=BLOCK_N,
        BLOCK_K=64,
        H=num_qo_heads,
        D=head_dim_ckv,
        D_PE=head_dim_kpe,
        num_warps=8,
        num_stages=1,
    )
    return output, lse
