import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr,
    kv_indptr_ptr, kv_indices_ptr,
    out_ptr, lse_ptr,
    sm_scale,
    stride_qn_b: tl.constexpr, stride_qn_h: tl.constexpr, stride_qn_d: tl.constexpr,
    stride_qp_b: tl.constexpr, stride_qp_h: tl.constexpr, stride_qp_d: tl.constexpr,
    stride_ckv_p: tl.constexpr, stride_ckv_d: tl.constexpr,
    stride_kpe_p: tl.constexpr, stride_kpe_d: tl.constexpr,
    stride_ip: tl.constexpr, stride_ix: tl.constexpr,
    stride_o_b: tl.constexpr, stride_o_h: tl.constexpr, stride_o_d: tl.constexpr,
    stride_l_b: tl.constexpr, stride_l_h: tl.constexpr,
    D: tl.constexpr,
    DP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)

    beg = tl.load(kv_indptr_ptr + b * stride_ip)
    end = tl.load(kv_indptr_ptr + (b + 1) * stride_ip)
    L = end - beg

    n_offs = tl.arange(0, BLOCK_N)
    d_offs = tl.arange(0, D)
    dp_offs = tl.arange(0, DP)

    qn = tl.load(q_nope_ptr + b * stride_qn_b + h * stride_qn_h + d_offs * stride_qn_d).to(tl.float32)
    qp = tl.load(q_pe_ptr + b * stride_qp_b + h * stride_qp_h + dp_offs * stride_qp_d).to(tl.float32)

    m_i = tl.sum(tl.full((1,), float("-inf"), tl.float32), axis=0)
    l_i = tl.sum(tl.zeros((1,), tl.float32), axis=0)
    acc = tl.zeros((D,), tl.float32)
    scale = sm_scale * 1.4426950408889634

    for start_n in range(0, L, BLOCK_N):
        offs_n = start_n + n_offs
        mask_n = offs_n < L
        tok = tl.load(kv_indices_ptr + (beg + offs_n) * stride_ix, mask=mask_n, other=0)

        kv = tl.load(ckv_ptr + tok[:, None] * stride_ckv_p + d_offs[None, :] * stride_ckv_d,
                     mask=mask_n[:, None], other=0.0).to(tl.float32)
        kp = tl.load(kpe_ptr + tok[:, None] * stride_kpe_p + dp_offs[None, :] * stride_kpe_d,
                     mask=mask_n[:, None], other=0.0).to(tl.float32)

        logits = tl.sum(kv * qn[None, :], axis=1) + tl.sum(kp * qp[None, :], axis=1)
        logits = tl.where(mask_n, logits * scale, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(logits, axis=0))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(logits - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new
        acc = acc * alpha + tl.sum(p[:, None] * kv, axis=0)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_base = out_ptr + b * stride_o_b + h * stride_o_h
    tl.store(out_base + d_offs * stride_o_d, (acc * inv_l).to(tl.bfloat16))
    lse = tl.where(l_i > 0.0, m_i + tl.log2(l_i), float("-inf"))
    tl.store(lse_ptr + b * stride_l_b + h * stride_l_h, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    device = q_nope.device

    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    _mla_decode_kernel[(batch_size, num_qo_heads)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse, sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        kv_indptr.stride(0), kv_indices.stride(0),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        D=head_dim_ckv, DP=head_dim_kpe,
        BLOCK_N=16,
        num_warps=8, num_stages=1,
    )
    return output, lse
