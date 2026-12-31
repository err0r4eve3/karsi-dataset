import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_paged_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, idx_ptr,
    out_ptr, lse_ptr, sm_scale,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kp_p, stride_kp_d,
    stride_o_b, stride_o_h, stride_o_d,
    stride_lse_b, stride_lse_h, stride_ind, stride_idx,
    LOG2E: tl.constexpr, H: tl.constexpr, D_NOPE: tl.constexpr,
    D_PE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    beg = tl.load(indptr_ptr + b * stride_ind)
    end = tl.load(indptr_ptr + (b + 1) * stride_ind)
    L = end - beg

    offs_h = tl.arange(0, H)
    offs_dn = tl.arange(0, D_NOPE)
    offs_dp = tl.arange(0, D_PE)

    qp = tl.load(q_pe_ptr + b * stride_qp_b + offs_h[:, None] * stride_qp_h + offs_dp[None, :] * stride_qp_d)

    m_i = tl.full([H], float("-inf"), tl.float32)
    l_i = tl.zeros([H], tl.float32)
    acc = tl.zeros([H, D_NOPE], tl.float32)

    for n0 in range(0, L, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        nmask = offs_n < L
        tok = tl.load(idx_ptr + (beg + offs_n) * stride_idx, mask=nmask, other=0).to(tl.int64)
        kp = tl.load(kpe_ptr + tok[:, None] * stride_kp_p + offs_dp[None, :] * stride_kp_d, mask=nmask[:, None], other=0.0)
        logits = tl.dot(qp, tl.trans(kp))
        for k0 in range(0, D_NOPE, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            qn_ch = tl.load(q_nope_ptr + b * stride_qn_b + offs_h[:, None] * stride_qn_h + offs_k[None, :] * stride_qn_d)
            kc_ch = tl.load(ckv_ptr + tok[:, None] * stride_ckv_p + offs_k[None, :] * stride_ckv_d, mask=nmask[:, None], other=0.0)
            logits = tl.dot(qn_ch, tl.trans(kc_ch), logits)
        s = logits * sm_scale
        s = tl.where(nmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2((s - m_new[:, None]) * LOG2E)
        alpha = tl.exp2((m_i - m_new) * LOG2E)
        l_i = l_i * alpha + tl.sum(p, 1)
        kc = tl.load(ckv_ptr + tok[:, None] * stride_ckv_p + offs_dn[None, :] * stride_ckv_d, mask=nmask[:, None], other=0.0)
        ph = p.to(tl.bfloat16)
        pl = (p - ph.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(ph, kc, acc * alpha[:, None])
        acc = tl.dot(pl, kc, acc)
        m_i = m_new

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / l_safe[:, None]
    lse_val = m_i * LOG2E + tl.log2(l_safe)
    lse_val = tl.where(l_i > 0.0, lse_val, float("-inf"))

    tl.store(out_ptr + b * stride_o_b + offs_h[:, None] * stride_o_h + offs_dn[None, :] * stride_o_d, out.to(tl.bfloat16))
    tl.store(lse_ptr + b * stride_lse_b + offs_h * stride_lse_h, lse_val)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]

    # Check constants
    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1

    # Check constraints
    assert len_indptr == batch_size + 1

    device = q_nope.device
    output = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    grid = (batch_size,)
    _mla_paged_decode_kernel[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        kv_indptr.stride(0), kv_indices.stride(0),
        LOG2E=1.4426950408889634,
        H=16, D_NOPE=512, D_PE=64, BLOCK_N=32, BLOCK_K=128,
        num_warps=8, num_stages=1,
    )
    return output, lse
