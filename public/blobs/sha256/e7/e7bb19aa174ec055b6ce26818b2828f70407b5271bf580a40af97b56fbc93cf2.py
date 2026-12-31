import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _dsa_attn(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, idx_ptr, out_ptr, lse_ptr,
    scale2,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_r, stride_ckv_d,
    stride_kpe_p, stride_kpe_r, stride_kpe_d,
    stride_idx_b, stride_idx_k,
    stride_o_b, stride_o_h, stride_o_d,
    stride_l_b, stride_l_h,
    TOPK: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    DKP: tl.constexpr, PS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    offs_dp = tl.arange(0, DKP)
    offs_n = tl.arange(0, BLOCK_N)

    qn = tl.load(
        q_nope_ptr + b * stride_qn_b + offs_h[:, None] * stride_qn_h + offs_d[None, :] * stride_qn_d
    )
    qp = tl.load(
        q_pe_ptr + b * stride_qp_b + offs_h[:, None] * stride_qp_h + offs_dp[None, :] * stride_qp_d
    )

    m_i = tl.full([H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([H], dtype=tl.float32)
    acc = tl.zeros([H, D], dtype=tl.float32)

    idx_base = idx_ptr + b * stride_idx_b
    for i in range(0, TOPK, BLOCK_N):
        n_mask = i + offs_n < TOPK
        idx = tl.load(idx_base + (i + offs_n).to(tl.int64) * stride_idx_k, mask=n_mask, other=-1)
        valid = idx >= 0
        if tl.max(valid.to(tl.int32), axis=0) > 0:
            safe = tl.where(valid, idx, 0)
            page = (safe // PS).to(tl.int64)
            off = (safe % PS).to(tl.int64)
            krow = ckv_ptr + page * stride_ckv_p + off * stride_ckv_r
            K = tl.load(
                krow[:, None] + offs_d[None, :] * stride_ckv_d,
                mask=valid[:, None], other=0.0,
            )
            prow = kpe_ptr + page * stride_kpe_p + off * stride_kpe_r
            P = tl.load(
                prow[:, None] + offs_dp[None, :] * stride_kpe_d,
                mask=valid[:, None], other=0.0,
            )
            s = tl.dot(qn, tl.trans(K)) + tl.dot(qp, tl.trans(P))
            s = s * scale2
            s = tl.where(valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_hi = p.to(tl.bfloat16)
            p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
            acc = acc * alpha[:, None] + tl.dot(p_hi, K) + tl.dot(p_lo, K)
            m_i = m_new

    lse = m_i + tl.math.log2(l_i)
    tl.store(lse_ptr + b * stride_l_b + offs_h * stride_l_h, lse)
    out = acc / l_i[:, None]
    tl.store(
        out_ptr + b * stride_o_b + offs_h[:, None] * stride_o_h + offs_d[None, :] * stride_o_d,
        out.to(tl.bfloat16),
    )



@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    num_pages, page_size, _ = ckv_cache.shape
    topk = sparse_indices.shape[-1]

    device = q_nope.device
    out = torch.empty(
        (num_tokens, num_qo_heads, head_dim_ckv), device=device, dtype=torch.bfloat16
    )
    lse = torch.empty(
        (num_tokens, num_qo_heads), device=device, dtype=torch.float32
    )

    _dsa_attn[(num_tokens,)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse,
        sm_scale * LOG2E,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        TOPK=topk,
        H=num_qo_heads,
        D=head_dim_ckv,
        DKP=head_dim_kpe,
        PS=page_size,
        BLOCK_N=32,
        num_warps=8,
        num_stages=1,
    )
    return out, lse
