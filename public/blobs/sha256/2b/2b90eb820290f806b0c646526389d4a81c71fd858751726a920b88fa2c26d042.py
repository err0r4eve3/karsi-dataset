import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _dsa_attn(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, idx_ptr, s_ptr, out_ptr, lse_ptr,
    scale2,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_r, stride_ckv_d,
    stride_kpe_p, stride_kpe_r, stride_kpe_d,
    stride_idx_b, stride_idx_k,
    stride_s_b, stride_s_h, stride_s_k,
    stride_o_b, stride_o_h, stride_o_d,
    stride_l_b, stride_l_h,
    TOPK: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    DKP: tl.constexpr, PS: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h_off = tl.arange(0, H).to(tl.int64)
    dd_off = tl.arange(0, BLOCK_D).to(tl.int64)
    dp_off = tl.arange(0, DKP).to(tl.int64)
    n_off = tl.arange(0, BLOCK_N).to(tl.int64)

    qp = tl.load(q_pe_ptr + b * stride_qp_b + h_off[:, None] * stride_qp_h + dp_off[None, :] * stride_qp_d)

    m_i = tl.full([H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([H], dtype=tl.float32)

    idx_base = idx_ptr + b * stride_idx_b
    q_base = q_nope_ptr + b * stride_qn_b + h_off[:, None] * stride_qn_h
    s_base = s_ptr + b * stride_s_b + h_off[:, None] * stride_s_h

    for i in range(0, TOPK, BLOCK_N):
        idx = tl.load(idx_base + (i + n_off) * stride_idx_k, mask=i + n_off < TOPK, other=-1)
        valid = idx >= 0
        if tl.max(valid.to(tl.int32), axis=0) > 0:
            safe = tl.where(valid, idx, 0)
            page = (safe // PS).to(tl.int64)
            off = (safe % PS).to(tl.int64)
            krow = ckv_ptr + page * stride_ckv_p + off * stride_ckv_r
            s_blk = tl.zeros([H, BLOCK_N], dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                Kc = tl.load(
                    krow[:, None] + (d0 + dd_off)[None, :] * stride_ckv_d,
                    mask=valid[:, None], other=0.0,
                )
                Qc = tl.load(q_base + (d0 + dd_off)[None, :] * stride_qn_d)
                s_blk = s_blk + tl.dot(Qc, tl.trans(Kc))
            prow = kpe_ptr + page * stride_kpe_p + off * stride_kpe_r
            Pk = tl.load(prow[:, None] + dp_off[None, :] * stride_kpe_d, mask=valid[:, None], other=0.0)
            s_blk = s_blk + tl.dot(qp, tl.trans(Pk))
            s_blk = s_blk * scale2
            s_blk = tl.where(valid[None, :], s_blk, float("-inf"))
            tl.store(s_base + (i + n_off)[None, :] * stride_s_k, s_blk, mask=(i + n_off < TOPK)[None, :])
            m_new = tl.maximum(m_i, tl.max(s_blk, axis=1))
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(tl.exp2(s_blk - m_new[:, None]), axis=1)
            m_i = m_new

    lse = m_i + tl.math.log2(l_i)
    tl.store(lse_ptr + b * stride_l_b + h_off * stride_l_h, lse)
    tl.debug_barrier()

    for d0 in range(0, D, BLOCK_D):
        acc_c = tl.zeros([H, BLOCK_D], dtype=tl.float32)
        for i in range(0, TOPK, BLOCK_N):
            idx = tl.load(idx_base + (i + n_off) * stride_idx_k, mask=i + n_off < TOPK, other=-1)
            valid = idx >= 0
            if tl.max(valid.to(tl.int32), axis=0) > 0:
                s_blk = tl.load(
                    s_base + (i + n_off)[None, :] * stride_s_k,
                    mask=(i + n_off < TOPK)[None, :], other=float("-inf"),
                )
                p = tl.exp2(s_blk - m_i[:, None])
                safe = tl.where(valid, idx, 0)
                page = (safe // PS).to(tl.int64)
                off = (safe % PS).to(tl.int64)
                krow = ckv_ptr + page * stride_ckv_p + off * stride_ckv_r
                Kc = tl.load(
                    krow[:, None] + (d0 + dd_off)[None, :] * stride_ckv_d,
                    mask=valid[:, None], other=0.0,
                )
                p_hi = p.to(tl.bfloat16)
                p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
                acc_c = acc_c + tl.dot(p_hi, Kc) + tl.dot(p_lo, Kc)
        out_c = acc_c / l_i[:, None]
        tl.store(
            out_ptr + b * stride_o_b + h_off[:, None] * stride_o_h + (d0 + dd_off)[None, :] * stride_o_d,
            out_c.to(tl.bfloat16),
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
    s_scratch = torch.empty(
        (num_tokens, num_qo_heads, topk), device=device, dtype=torch.float32
    )

    _dsa_attn[(num_tokens,)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, s_scratch, out, lse,
        sm_scale * LOG2E,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        s_scratch.stride(0), s_scratch.stride(1), s_scratch.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        TOPK=topk,
        H=num_qo_heads,
        D=head_dim_ckv,
        DKP=head_dim_kpe,
        PS=page_size,
        BLOCK_N=64,
        BLOCK_D=128,
        num_warps=8,
        num_stages=2,
    )
    return out, lse
