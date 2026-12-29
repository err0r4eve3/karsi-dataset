import math
import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _dsa_sparse_attn_kernel(
    Q_nope_ptr,
    Q_pe_ptr,
    Ckv_ptr,
    Kpe_ptr,
    Idx_ptr,
    Out_ptr,
    Lse_ptr,
    stride_qn_t, stride_qn_h, stride_qn_d,
    stride_qp_t, stride_qp_h, stride_qp_d,
    stride_c_p, stride_c_s, stride_c_d,
    stride_k_p, stride_k_s, stride_k_d,
    stride_i_t, stride_i_k,
    stride_o_t, stride_o_h, stride_o_d,
    stride_l_t, stride_l_h,
    sm_scale_log2,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEADS: tl.constexpr,
    D_CKV: tl.constexpr,
    D_HALF: tl.constexpr,
    D_KPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tok_id = tl.program_id(0)

    offs_h = tl.arange(0, HEADS)
    offs_d0 = tl.arange(0, D_HALF)
    offs_d1 = D_HALF + tl.arange(0, D_HALF)
    offs_p = tl.arange(0, D_KPE)

    qn0_ptrs = Q_nope_ptr + tok_id * stride_qn_t + offs_h[:, None] * stride_qn_h + offs_d0[None, :] * stride_qn_d
    qn1_ptrs = Q_nope_ptr + tok_id * stride_qn_t + offs_h[:, None] * stride_qn_h + offs_d1[None, :] * stride_qn_d
    qp_ptrs = Q_pe_ptr + tok_id * stride_qp_t + offs_h[:, None] * stride_qp_h + offs_p[None, :] * stride_qp_d

    qn0 = tl.load(qn0_ptrs)
    qn1 = tl.load(qn1_ptrs)
    qp = tl.load(qp_ptrs)

    m_i = tl.full([HEADS], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([HEADS], dtype=tl.float32)
    acc0 = tl.zeros([HEADS, D_HALF], dtype=tl.float32)
    acc1 = tl.zeros([HEADS, D_HALF], dtype=tl.float32)

    idx_base = Idx_ptr + tok_id * stride_i_t
    offs_n = tl.arange(0, BLOCK_N)

    for start_n in range(0, TOPK, BLOCK_N):
        k_offs = start_n + offs_n
        idx = tl.load(idx_base + k_offs * stride_i_k, mask=k_offs < TOPK, other=-1)
        valid = (idx >= 0) & (k_offs < TOPK)
        if tl.sum(valid.to(tl.int32)) > 0:
            safe_idx = tl.where(valid, idx, 0)
            page_id = safe_idx // PAGE_SIZE
            page_off = safe_idx % PAGE_SIZE

            ckv_row = page_id * stride_c_p + page_off * stride_c_s
            kpe_row = page_id * stride_k_p + page_off * stride_k_s

            kc0 = tl.load(
                Ckv_ptr + ckv_row[:, None] + offs_d0[None, :] * stride_c_d,
                mask=valid[:, None],
                other=0.0,
            )
            kc1 = tl.load(
                Ckv_ptr + ckv_row[:, None] + offs_d1[None, :] * stride_c_d,
                mask=valid[:, None],
                other=0.0,
            )
            kp = tl.load(
                Kpe_ptr + kpe_row[:, None] + offs_p[None, :] * stride_k_d,
                mask=valid[:, None],
                other=0.0,
            )

            qk = tl.dot(qn0, tl.trans(kc0))
            qk = tl.dot(qn1, tl.trans(kc1), qk)
            qk = tl.dot(qp, tl.trans(kp), qk)
            qk = qk * sm_scale_log2
            qk = tl.where(valid[None, :], qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp2(qk - m_ij[:, None])
            alpha = tl.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            p_bf16 = p.to(tl.bfloat16)
            acc0 = acc0 * alpha[:, None]
            acc0 = tl.dot(p_bf16, kc0, acc0)
            acc1 = acc1 * alpha[:, None]
            acc1 = tl.dot(p_bf16, kc1, acc1)
            m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out0 = (acc0 * inv_l[:, None]).to(tl.bfloat16)
    out1 = (acc1 * inv_l[:, None]).to(tl.bfloat16)
    lse = m_i + tl.log2(l_i)

    tl.store(Out_ptr + tok_id * stride_o_t + offs_h[:, None] * stride_o_h + offs_d0[None, :] * stride_o_d, out0)
    tl.store(Out_ptr + tok_id * stride_o_t + offs_h[:, None] * stride_o_h + offs_d1[None, :] * stride_o_d, out1)
    tl.store(Lse_ptr + tok_id * stride_l_t + offs_h * stride_l_h, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    _, page_size, _ = ckv_cache.shape
    topk = sparse_indices.shape[-1]

    out = torch.empty_like(q_nope)
    lse = torch.empty((num_tokens, num_qo_heads), device=q_nope.device, dtype=torch.float32)

    sm_scale_log2 = float(sm_scale) * _LOG2E
    grid = (num_tokens,)
    _dsa_sparse_attn_kernel[grid](
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        sparse_indices,
        out,
        lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        sm_scale_log2,
        TOPK=topk,
        PAGE_SIZE=page_size,
        HEADS=num_qo_heads,
        D_CKV=head_dim_ckv,
        D_HALF=head_dim_ckv // 2,
        D_KPE=head_dim_kpe,
        BLOCK_N=16,
        num_warps=8,
        num_stages=1,
    )
    return out, lse
