import torch
import triton
import triton.language as tl


@triton.jit
def _dsa_fwd_kernel(
    q_nope_ptr, q_pe_ptr, kc_ptr, kp_ptr, idx_ptr, out_ptr, lse_ptr,
    stride_qn0, stride_qn1, stride_qn2,
    stride_qp0, stride_qp1, stride_qp2,
    stride_kc0, stride_kc1, stride_kc2,
    stride_kp0, stride_kp1, stride_kp2,
    stride_idx0, stride_idx1,
    stride_out0, stride_out1, stride_out2,
    stride_lse0, stride_lse1,
    sm_scale,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KPE_DIM: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LOG2E: tl.constexpr,
):
    token = tl.program_id(0)

    h_off = tl.arange(0, NUM_HEADS)
    d_off = tl.arange(0, HEAD_DIM)
    pe_off = tl.arange(0, KPE_DIM)

    qn_ptrs = q_nope_ptr + token * stride_qn0 + h_off[:, None] * stride_qn1 + d_off[None, :] * stride_qn2
    qn = tl.load(qn_ptrs)
    qp_ptrs = q_pe_ptr + token * stride_qp0 + h_off[:, None] * stride_qp1 + pe_off[None, :] * stride_qp2
    qp = tl.load(qp_ptrs)

    idx_off_all = tl.arange(0, TOPK)
    idx_all = tl.load(idx_ptr + token * stride_idx0 + idx_off_all * stride_idx1)
    valid_all = idx_all >= 0
    last_valid = tl.max(tl.where(valid_all, idx_off_all, -1), axis=0)
    nslots = last_valid + 1

    m2 = tl.full([NUM_HEADS], float("-inf"), dtype=tl.float32)
    l = tl.zeros([NUM_HEADS], dtype=tl.float32)
    acc = tl.zeros([NUM_HEADS, HEAD_DIM], dtype=tl.float32)

    for start in range(0, nslots, BLOCK_K):
        k_off = start + tl.arange(0, BLOCK_K)
        idx = tl.load(idx_ptr + token * stride_idx0 + k_off * stride_idx1, mask=k_off < nslots, other=-1)
        valid = idx >= 0
        nvalid = tl.sum(valid.to(tl.int32), axis=0)
        if nvalid > 0:
            safe_idx = tl.where(valid, idx, 0)
            page = safe_idx // PAGE_SIZE
            row = safe_idx % PAGE_SIZE
            kc_ptrs = kc_ptr + page[:, None] * stride_kc0 + row[:, None] * stride_kc1 + d_off[None, :] * stride_kc2
            kc = tl.load(kc_ptrs, mask=valid[:, None], other=0.0)
            kp_ptrs = kp_ptr + page[:, None] * stride_kp0 + row[:, None] * stride_kp1 + pe_off[None, :] * stride_kp2
            kp = tl.load(kp_ptrs, mask=valid[:, None], other=0.0)
            logits = tl.dot(qn, tl.trans(kc)) + tl.dot(qp, tl.trans(kp))
            logits = logits * (sm_scale * LOG2E)
            logits = tl.where(valid[None, :], logits, float("-inf"))
            m_new = tl.maximum(m2, tl.max(logits, axis=1))
            alpha = tl.math.exp2(m2 - m_new)
            p = tl.math.exp2(logits - m_new[:, None])
            l = l * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kc)
            m2 = m_new

    l_safe = tl.where(l > 0, l, 1.0)
    out = acc / l_safe[:, None]
    lse = m2 + tl.math.log2(l_safe)
    out_ptrs = out_ptr + token * stride_out0 + h_off[:, None] * stride_out1 + d_off[None, :] * stride_out2
    tl.store(out_ptrs, out.to(tl.bfloat16))
    lse_ptrs = lse_ptr + token * stride_lse0 + h_off * stride_lse1
    tl.store(lse_ptrs, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    num_pages, page_size, _ = ckv_cache.shape
    topk = sparse_indices.shape[-1]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 64
    assert topk == 2048
    assert sparse_indices.shape[0] == num_tokens
    assert sparse_indices.shape[-1] == topk
    assert ckv_cache.shape[1] == page_size

    device = q_nope.device

    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=device)

    grid = (num_tokens,)
    _dsa_fwd_kernel[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        sm_scale,
        NUM_HEADS=num_qo_heads,
        HEAD_DIM=head_dim_ckv,
        KPE_DIM=head_dim_kpe,
        TOPK=topk,
        BLOCK_K=32,
        PAGE_SIZE=page_size,
        LOG2E=1.4426950408889634,
        num_warps=8,
        num_stages=1,
    )

    return out, lse
