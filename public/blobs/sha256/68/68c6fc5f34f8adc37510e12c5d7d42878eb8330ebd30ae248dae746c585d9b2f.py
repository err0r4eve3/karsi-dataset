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
    NUM_D_CHUNKS: tl.constexpr,
    D_CHUNK: tl.constexpr,
    NUM_HEAD_GROUPS: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // (NUM_D_CHUNKS * NUM_HEAD_GROUPS)
    rem = pid % (NUM_D_CHUNKS * NUM_HEAD_GROUPS)
    dchunk = rem // NUM_HEAD_GROUPS
    hgroup = rem % NUM_HEAD_GROUPS

    h_off = hgroup * HEADS_PER_GROUP + tl.arange(0, HEADS_PER_GROUP)
    d0 = tl.arange(0, D_CHUNK)
    pe_off = tl.arange(0, KPE_DIM)

    q0_ptrs = q_nope_ptr + token * stride_qn0 + h_off[:, None] * stride_qn1 + d0[None, :] * stride_qn2
    q0 = tl.load(q0_ptrs)
    q1_ptrs = q_nope_ptr + token * stride_qn0 + h_off[:, None] * stride_qn1 + (D_CHUNK + d0)[None, :] * stride_qn2
    q1 = tl.load(q1_ptrs)
    q2_ptrs = q_nope_ptr + token * stride_qn0 + h_off[:, None] * stride_qn1 + (2 * D_CHUNK + d0)[None, :] * stride_qn2
    q2 = tl.load(q2_ptrs)
    q3_ptrs = q_nope_ptr + token * stride_qn0 + h_off[:, None] * stride_qn1 + (3 * D_CHUNK + d0)[None, :] * stride_qn2
    q3 = tl.load(q3_ptrs)
    q4_ptrs = q_nope_ptr + token * stride_qn0 + h_off[:, None] * stride_qn1 + (4 * D_CHUNK + d0)[None, :] * stride_qn2
    q4 = tl.load(q4_ptrs)
    q5_ptrs = q_nope_ptr + token * stride_qn0 + h_off[:, None] * stride_qn1 + (5 * D_CHUNK + d0)[None, :] * stride_qn2
    q5 = tl.load(q5_ptrs)
    q6_ptrs = q_nope_ptr + token * stride_qn0 + h_off[:, None] * stride_qn1 + (6 * D_CHUNK + d0)[None, :] * stride_qn2
    q6 = tl.load(q6_ptrs)
    q7_ptrs = q_nope_ptr + token * stride_qn0 + h_off[:, None] * stride_qn1 + (7 * D_CHUNK + d0)[None, :] * stride_qn2
    q7 = tl.load(q7_ptrs)
    qp_ptrs = q_pe_ptr + token * stride_qp0 + h_off[:, None] * stride_qp1 + pe_off[None, :] * stride_qp2
    qp = tl.load(qp_ptrs)

    m2 = tl.full([HEADS_PER_GROUP], float("-inf"), dtype=tl.float32)
    l = tl.zeros([HEADS_PER_GROUP], dtype=tl.float32)
    acc = tl.zeros([HEADS_PER_GROUP, D_CHUNK], dtype=tl.float32)

    for start in range(0, TOPK, BLOCK_K):
        k_off = start + tl.arange(0, BLOCK_K)
        idx = tl.load(idx_ptr + token * stride_idx0 + k_off * stride_idx1)
        valid = idx >= 0
        nvalid = tl.sum(valid.to(tl.int32), axis=0)
        if nvalid > 0:
            safe_idx = tl.where(valid, idx, 0)
            page = safe_idx // PAGE_SIZE
            row = safe_idx % PAGE_SIZE

            kc0_ptrs = kc_ptr + page[:, None] * stride_kc0 + row[:, None] * stride_kc1 + d0[None, :] * stride_kc2
            kc0 = tl.load(kc0_ptrs, mask=valid[:, None], other=0.0)
            logits = tl.dot(q0, tl.trans(kc0))
            kc1_ptrs = kc_ptr + page[:, None] * stride_kc0 + row[:, None] * stride_kc1 + (D_CHUNK + d0)[None, :] * stride_kc2
            kc1 = tl.load(kc1_ptrs, mask=valid[:, None], other=0.0)
            logits = logits + tl.dot(q1, tl.trans(kc1))
            kc2_ptrs = kc_ptr + page[:, None] * stride_kc0 + row[:, None] * stride_kc1 + (2 * D_CHUNK + d0)[None, :] * stride_kc2
            kc2 = tl.load(kc2_ptrs, mask=valid[:, None], other=0.0)
            logits = logits + tl.dot(q2, tl.trans(kc2))
            kc3_ptrs = kc_ptr + page[:, None] * stride_kc0 + row[:, None] * stride_kc1 + (3 * D_CHUNK + d0)[None, :] * stride_kc2
            kc3 = tl.load(kc3_ptrs, mask=valid[:, None], other=0.0)
            logits = logits + tl.dot(q3, tl.trans(kc3))
            kc4_ptrs = kc_ptr + page[:, None] * stride_kc0 + row[:, None] * stride_kc1 + (4 * D_CHUNK + d0)[None, :] * stride_kc2
            kc4 = tl.load(kc4_ptrs, mask=valid[:, None], other=0.0)
            logits = logits + tl.dot(q4, tl.trans(kc4))
            kc5_ptrs = kc_ptr + page[:, None] * stride_kc0 + row[:, None] * stride_kc1 + (5 * D_CHUNK + d0)[None, :] * stride_kc2
            kc5 = tl.load(kc5_ptrs, mask=valid[:, None], other=0.0)
            logits = logits + tl.dot(q5, tl.trans(kc5))
            kc6_ptrs = kc_ptr + page[:, None] * stride_kc0 + row[:, None] * stride_kc1 + (6 * D_CHUNK + d0)[None, :] * stride_kc2
            kc6 = tl.load(kc6_ptrs, mask=valid[:, None], other=0.0)
            logits = logits + tl.dot(q6, tl.trans(kc6))
            kc7_ptrs = kc_ptr + page[:, None] * stride_kc0 + row[:, None] * stride_kc1 + (7 * D_CHUNK + d0)[None, :] * stride_kc2
            kc7 = tl.load(kc7_ptrs, mask=valid[:, None], other=0.0)
            logits = logits + tl.dot(q7, tl.trans(kc7))
            kp_ptrs = kp_ptr + page[:, None] * stride_kp0 + row[:, None] * stride_kp1 + pe_off[None, :] * stride_kp2
            kp = tl.load(kp_ptrs, mask=valid[:, None], other=0.0)
            logits = logits + tl.dot(qp, tl.trans(kp))

            logits = logits * (sm_scale * LOG2E)
            logits = tl.where(valid[None, :], logits, float("-inf"))
            m_new = tl.maximum(m2, tl.max(logits, axis=1))
            alpha = tl.math.exp2(m2 - m_new)
            p = tl.math.exp2(logits - m_new[:, None])
            l = l * alpha + tl.sum(p, axis=1)

            d_base = dchunk * D_CHUNK
            kc_slice_ptrs = kc_ptr + page[:, None] * stride_kc0 + row[:, None] * stride_kc1 + (d_base + d0)[None, :] * stride_kc2
            kc_slice = tl.load(kc_slice_ptrs, mask=valid[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kc_slice)
            m2 = m_new

    l_safe = tl.where(l > 0, l, 1.0)
    out = acc / l_safe[:, None]
    lse = m2 + tl.math.log2(l_safe)
    out_ptrs = out_ptr + token * stride_out0 + h_off[:, None] * stride_out1 + (dchunk * D_CHUNK + d0)[None, :] * stride_out2
    tl.store(out_ptrs, out.to(tl.bfloat16))
    if dchunk == 0:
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

    grid = (num_tokens * 16,)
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
        NUM_D_CHUNKS=8,
        D_CHUNK=64,
        NUM_HEAD_GROUPS=2,
        HEADS_PER_GROUP=8,
        num_warps=8,
        num_stages=1,
    )

    return out, lse
