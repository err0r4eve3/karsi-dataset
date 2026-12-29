import torch
import triton
import triton.language as tl


@triton.jit
def _dsa_logits_kernel(
    q_nope_ptr, q_pe_ptr, kc_ptr, kp_ptr, idx_ptr, logits_ptr, m_ptr, l_ptr, lse_ptr,
    stride_qn0, stride_qn1, stride_qn2,
    stride_qp0, stride_qp1, stride_qp2,
    stride_kc0, stride_kc1, stride_kc2,
    stride_kp0, stride_kp1, stride_kp2,
    stride_idx0, stride_idx1,
    stride_logits0, stride_logits1, stride_logits2,
    stride_m0, stride_m1,
    stride_lbuf0, stride_lbuf1,
    stride_lse0, stride_lse1,
    sm_scale,
    NUM_HEADS: tl.constexpr,
    KPE_DIM: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LOG2E: tl.constexpr,
    D_CHUNK: tl.constexpr,
):
    token = tl.program_id(0)
    h_off = tl.arange(0, NUM_HEADS)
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

    m2 = tl.full([NUM_HEADS], float("-inf"), dtype=tl.float32)
    l = tl.zeros([NUM_HEADS], dtype=tl.float32)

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
            logits_ptrs = logits_ptr + token * stride_logits0 + h_off[:, None] * stride_logits1 + k_off[None, :] * stride_logits2
            tl.store(logits_ptrs, logits)
            m_new = tl.maximum(m2, tl.max(logits, axis=1))
            alpha = tl.math.exp2(m2 - m_new)
            p = tl.math.exp2(logits - m_new[:, None])
            l = l * alpha + tl.sum(p, axis=1)
            m2 = m_new

    tl.store(m_ptr + token * stride_m0 + h_off * stride_m1, m2)
    tl.store(l_ptr + token * stride_lbuf0 + h_off * stride_lbuf1, l)
    l_safe = tl.where(l > 0, l, 1.0)
    lse = m2 + tl.math.log2(l_safe)
    tl.store(lse_ptr + token * stride_lse0 + h_off * stride_lse1, lse)


@triton.jit
def _dsa_out_kernel(
    kc_ptr, idx_ptr, logits_ptr, m_ptr, l_ptr, out_ptr,
    stride_kc0, stride_kc1, stride_kc2,
    stride_idx0, stride_idx1,
    stride_logits0, stride_logits1, stride_logits2,
    stride_m0, stride_m1,
    stride_lbuf0, stride_lbuf1,
    stride_out0, stride_out1, stride_out2,
    NUM_HEADS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    NUM_D_CHUNKS: tl.constexpr,
    D_CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // NUM_D_CHUNKS
    dchunk = pid % NUM_D_CHUNKS
    h_off = tl.arange(0, NUM_HEADS)
    d0 = tl.arange(0, D_CHUNK)

    m2 = tl.load(m_ptr + token * stride_m0 + h_off * stride_m1)
    l = tl.load(l_ptr + token * stride_lbuf0 + h_off * stride_lbuf1)
    acc = tl.zeros([NUM_HEADS, D_CHUNK], dtype=tl.float32)

    for start in range(0, TOPK, BLOCK_K):
        k_off = start + tl.arange(0, BLOCK_K)
        idx = tl.load(idx_ptr + token * stride_idx0 + k_off * stride_idx1)
        valid = idx >= 0
        nvalid = tl.sum(valid.to(tl.int32), axis=0)
        if nvalid > 0:
            logits_ptrs = logits_ptr + token * stride_logits0 + h_off[:, None] * stride_logits1 + k_off[None, :] * stride_logits2
            logits = tl.load(logits_ptrs)
            p = tl.math.exp2(logits - m2[:, None])
            p = tl.where(valid[None, :], p, 0.0)
            safe_idx = tl.where(valid, idx, 0)
            page = safe_idx // PAGE_SIZE
            row = safe_idx % PAGE_SIZE
            d_base = dchunk * D_CHUNK
            kc_slice_ptrs = kc_ptr + page[:, None] * stride_kc0 + row[:, None] * stride_kc1 + (d_base + d0)[None, :] * stride_kc2
            kc_slice = tl.load(kc_slice_ptrs, mask=valid[:, None], other=0.0)
            acc = acc + tl.dot(p.to(tl.bfloat16), kc_slice)

    l_safe = tl.where(l > 0, l, 1.0)
    out = acc / l_safe[:, None]
    out_ptrs = out_ptr + token * stride_out0 + h_off[:, None] * stride_out1 + (dchunk * D_CHUNK + d0)[None, :] * stride_out2
    tl.store(out_ptrs, out.to(tl.bfloat16))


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
    logits_buf = torch.empty((num_tokens, num_qo_heads, topk), dtype=torch.float32, device=device)
    m_buf = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=device)
    l_buf = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=device)

    grid_a = (num_tokens,)
    _dsa_logits_kernel[grid_a](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, logits_buf, m_buf, l_buf, lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        logits_buf.stride(0), logits_buf.stride(1), logits_buf.stride(2),
        m_buf.stride(0), m_buf.stride(1),
        l_buf.stride(0), l_buf.stride(1),
        lse.stride(0), lse.stride(1),
        sm_scale,
        NUM_HEADS=num_qo_heads,
        KPE_DIM=head_dim_kpe,
        TOPK=topk,
        BLOCK_K=32,
        PAGE_SIZE=page_size,
        LOG2E=1.4426950408889634,
        D_CHUNK=64,
        num_warps=8,
        num_stages=1,
    )

    grid_b = (num_tokens * 8,)
    _dsa_out_kernel[grid_b](
        ckv_cache, sparse_indices, logits_buf, m_buf, l_buf, out,
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        logits_buf.stride(0), logits_buf.stride(1), logits_buf.stride(2),
        m_buf.stride(0), m_buf.stride(1),
        l_buf.stride(0), l_buf.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        NUM_HEADS=num_qo_heads,
        TOPK=topk,
        BLOCK_K=32,
        PAGE_SIZE=page_size,
        NUM_D_CHUNKS=8,
        D_CHUNK=64,
        num_warps=8,
        num_stages=1,
    )

    return out, lse
