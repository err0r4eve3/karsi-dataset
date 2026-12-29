import torch
import triton
import triton.language as tl


@triton.jit
def _mla_paged_decode_kernel(
    Qn_ptr, Qp_ptr, Ckv_ptr, Kpe_ptr, Indptr_ptr, Indices_ptr,
    Out_ptr, Lse_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_indptr, stride_indices,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    sm_scale,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    KPE_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    offs_m = tl.arange(0, NUM_HEADS)
    offs_d = tl.arange(0, BLOCK_D)
    offs_kpe = tl.arange(0, KPE_DIM)
    offs_n0 = tl.arange(0, BLOCK_N)

    start = tl.load(Indptr_ptr + b * stride_indptr)
    end = tl.load(Indptr_ptr + (b + 1) * stride_indptr)

    qn_base = Qn_ptr + b * stride_qn_b + offs_m[:, None] * stride_qn_h
    qp_base = Qp_ptr + b * stride_qp_b + offs_m[:, None] * stride_qp_h

    acc0 = tl.zeros([NUM_HEADS, BLOCK_D], dtype=tl.float32)
    acc1 = tl.zeros([NUM_HEADS, BLOCK_D], dtype=tl.float32)
    acc2 = tl.zeros([NUM_HEADS, BLOCK_D], dtype=tl.float32)
    acc3 = tl.zeros([NUM_HEADS, BLOCK_D], dtype=tl.float32)
    m_i = tl.full([NUM_HEADS], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([NUM_HEADS], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634
    n_tokens = end - start
    num_blocks = (n_tokens + BLOCK_N - 1) // BLOCK_N

    for blk in range(0, num_blocks):
        offs_n = start + blk * BLOCK_N + offs_n0
        mask_n = offs_n < end
        tok = tl.load(Indices_ptr + offs_n * stride_indices, mask=mask_n, other=0)
        kbase = Ckv_ptr + tok[:, None] * stride_ckv_p
        q = tl.load(qn_base + (0 * BLOCK_D + offs_d)[None, :] * stride_qn_d)
        k = tl.load(kbase + (0 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k))
        q = tl.load(qn_base + (1 * BLOCK_D + offs_d)[None, :] * stride_qn_d)
        k = tl.load(kbase + (1 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k), logits)
        q = tl.load(qn_base + (2 * BLOCK_D + offs_d)[None, :] * stride_qn_d)
        k = tl.load(kbase + (2 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k), logits)
        q = tl.load(qn_base + (3 * BLOCK_D + offs_d)[None, :] * stride_qn_d)
        k = tl.load(kbase + (3 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k), logits)
        qp = tl.load(qp_base + offs_kpe[None, :] * stride_qp_d)
        kp = tl.load(
            Kpe_ptr + tok[:, None] * stride_kpe_p + offs_kpe[None, :] * stride_kpe_d,
            mask=mask_n[:, None], other=0.0,
        )
        logits = tl.dot(qp, tl.trans(kp), logits)
        logits = logits * qk_scale
        logits = tl.where(mask_n[None, :], logits, float("-inf"))

        m_ij = tl.max(logits, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(logits - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        p_bf = p.to(tl.bfloat16)
        v = tl.load(kbase + (0 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, v)
        v = tl.load(kbase + (1 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, v)
        v = tl.load(kbase + (2 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        acc2 = acc2 * alpha[:, None] + tl.dot(p_bf, v)
        v = tl.load(kbase + (3 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        acc3 = acc3 * alpha[:, None] + tl.dot(p_bf, v)

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    inv_l = 1.0 / l_safe
    out_base = Out_ptr + b * stride_out_b + offs_m[:, None] * stride_out_h
    tl.store(out_base + (0 * BLOCK_D + offs_d)[None, :] * stride_out_d, (acc0 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_base + (1 * BLOCK_D + offs_d)[None, :] * stride_out_d, (acc1 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_base + (2 * BLOCK_D + offs_d)[None, :] * stride_out_d, (acc2 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_base + (3 * BLOCK_D + offs_d)[None, :] * stride_out_d, (acc3 * inv_l[:, None]).to(tl.bfloat16))
    lse_val = tl.where(l_i > 0.0, m_i + tl.log2(l_safe), float("-inf"))
    tl.store(Lse_ptr + b * stride_lse_b + offs_m * stride_lse_h, lse_val)


@triton.jit
def _mla_paged_decode_split_kernel(
    Qn_ptr, Qp_ptr, Ckv_ptr, Kpe_ptr, Indptr_ptr, Indices_ptr,
    POut_ptr, Plse_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_indptr, stride_indices,
    stride_po_b, stride_po_s, stride_po_h, stride_po_d,
    stride_pl_b, stride_pl_s, stride_pl_h,
    sm_scale,
    num_splits,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    KPE_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // num_splits
    split = pid - b * num_splits
    offs_m = tl.arange(0, NUM_HEADS)
    offs_d = tl.arange(0, BLOCK_D)
    offs_kpe = tl.arange(0, KPE_DIM)
    offs_n0 = tl.arange(0, BLOCK_N)

    start = tl.load(Indptr_ptr + b * stride_indptr)
    end = tl.load(Indptr_ptr + (b + 1) * stride_indptr)
    n_total = end - start
    chunk = (n_total + num_splits - 1) // num_splits
    s_start = start + split * chunk
    s_end = s_start + chunk
    s_start = tl.minimum(s_start, end)
    s_end = tl.minimum(s_end, end)
    n_tokens = s_end - s_start
    num_blocks = (n_tokens + BLOCK_N - 1) // BLOCK_N

    qn_base = Qn_ptr + b * stride_qn_b + offs_m[:, None] * stride_qn_h
    qp_base = Qp_ptr + b * stride_qp_b + offs_m[:, None] * stride_qp_h

    acc0 = tl.zeros([NUM_HEADS, BLOCK_D], dtype=tl.float32)
    acc1 = tl.zeros([NUM_HEADS, BLOCK_D], dtype=tl.float32)
    acc2 = tl.zeros([NUM_HEADS, BLOCK_D], dtype=tl.float32)
    acc3 = tl.zeros([NUM_HEADS, BLOCK_D], dtype=tl.float32)
    m_i = tl.full([NUM_HEADS], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([NUM_HEADS], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634

    for blk in range(0, num_blocks):
        offs_n = s_start + blk * BLOCK_N + offs_n0
        mask_n = offs_n < s_end
        tok = tl.load(Indices_ptr + offs_n * stride_indices, mask=mask_n, other=0)
        kbase = Ckv_ptr + tok[:, None] * stride_ckv_p
        q = tl.load(qn_base + (0 * BLOCK_D + offs_d)[None, :] * stride_qn_d)
        k = tl.load(kbase + (0 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k))
        q = tl.load(qn_base + (1 * BLOCK_D + offs_d)[None, :] * stride_qn_d)
        k = tl.load(kbase + (1 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k), logits)
        q = tl.load(qn_base + (2 * BLOCK_D + offs_d)[None, :] * stride_qn_d)
        k = tl.load(kbase + (2 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k), logits)
        q = tl.load(qn_base + (3 * BLOCK_D + offs_d)[None, :] * stride_qn_d)
        k = tl.load(kbase + (3 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k), logits)
        qp = tl.load(qp_base + offs_kpe[None, :] * stride_qp_d)
        kp = tl.load(
            Kpe_ptr + tok[:, None] * stride_kpe_p + offs_kpe[None, :] * stride_kpe_d,
            mask=mask_n[:, None], other=0.0,
        )
        logits = tl.dot(qp, tl.trans(kp), logits)
        logits = logits * qk_scale
        logits = tl.where(mask_n[None, :], logits, float("-inf"))

        m_ij = tl.max(logits, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(logits - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        p_bf = p.to(tl.bfloat16)
        v = tl.load(kbase + (0 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, v)
        v = tl.load(kbase + (1 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, v)
        v = tl.load(kbase + (2 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        acc2 = acc2 * alpha[:, None] + tl.dot(p_bf, v)
        v = tl.load(kbase + (3 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        acc3 = acc3 * alpha[:, None] + tl.dot(p_bf, v)

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    inv_l = 1.0 / l_safe
    po_base = POut_ptr + b * stride_po_b + split * stride_po_s + offs_m[:, None] * stride_po_h
    tl.store(po_base + (0 * BLOCK_D + offs_d)[None, :] * stride_po_d, acc0 * inv_l[:, None])
    tl.store(po_base + (1 * BLOCK_D + offs_d)[None, :] * stride_po_d, acc1 * inv_l[:, None])
    tl.store(po_base + (2 * BLOCK_D + offs_d)[None, :] * stride_po_d, acc2 * inv_l[:, None])
    tl.store(po_base + (3 * BLOCK_D + offs_d)[None, :] * stride_po_d, acc3 * inv_l[:, None])
    plse = tl.where(l_i > 0.0, m_i + tl.log2(l_safe), float("-inf"))
    tl.store(Plse_ptr + b * stride_pl_b + split * stride_pl_s + offs_m * stride_pl_h, plse)


@triton.jit
def _mla_combine_kernel(
    POut_ptr, Plse_ptr, Out_ptr, Lse_ptr,
    num_splits,
    stride_po_b, stride_po_s, stride_po_h, stride_po_d,
    stride_pl_b, stride_pl_s, stride_pl_h,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // NUM_HEADS
    h = pid - b * NUM_HEADS
    offs_d = tl.arange(0, HEAD_DIM)
    po_base = POut_ptr + b * stride_po_b + h * stride_po_h
    pl_base = Plse_ptr + b * stride_pl_b + h * stride_pl_h
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    m = tl.full([1], float("-inf"), dtype=tl.float32)
    l = tl.zeros([1], dtype=tl.float32)
    for s in range(0, num_splits):
        ls = tl.load(pl_base + s * stride_pl_s + tl.arange(0, 1))
        os = tl.load(po_base + s * stride_po_s + offs_d * stride_po_d)
        m_new = tl.maximum(m, ls)
        valid = m_new > float("-inf")
        alpha = tl.where(valid, tl.exp2(m - m_new), 0.0)
        beta = tl.where(valid, tl.exp2(ls - m_new), 0.0)
        acc = acc * alpha + beta * os
        l = l * alpha + beta
        m = m_new
    l_safe = tl.where(l > 0.0, l, 1.0)
    inv_l = 1.0 / l_safe
    out = tl.where(l > 0.0, acc * inv_l, 0.0)
    tl.store(
        Out_ptr + b * stride_out_b + h * stride_out_h + offs_d * stride_out_d,
        out.to(tl.bfloat16),
    )
    lse_val = tl.where(l > 0.0, m + tl.log2(l_safe), float("-inf"))
    tl.store(Lse_ptr + b * stride_lse_b + h * stride_lse_h + tl.arange(0, 1), lse_val)


def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    device = q_nope.device
    output = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)
    BLOCK_N = 32
    BLOCK_D = 128
    if batch_size >= 32:
        num_splits = 2
    else:
        max_splits = max(1, 96 // batch_size)
        token_cap = max(1, kv_indices.shape[0] // (batch_size * 16))
        num_splits = max(1, min(max_splits, token_cap))
    if num_splits == 1:
        grid = (batch_size,)
        _mla_paged_decode_kernel[grid](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            output, lse,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            sm_scale,
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
            NUM_HEADS=16,
            KPE_DIM=64,
            num_warps=8,
            num_stages=1,
        )
    else:
        partial_out = torch.empty(
            (batch_size, num_splits, num_qo_heads, head_dim_ckv),
            dtype=torch.float32, device=device,
        )
        partial_lse = torch.empty(
            (batch_size, num_splits, num_qo_heads),
            dtype=torch.float32, device=device,
        )
        grid = (batch_size * num_splits,)
        _mla_paged_decode_split_kernel[grid](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            partial_out, partial_lse,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            partial_out.stride(0), partial_out.stride(1), partial_out.stride(2), partial_out.stride(3),
            partial_lse.stride(0), partial_lse.stride(1), partial_lse.stride(2),
            sm_scale, num_splits,
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
            NUM_HEADS=16,
            KPE_DIM=64,
            num_warps=8,
            num_stages=1,
        )
        _mla_combine_kernel[(batch_size * num_qo_heads,)](
            partial_out, partial_lse, output, lse,
            num_splits,
            partial_out.stride(0), partial_out.stride(1), partial_out.stride(2), partial_out.stride(3),
            partial_lse.stride(0), partial_lse.stride(1), partial_lse.stride(2),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            NUM_HEADS=16,
            HEAD_DIM=512,
            num_warps=4,
        )
    return output, lse
