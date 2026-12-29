import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _mla_decode_single_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_ptr,
    kpe_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    out_ptr,
    lse_ptr,
    sm_scale_log2,
    stride_qn_b,
    stride_qn_h,
    stride_qp_b,
    stride_qp_h,
    stride_ckv_p,
    stride_kpe_p,
    stride_o_b,
    stride_o_h,
    stride_l_b,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)

    seq_start = tl.load(kv_indptr_ptr + b)
    seq_end = tl.load(kv_indptr_ptr + b + 1)
    kv_len = seq_end - seq_start

    offs_h = tl.arange(0, BLOCK_H)
    offs_128 = tl.arange(0, 128)
    offs_64 = tl.arange(0, 64)

    o_base = out_ptr + b.to(tl.int64) * stride_o_b + offs_h[:, None].to(tl.int64) * stride_o_h
    l_base = lse_ptr + b.to(tl.int64) * stride_l_b + offs_h

    if kv_len <= 0:
        z = tl.zeros([BLOCK_H, 128], dtype=tl.bfloat16)
        tl.store(o_base + offs_128[None, :], z)
        tl.store(o_base + 128 + offs_128[None, :], z)
        tl.store(o_base + 256 + offs_128[None, :], z)
        tl.store(o_base + 384 + offs_128[None, :], z)
        tl.store(l_base, tl.full([BLOCK_H], float("-inf"), dtype=tl.float32))
        return

    qn_base = q_nope_ptr + b.to(tl.int64) * stride_qn_b + offs_h[:, None].to(tl.int64) * stride_qn_h
    qp_base = q_pe_ptr + b.to(tl.int64) * stride_qp_b + offs_h[:, None].to(tl.int64) * stride_qp_h

    q0 = tl.load(qn_base + offs_128[None, :])
    q1 = tl.load(qn_base + 128 + offs_128[None, :])
    q2 = tl.load(qn_base + 256 + offs_128[None, :])
    q3 = tl.load(qn_base + 384 + offs_128[None, :])
    qp = tl.load(qp_base + offs_64[None, :])

    acc0 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)

    offs_n_base = tl.arange(0, BLOCK_N)
    scale_l2 = sm_scale_log2

    for n_start in range(0, kv_len, BLOCK_N):
        n_offs = n_start + offs_n_base
        n_mask = n_offs < kv_len

        page_idx = tl.load(kv_indices_ptr + seq_start + n_offs, mask=n_mask, other=0).to(tl.int64)
        ckv_row = ckv_ptr + page_idx[:, None] * stride_ckv_p
        kpe_row = kpe_ptr + page_idx[:, None] * stride_kpe_p

        kc0 = tl.load(ckv_row + offs_128[None, :], mask=n_mask[:, None], other=0.0)
        kc1 = tl.load(ckv_row + 128 + offs_128[None, :], mask=n_mask[:, None], other=0.0)
        kc2 = tl.load(ckv_row + 256 + offs_128[None, :], mask=n_mask[:, None], other=0.0)
        kc3 = tl.load(ckv_row + 384 + offs_128[None, :], mask=n_mask[:, None], other=0.0)
        kp = tl.load(kpe_row + offs_64[None, :], mask=n_mask[:, None], other=0.0)

        qk = tl.dot(q0, tl.trans(kc0))
        qk = tl.dot(q1, tl.trans(kc1), qk)
        qk = tl.dot(q2, tl.trans(kc2), qk)
        qk = tl.dot(q3, tl.trans(kc3), qk)
        qk = tl.dot(qp, tl.trans(kp), qk)

        qk = qk * scale_l2
        qk = tl.where(n_mask[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        p_hi = p.to(tl.bfloat16)
        p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)

        acc0 = acc0 * alpha[:, None]
        acc0 = tl.dot(p_hi, kc0, acc0)
        acc0 = tl.dot(p_lo, kc0, acc0)

        acc1 = acc1 * alpha[:, None]
        acc1 = tl.dot(p_hi, kc1, acc1)
        acc1 = tl.dot(p_lo, kc1, acc1)

        acc2 = acc2 * alpha[:, None]
        acc2 = tl.dot(p_hi, kc2, acc2)
        acc2 = tl.dot(p_lo, kc2, acc2)

        acc3 = acc3 * alpha[:, None]
        acc3 = tl.dot(p_hi, kc3, acc3)
        acc3 = tl.dot(p_lo, kc3, acc3)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse_val = tl.where(l_i > 0.0, m_i + tl.log2(l_i), float("-inf"))

    tl.store(l_base, lse_val)
    tl.store(o_base + offs_128[None, :], (acc0 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(o_base + 128 + offs_128[None, :], (acc1 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(o_base + 256 + offs_128[None, :], (acc2 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(o_base + 384 + offs_128[None, :], (acc3 * inv_l[:, None]).to(tl.bfloat16))


@triton.jit
def _mla_decode_split_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_ptr,
    kpe_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    sm_scale_log2,
    stride_qn_b,
    stride_qn_h,
    stride_qp_b,
    stride_qp_h,
    stride_ckv_p,
    stride_kpe_p,
    stride_po_b,
    stride_po_s,
    stride_po_h,
    stride_pl_b,
    stride_pl_s,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)

    seq_start = tl.load(kv_indptr_ptr + b)
    seq_end = tl.load(kv_indptr_ptr + b + 1)
    kv_len = seq_end - seq_start

    offs_h = tl.arange(0, BLOCK_H)
    pl_base = partial_lse_ptr + b.to(tl.int64) * stride_pl_b + s.to(tl.int64) * stride_pl_s

    if kv_len <= 0:
        tl.store(pl_base + offs_h, tl.full([BLOCK_H], float("-inf"), dtype=tl.float32))
        return

    num_blocks = tl.cdiv(kv_len, BLOCK_N)
    blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    split_start = s * blocks_per_split * BLOCK_N
    if split_start >= kv_len:
        tl.store(pl_base + offs_h, tl.full([BLOCK_H], float("-inf"), dtype=tl.float32))
        return

    split_end = tl.minimum(split_start + blocks_per_split * BLOCK_N, kv_len)

    offs_128 = tl.arange(0, 128)
    offs_64 = tl.arange(0, 64)

    qn_base = q_nope_ptr + b.to(tl.int64) * stride_qn_b + offs_h[:, None].to(tl.int64) * stride_qn_h
    qp_base = q_pe_ptr + b.to(tl.int64) * stride_qp_b + offs_h[:, None].to(tl.int64) * stride_qp_h

    q0 = tl.load(qn_base + offs_128[None, :])
    q1 = tl.load(qn_base + 128 + offs_128[None, :])
    q2 = tl.load(qn_base + 256 + offs_128[None, :])
    q3 = tl.load(qn_base + 384 + offs_128[None, :])
    qp = tl.load(qp_base + offs_64[None, :])

    acc0 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)

    offs_n_base = tl.arange(0, BLOCK_N)
    scale_l2 = sm_scale_log2

    for n_start in range(split_start, split_end, BLOCK_N):
        n_offs = n_start + offs_n_base
        n_mask = n_offs < split_end

        page_idx = tl.load(kv_indices_ptr + seq_start + n_offs, mask=n_mask, other=0).to(tl.int64)
        ckv_row = ckv_ptr + page_idx[:, None] * stride_ckv_p
        kpe_row = kpe_ptr + page_idx[:, None] * stride_kpe_p

        kc0 = tl.load(ckv_row + offs_128[None, :], mask=n_mask[:, None], other=0.0)
        kc1 = tl.load(ckv_row + 128 + offs_128[None, :], mask=n_mask[:, None], other=0.0)
        kc2 = tl.load(ckv_row + 256 + offs_128[None, :], mask=n_mask[:, None], other=0.0)
        kc3 = tl.load(ckv_row + 384 + offs_128[None, :], mask=n_mask[:, None], other=0.0)
        kp = tl.load(kpe_row + offs_64[None, :], mask=n_mask[:, None], other=0.0)

        qk = tl.dot(q0, tl.trans(kc0))
        qk = tl.dot(q1, tl.trans(kc1), qk)
        qk = tl.dot(q2, tl.trans(kc2), qk)
        qk = tl.dot(q3, tl.trans(kc3), qk)
        qk = tl.dot(qp, tl.trans(kp), qk)

        qk = qk * scale_l2
        qk = tl.where(n_mask[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        p_hi = p.to(tl.bfloat16)
        p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)

        acc0 = acc0 * alpha[:, None]
        acc0 = tl.dot(p_hi, kc0, acc0)
        acc0 = tl.dot(p_lo, kc0, acc0)

        acc1 = acc1 * alpha[:, None]
        acc1 = tl.dot(p_hi, kc1, acc1)
        acc1 = tl.dot(p_lo, kc1, acc1)

        acc2 = acc2 * alpha[:, None]
        acc2 = tl.dot(p_hi, kc2, acc2)
        acc2 = tl.dot(p_lo, kc2, acc2)

        acc3 = acc3 * alpha[:, None]
        acc3 = tl.dot(p_hi, kc3, acc3)
        acc3 = tl.dot(p_lo, kc3, acc3)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse_val = tl.where(l_i > 0.0, m_i + tl.log2(l_i), float("-inf"))

    tl.store(pl_base + offs_h, lse_val)

    po_base = (
        partial_out_ptr
        + b.to(tl.int64) * stride_po_b
        + s.to(tl.int64) * stride_po_s
        + offs_h[:, None].to(tl.int64) * stride_po_h
    )
    tl.store(po_base + offs_128[None, :], (acc0 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(po_base + 128 + offs_128[None, :], (acc1 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(po_base + 256 + offs_128[None, :], (acc2 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(po_base + 384 + offs_128[None, :], (acc3 * inv_l[:, None]).to(tl.bfloat16))


@triton.jit
def _mla_decode_combine_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    out_ptr,
    lse_ptr,
    stride_po_b,
    stride_po_s,
    stride_po_h,
    stride_pl_b,
    stride_pl_s,
    stride_o_b,
    stride_o_h,
    stride_l_b,
    NUM_SPLITS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)

    offs_d = tl.arange(0, BLOCK_D)
    pl_base = partial_lse_ptr + b.to(tl.int64) * stride_pl_b + h.to(tl.int64)

    m_global = float("-inf")
    for s in range(NUM_SPLITS):
        lse_s = tl.load(pl_base + s.to(tl.int64) * stride_pl_s)
        m_global = tl.maximum(m_global, lse_s)

    o_base = out_ptr + b.to(tl.int64) * stride_o_b + h.to(tl.int64) * stride_o_h
    l_base = lse_ptr + b.to(tl.int64) * stride_l_b + h.to(tl.int64)

    if m_global == float("-inf"):
        tl.store(o_base + offs_d, tl.zeros([BLOCK_D], dtype=tl.bfloat16))
        tl.store(l_base, float("-inf"))
        return

    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    denom = 0.0
    po_bh = partial_out_ptr + b.to(tl.int64) * stride_po_b + h.to(tl.int64) * stride_po_h

    for s in range(NUM_SPLITS):
        lse_s = tl.load(pl_base + s.to(tl.int64) * stride_pl_s)
        if lse_s > float("-inf"):
            w = tl.exp2(lse_s - m_global)
            val = tl.load(po_bh + s.to(tl.int64) * stride_po_s + offs_d).to(tl.float32)
            acc += val * w
            denom += w

    inv_denom = 1.0 / denom
    final_lse = m_global + tl.log2(denom)

    tl.store(o_base + offs_d, (acc * inv_denom).to(tl.bfloat16))
    tl.store(l_base, final_lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    device = q_nope.device
    total_tokens = kv_indices.shape[0]

    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv),
        dtype=torch.bfloat16,
        device=device,
    )
    lse = torch.empty(
        (batch_size, num_qo_heads),
        dtype=torch.float32,
        device=device,
    )

    if total_tokens == 0:
        output.zero_()
        lse.fill_(float("-inf"))
        return output, lse

    sm_scale_log2 = float(sm_scale) * 1.4426950408889634

    if batch_size == 1 and total_tokens <= 256:
        _mla_decode_single_kernel[(batch_size,)](
            q_nope,
            q_pe,
            ckv_cache,
            kpe_cache,
            kv_indptr,
            kv_indices,
            output,
            lse,
            sm_scale_log2,
            q_nope.stride(0),
            q_nope.stride(1),
            q_pe.stride(0),
            q_pe.stride(1),
            ckv_cache.stride(0),
            kpe_cache.stride(0),
            output.stride(0),
            output.stride(1),
            lse.stride(0),
            BLOCK_N=16,
            BLOCK_H=16,
            num_warps=4,
            num_stages=2,
        )
        return output, lse

    if batch_size <= 2:
        num_splits = 32
    elif batch_size <= 16:
        num_splits = 16 if total_tokens <= 4096 else 8
    else:
        num_splits = 8

    partial_out = torch.empty(
        (batch_size, num_splits, num_qo_heads, head_dim_ckv),
        dtype=torch.bfloat16,
        device=device,
    )
    partial_lse = torch.empty(
        (batch_size, num_splits, num_qo_heads),
        dtype=torch.float32,
        device=device,
    )

    _mla_decode_split_kernel[(batch_size, num_splits)](
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        kv_indptr,
        kv_indices,
        partial_out,
        partial_lse,
        sm_scale_log2,
        q_nope.stride(0),
        q_nope.stride(1),
        q_pe.stride(0),
        q_pe.stride(1),
        ckv_cache.stride(0),
        kpe_cache.stride(0),
        partial_out.stride(0),
        partial_out.stride(1),
        partial_out.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        NUM_SPLITS=num_splits,
        BLOCK_N=32,
        BLOCK_H=16,
        num_warps=8,
        num_stages=2,
    )

    _mla_decode_combine_kernel[(batch_size, num_qo_heads)](
        partial_out,
        partial_lse,
        output,
        lse,
        partial_out.stride(0),
        partial_out.stride(1),
        partial_out.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        output.stride(0),
        output.stride(1),
        lse.stride(0),
        NUM_SPLITS=num_splits,
        BLOCK_D=512,
        num_warps=4,
    )

    return output, lse
