import math
import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _mla_decode_stage1_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_cache_ptr,
    kpe_cache_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    part_out_ptr,
    part_lse_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_indptr,
    stride_indices,
    stride_po_b, stride_po_s, stride_po_h, stride_po_d,
    stride_pl_b, stride_pl_s, stride_pl_h,
    sm_scale_log2,
    NUM_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM_CKV: tl.constexpr,
    HEAD_DIM_KPE: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)

    kv_start = tl.load(kv_indptr_ptr + b * stride_indptr).to(tl.int64)
    kv_end = tl.load(kv_indptr_ptr + (b + 1) * stride_indptr).to(tl.int64)
    kv_len = kv_end - kv_start

    h_offs = tl.arange(0, BLOCK_H)
    d_ckv = tl.arange(0, HEAD_DIM_CKV)
    d_kpe = tl.arange(0, HEAD_DIM_KPE)

    if kv_len <= 0:
        if DIRECT_OUT:
            po_base = part_out_ptr + b.to(tl.int64) * stride_po_b
            tl.store(
                po_base + h_offs[:, None].to(tl.int64) * stride_po_h + d_ckv[None, :].to(tl.int64) * stride_po_d,
                tl.zeros((BLOCK_H, HEAD_DIM_CKV), dtype=part_out_ptr.dtype.element_ty),
            )
        pl_base = part_lse_ptr + b.to(tl.int64) * stride_pl_b + s.to(tl.int64) * stride_pl_s
        tl.store(pl_base + h_offs.to(tl.int64) * stride_pl_h, tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32))
        return

    if NUM_SPLITS == 1:
        s_start = kv_start
        s_end = kv_end
    else:
        split_len = (kv_len + NUM_SPLITS - 1) // NUM_SPLITS
        s_start = kv_start + s.to(tl.int64) * split_len
        s_end = tl.minimum(s_start + split_len, kv_end)
        if s_start >= s_end:
            pl_base = part_lse_ptr + b.to(tl.int64) * stride_pl_b + s.to(tl.int64) * stride_pl_s
            tl.store(pl_base + h_offs.to(tl.int64) * stride_pl_h, tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32))
            return

    qn_base = q_nope_ptr + b.to(tl.int64) * stride_qn_b
    qp_base = q_pe_ptr + b.to(tl.int64) * stride_qp_b

    qn = tl.load(qn_base + h_offs[:, None].to(tl.int64) * stride_qn_h + d_ckv[None, :].to(tl.int64) * stride_qn_d)
    qp = tl.load(qp_base + h_offs[:, None].to(tl.int64) * stride_qp_h + d_kpe[None, :].to(tl.int64) * stride_qp_d)

    m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, HEAD_DIM_CKV), dtype=tl.float32)

    n_idx_base = tl.arange(0, BLOCK_N)
    for start_n in range(s_start, s_end, BLOCK_N):
        n_offs = start_n + n_idx_base
        n_mask = n_offs < s_end
        page_idx = tl.load(kv_indices_ptr + n_offs * stride_indices, mask=n_mask, other=0).to(tl.int64)

        kc = tl.load(
            ckv_cache_ptr + page_idx[:, None] * stride_ckv_p + d_ckv[None, :].to(tl.int64) * stride_ckv_d,
            mask=n_mask[:, None],
            other=0.0,
        )
        kp = tl.load(
            kpe_cache_ptr + page_idx[:, None] * stride_kpe_p + d_kpe[None, :].to(tl.int64) * stride_kpe_d,
            mask=n_mask[:, None],
            other=0.0,
        )

        qk = tl.dot(qn, tl.trans(kc), out_dtype=tl.float32)
        qk = tl.dot(qp, tl.trans(kp), acc=qk, out_dtype=tl.float32)
        qk = qk * sm_scale_log2
        qk = tl.where(n_mask[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), kc, acc=acc, out_dtype=tl.float32)
        m_i = m_new

    inv_l = 1.0 / l_i
    out_tile = acc * inv_l[:, None]
    lse_tile = m_i + tl.log2(l_i)

    po_base = part_out_ptr + b.to(tl.int64) * stride_po_b + s.to(tl.int64) * stride_po_s
    tl.store(
        po_base + h_offs[:, None].to(tl.int64) * stride_po_h + d_ckv[None, :].to(tl.int64) * stride_po_d,
        out_tile.to(part_out_ptr.dtype.element_ty),
        cache_modifier=".cs",
    )
    pl_base = part_lse_ptr + b.to(tl.int64) * stride_pl_b + s.to(tl.int64) * stride_pl_s
    tl.store(pl_base + h_offs.to(tl.int64) * stride_pl_h, lse_tile, cache_modifier=".cs")


@triton.jit
def _mla_decode_stage2_kernel(
    part_out_ptr,
    part_lse_ptr,
    out_ptr,
    lse_ptr,
    stride_po_b, stride_po_s, stride_po_h, stride_po_d,
    stride_pl_b, stride_pl_s, stride_pl_h,
    stride_o_b, stride_o_h, stride_o_d,
    stride_l_b, stride_l_h,
    NUM_SPLITS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    d_tile = tl.program_id(2)

    d_offs = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    pl_base = part_lse_ptr + b.to(tl.int64) * stride_pl_b + h.to(tl.int64) * stride_pl_h
    po_base = part_out_ptr + b.to(tl.int64) * stride_po_b + h.to(tl.int64) * stride_po_h

    m_global = -float("inf")
    for s in range(NUM_SPLITS):
        s_lse = tl.load(pl_base + s * stride_pl_s)
        m_global = tl.maximum(m_global, s_lse)

    o_base = out_ptr + b.to(tl.int64) * stride_o_b + h.to(tl.int64) * stride_o_h
    if m_global == -float("inf"):
        tl.store(o_base + d_offs.to(tl.int64) * stride_o_d, tl.zeros((BLOCK_D,), dtype=tl.bfloat16))
        if d_tile == 0:
            tl.store(lse_ptr + b.to(tl.int64) * stride_l_b + h.to(tl.int64) * stride_l_h, -float("inf"))
        return

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    sum_w = 0.0
    for s in range(NUM_SPLITS):
        s_lse = tl.load(pl_base + s * stride_pl_s)
        valid = s_lse > -float("inf")
        w = tl.where(valid, tl.exp2(s_lse - m_global), 0.0)
        po = tl.load(
            po_base + s * stride_po_s + d_offs.to(tl.int64) * stride_po_d,
            mask=valid,
            other=0.0,
        )
        acc += w * po
        sum_w += w

    out_val = acc / sum_w
    tl.store(
        o_base + d_offs.to(tl.int64) * stride_o_d,
        out_val.to(tl.bfloat16),
        cache_modifier=".cs",
    )
    if d_tile == 0:
        lse_val = m_global + tl.log2(sum_w)
        tl.store(lse_ptr + b.to(tl.int64) * stride_l_b + h.to(tl.int64) * stride_l_h, lse_val)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    num_kv_indices = kv_indices.shape[0]
    device = q_nope.device

    sm_scale_log2 = float(sm_scale) * 1.4426950408889634

    avg_len = num_kv_indices / batch_size if batch_size > 0 else 0
    if batch_size == 0 or num_kv_indices == 0:
        output = torch.zeros((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
        lse = torch.full((batch_size, num_qo_heads), -float("inf"), dtype=torch.float32, device=device)
        return output, lse

    # Heuristic for Split-KV count based purely on tensor shapes (zero sync)
    if avg_len <= 64 and batch_size >= 16:
        num_splits = 1
    elif avg_len <= 64 and batch_size == 1:
        num_splits = 1
    elif batch_size <= 2:
        num_splits = 32 if avg_len >= 512 else 16
    elif batch_size <= 16:
        num_splits = 16 if avg_len >= 256 else 16
    else:
        num_splits = 8

    output = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    ckv_s0 = ckv_cache.stride(0)
    ckv_s2 = ckv_cache.stride(2)
    kpe_s0 = kpe_cache.stride(0)
    kpe_s2 = kpe_cache.stride(2)

    if num_splits == 1:
        _mla_decode_stage1_kernel[(batch_size, 1)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            output, lse,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_s0, ckv_s2,
            kpe_s0, kpe_s2,
            kv_indptr.stride(0), kv_indices.stride(0),
            output.stride(0), 0, output.stride(1), output.stride(2),
            lse.stride(0), 0, lse.stride(1),
            sm_scale_log2,
            NUM_SPLITS=1,
            BLOCK_H=16,
            BLOCK_N=16,
            HEAD_DIM_CKV=512,
            HEAD_DIM_KPE=64,
            DIRECT_OUT=True,
            num_warps=4,
            num_stages=2,
        )
        return output, lse

    part_out = torch.empty((batch_size, num_splits, num_qo_heads, head_dim_ckv), dtype=torch.float32, device=device)
    part_lse = torch.empty((batch_size, num_splits, num_qo_heads), dtype=torch.float32, device=device)

    _mla_decode_stage1_kernel[(batch_size, num_splits)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        part_out, part_lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_s0, ckv_s2,
        kpe_s0, kpe_s2,
        kv_indptr.stride(0), kv_indices.stride(0),
        part_out.stride(0), part_out.stride(1), part_out.stride(2), part_out.stride(3),
        part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
        sm_scale_log2,
        NUM_SPLITS=num_splits,
        BLOCK_H=16,
        BLOCK_N=16,
        HEAD_DIM_CKV=512,
        HEAD_DIM_KPE=64,
        DIRECT_OUT=False,
        num_warps=4,
        num_stages=2,
    )

    BLOCK_D = 128
    _mla_decode_stage2_kernel[(batch_size, num_qo_heads, head_dim_ckv // BLOCK_D)](
        part_out, part_lse, output, lse,
        part_out.stride(0), part_out.stride(1), part_out.stride(2), part_out.stride(3),
        part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        NUM_SPLITS=num_splits,
        BLOCK_D=BLOCK_D,
        num_warps=4,
        num_stages=1,
    )
    return output, lse
