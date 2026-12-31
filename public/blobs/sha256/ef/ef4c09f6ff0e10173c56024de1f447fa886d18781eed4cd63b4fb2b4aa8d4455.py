import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _mla_paged_partial(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, idx_ptr,
    pout_ptr, plse_ptr, sm_scale,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_ip, stride_ix,
    stride_po_b, stride_po_s, stride_po_h, stride_po_d,
    stride_pl_b, stride_pl_s, stride_pl_h,
    H: tl.constexpr, DQ: tl.constexpr, DKP: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, NUM_SPLITS: tl.constexpr, LOG2E_C: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_b = tl.program_id(1)

    pid_b64 = pid_b.to(tl.int64)
    beg = tl.load(indptr_ptr + pid_b64 * stride_ip).to(tl.int64)
    end = tl.load(indptr_ptr + (pid_b64 + 1) * stride_ip).to(tl.int64)
    n = end - beg

    offs_h = tl.arange(0, H)
    offs_dk = tl.arange(0, DKP)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    qp = tl.load(
        q_pe_ptr + pid_b64 * stride_qp_b
        + offs_h[:, None] * stride_qp_h + offs_dk[None, :] * stride_qp_d
    )
    q_base = q_nope_ptr + pid_b64 * stride_qn_b + offs_h[:, None] * stride_qn_h
    qn0 = tl.load(q_base + (offs_k + 0 * BLOCK_K)[None, :] * stride_qn_d)
    qn1 = tl.load(q_base + (offs_k + 1 * BLOCK_K)[None, :] * stride_qn_d)
    qn2 = tl.load(q_base + (offs_k + 2 * BLOCK_K)[None, :] * stride_qn_d)
    qn3 = tl.load(q_base + (offs_k + 3 * BLOCK_K)[None, :] * stride_qn_d)

    m_i = tl.full((H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((H,), dtype=tl.float32)
    acc0 = tl.zeros((H, BLOCK_K), dtype=tl.float32)
    acc1 = tl.zeros((H, BLOCK_K), dtype=tl.float32)
    acc2 = tl.zeros((H, BLOCK_K), dtype=tl.float32)
    acc3 = tl.zeros((H, BLOCK_K), dtype=tl.float32)

    nblocks = (n + BLOCK_N - 1) // BLOCK_N
    chunk = (nblocks + NUM_SPLITS - 1) // NUM_SPLITS
    blk_start = pid_s.to(tl.int64) * chunk
    blk_end = tl.minimum(blk_start + chunk, nblocks)
    for blk in range(blk_start, blk_end):
        start_n = blk * BLOCK_N
        offs_nb = start_n + offs_n
        mask_n = offs_nb < n
        tok = tl.load(idx_ptr + (beg + offs_nb) * stride_ix, mask=mask_n, other=0)
        row_c = (tok.to(tl.int64) * stride_ckv_p).to(tl.int32)
        row_p = (tok.to(tl.int64) * stride_kpe_p).to(tl.int32)
        row_mask = mask_n[:, None]
        col_mask = mask_n[None, :]
        cbase = ckv_ptr + row_c[None, :]
        cbase_r = ckv_ptr + row_c[:, None]
        kp_t = tl.load(
            kpe_ptr + row_p[None, :] + offs_dk[:, None] * stride_kpe_d,
            mask=col_mask, other=0.0,
        )
        sc = tl.dot(qp, kp_t)
        kc0t = tl.load(cbase + offs_k[:, None] * stride_ckv_d, mask=col_mask, other=0.0)
        sc += tl.dot(qn0, kc0t)
        kc1t = tl.load(cbase + (offs_k + BLOCK_K)[:, None] * stride_ckv_d, mask=col_mask, other=0.0)
        sc += tl.dot(qn1, kc1t)
        kc2t = tl.load(cbase + (offs_k + 2 * BLOCK_K)[:, None] * stride_ckv_d, mask=col_mask, other=0.0)
        sc += tl.dot(qn2, kc2t)
        kc3t = tl.load(cbase + (offs_k + 3 * BLOCK_K)[:, None] * stride_ckv_d, mask=col_mask, other=0.0)
        sc += tl.dot(qn3, kc3t)
        sc = tl.where(col_mask, sc * (sm_scale * LOG2E_C), float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        p = tl.exp2(sc - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_hi = p.to(tl.bfloat16)
        p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
        pv0 = tl.load(cbase_r + offs_k[None, :] * stride_ckv_d, mask=row_mask, other=0.0)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_hi, pv0) + tl.dot(p_lo, pv0)
        pv1 = tl.load(cbase_r + (offs_k + BLOCK_K)[None, :] * stride_ckv_d, mask=row_mask, other=0.0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_hi, pv1) + tl.dot(p_lo, pv1)
        pv2 = tl.load(cbase_r + (offs_k + 2 * BLOCK_K)[None, :] * stride_ckv_d, mask=row_mask, other=0.0)
        acc2 = acc2 * alpha[:, None] + tl.dot(p_hi, pv2) + tl.dot(p_lo, pv2)
        pv3 = tl.load(cbase_r + (offs_k + 3 * BLOCK_K)[None, :] * stride_ckv_d, mask=row_mask, other=0.0)
        acc3 = acc3 * alpha[:, None] + tl.dot(p_hi, pv3) + tl.dot(p_lo, pv3)
        m_i = m_new

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    plse_v = m_i + tl.log2(l_safe)
    po_base = pout_ptr + pid_b * stride_po_b + pid_s * stride_po_s + offs_h[:, None] * stride_po_h
    tl.store(po_base + offs_k[None, :] * stride_po_d, acc0 / l_safe[:, None])
    tl.store(po_base + (offs_k + BLOCK_K)[None, :] * stride_po_d, acc1 / l_safe[:, None])
    tl.store(po_base + (offs_k + 2 * BLOCK_K)[None, :] * stride_po_d, acc2 / l_safe[:, None])
    tl.store(po_base + (offs_k + 3 * BLOCK_K)[None, :] * stride_po_d, acc3 / l_safe[:, None])
    tl.store(
        plse_ptr + pid_b * stride_pl_b + pid_s * stride_pl_s + offs_h * stride_pl_h,
        plse_v,
    )


@triton.jit
def _mla_paged_merge(
    pout_ptr, plse_ptr, out_ptr, lse_ptr,
    stride_po_b, stride_po_s, stride_po_h, stride_po_d,
    stride_pl_b, stride_pl_s, stride_pl_h,
    stride_ob, stride_oh, stride_od,
    stride_lb, stride_lh,
    H: tl.constexpr, DC: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_h = tl.arange(0, H)
    offs_d = pid_d * DC + tl.arange(0, DC)

    pl_base = plse_ptr + pid_b * stride_pl_b + offs_h * stride_pl_h
    m = tl.full((H,), float("-inf"), dtype=tl.float32)
    for s in range(NUM_SPLITS):
        m = tl.maximum(m, tl.load(pl_base + s * stride_pl_s))

    m_safe = tl.where(m == float("-inf"), 0.0, m)
    po_base = pout_ptr + pid_b * stride_po_b + offs_h[:, None] * stride_po_h + offs_d[None, :] * stride_po_d
    acc = tl.zeros((H, DC), dtype=tl.float32)
    lsum = tl.zeros((H,), dtype=tl.float32)
    for s in range(NUM_SPLITS):
        v = tl.load(pl_base + s * stride_pl_s)
        w = tl.exp2(v - m_safe)
        acc += w[:, None] * tl.load(po_base + s * stride_po_s)
        lsum += w

    l_safe = tl.where(lsum > 0.0, lsum, 1.0)
    out_val = (acc / l_safe[:, None]).to(tl.bfloat16)
    tl.store(
        out_ptr + pid_b * stride_ob + offs_h[:, None] * stride_oh + offs_d[None, :] * stride_od,
        out_val,
    )
    tl.store(
        lse_ptr + pid_b * stride_lb + offs_h * stride_lh,
        m + tl.log2(l_safe),
        mask=(pid_d == 0) & (offs_h < H),
    )


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]

    # Check constants
    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1

    # Check constraints
    assert kv_indptr.shape[0] == batch_size + 1

    if batch_size <= 4:
        num_splits = 32
    elif batch_size <= 16:
        num_splits = 16
    else:
        num_splits = 8
    BLOCK_N = 16
    BLOCK_K = 128
    assert head_dim_ckv == 4 * BLOCK_K

    device = q_nope.device
    H = num_qo_heads
    DQ = head_dim_ckv

    pout = torch.empty((batch_size, num_splits, H, DQ), dtype=torch.float32, device=device)
    plse = torch.empty((batch_size, num_splits, H), dtype=torch.float32, device=device)
    out = torch.empty((batch_size, H, DQ), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, H), dtype=torch.float32, device=device)

    _mla_paged_partial[(num_splits, batch_size)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        pout, plse, sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        kv_indptr.stride(0), kv_indices.stride(0),
        pout.stride(0), pout.stride(1), pout.stride(2), pout.stride(3),
        plse.stride(0), plse.stride(1), plse.stride(2),
        H=H, DQ=DQ, DKP=head_dim_kpe, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        NUM_SPLITS=num_splits, LOG2E_C=LOG2E,
        num_warps=8, num_stages=1,
    )
    D_SPLIT = 4
    _mla_paged_merge[(batch_size, D_SPLIT)](
        pout, plse, out, lse,
        pout.stride(0), pout.stride(1), pout.stride(2), pout.stride(3),
        plse.stride(0), plse.stride(1), plse.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        H=H, DC=DQ // D_SPLIT, NUM_SPLITS=num_splits,
        num_warps=8, num_stages=1,
    )
    return out, lse
