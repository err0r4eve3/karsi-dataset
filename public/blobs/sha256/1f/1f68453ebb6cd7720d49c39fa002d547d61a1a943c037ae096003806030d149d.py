import math
import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _mla_decode_stage1_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_ptr,
    kpe_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    out_ptr,
    lse_ptr,
    sm_scale,
    stride_qn_b,
    stride_qn_h,
    stride_qp_b,
    stride_qp_h,
    stride_ckv_n,
    stride_kpe_n,
    stride_o_b,
    stride_o_s,
    stride_o_h,
    stride_lse_b,
    stride_lse_s,
    NUM_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_CKV_CHUNK: tl.constexpr,
    D_KPE: tl.constexpr,
):
    bid = tl.program_id(0)
    sid = tl.program_id(1)

    seq_start = tl.load(kv_indptr_ptr + bid)
    seq_end = tl.load(kv_indptr_ptr + bid + 1)
    seq_len = seq_end - seq_start

    offs_h = tl.arange(0, BLOCK_H)
    offs_c = tl.arange(0, D_CKV_CHUNK)
    offs_p = tl.arange(0, D_KPE)

    if seq_len <= 0:
        lse_off = bid.to(tl.int64) * stride_lse_b + sid.to(tl.int64) * stride_lse_s + offs_h
        tl.store(lse_ptr + lse_off, tl.full([BLOCK_H], float("-inf"), dtype=tl.float32))
        if sid == 0:
            z = tl.zeros([BLOCK_H, D_CKV_CHUNK], dtype=out_ptr.dtype.element_ty)
            o_base = (
                out_ptr
                + bid.to(tl.int64) * stride_o_b
                + sid.to(tl.int64) * stride_o_s
                + offs_h[:, None].to(tl.int64) * stride_o_h
            )
            tl.store(o_base + (0 * D_CKV_CHUNK + offs_c)[None, :], z)
            tl.store(o_base + (1 * D_CKV_CHUNK + offs_c)[None, :], z)
            tl.store(o_base + (2 * D_CKV_CHUNK + offs_c)[None, :], z)
            tl.store(o_base + (3 * D_CKV_CHUNK + offs_c)[None, :], z)
        return

    num_blocks = tl.cdiv(seq_len, BLOCK_N)
    blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    split_start = sid * blocks_per_split * BLOCK_N
    split_end = tl.minimum(seq_len, split_start + blocks_per_split * BLOCK_N)

    if split_start >= seq_len:
        lse_off = bid.to(tl.int64) * stride_lse_b + sid.to(tl.int64) * stride_lse_s + offs_h
        tl.store(lse_ptr + lse_off, tl.full([BLOCK_H], float("-inf"), dtype=tl.float32))
        return

    qn_base = q_nope_ptr + bid.to(tl.int64) * stride_qn_b + offs_h[:, None].to(tl.int64) * stride_qn_h
    q0 = tl.load(qn_base + (0 * D_CKV_CHUNK + offs_c)[None, :])
    q1 = tl.load(qn_base + (1 * D_CKV_CHUNK + offs_c)[None, :])
    q2 = tl.load(qn_base + (2 * D_CKV_CHUNK + offs_c)[None, :])
    q3 = tl.load(qn_base + (3 * D_CKV_CHUNK + offs_c)[None, :])

    qp_base = q_pe_ptr + bid.to(tl.int64) * stride_qp_b + offs_h[:, None].to(tl.int64) * stride_qp_h
    qp = tl.load(qp_base + offs_p[None, :])

    qk_scale = sm_scale * LOG2E

    acc0 = tl.zeros([BLOCK_H, D_CKV_CHUNK], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, D_CKV_CHUNK], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_H, D_CKV_CHUNK], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_H, D_CKV_CHUNK], dtype=tl.float32)
    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    full_end = split_start + ((split_end - split_start) // BLOCK_N) * BLOCK_N

    for start_n in range(split_start, full_end, BLOCK_N):
        tok_idx = tl.load(kv_indices_ptr + seq_start + start_n + offs_n).to(tl.int64)

        ckv_row_ptrs = ckv_ptr + tok_idx[:, None] * stride_ckv_n
        kpe_row_ptrs = kpe_ptr + tok_idx[:, None] * stride_kpe_n

        k0 = tl.load(ckv_row_ptrs + (0 * D_CKV_CHUNK + offs_c)[None, :], cache_modifier=".cg")
        k1 = tl.load(ckv_row_ptrs + (1 * D_CKV_CHUNK + offs_c)[None, :], cache_modifier=".cg")
        k2 = tl.load(ckv_row_ptrs + (2 * D_CKV_CHUNK + offs_c)[None, :], cache_modifier=".cg")
        k3 = tl.load(ckv_row_ptrs + (3 * D_CKV_CHUNK + offs_c)[None, :], cache_modifier=".cg")
        kp = tl.load(kpe_row_ptrs + offs_p[None, :], cache_modifier=".cg")

        qk = tl.dot(q0, tl.trans(k0))
        qk = tl.dot(q1, tl.trans(k1), qk)
        qk = tl.dot(q2, tl.trans(k2), qk)
        qk = tl.dot(q3, tl.trans(k3), qk)
        qk = tl.dot(qp, tl.trans(kp), qk)
        qk = qk * qk_scale

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        p_hi = p.to(tl.bfloat16)
        p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)

        acc0 = acc0 * alpha[:, None]
        acc0 = tl.dot(p_hi, k0, acc0)
        acc0 = tl.dot(p_lo, k0, acc0)

        acc1 = acc1 * alpha[:, None]
        acc1 = tl.dot(p_hi, k1, acc1)
        acc1 = tl.dot(p_lo, k1, acc1)

        acc2 = acc2 * alpha[:, None]
        acc2 = tl.dot(p_hi, k2, acc2)
        acc2 = tl.dot(p_lo, k2, acc2)

        acc3 = acc3 * alpha[:, None]
        acc3 = tl.dot(p_hi, k3, acc3)
        acc3 = tl.dot(p_lo, k3, acc3)

        m_i = m_new

    if full_end < split_end:
        cur_offs = full_end + offs_n
        mask_n = cur_offs < split_end
        tok_idx = tl.load(kv_indices_ptr + seq_start + cur_offs, mask=mask_n, other=0).to(tl.int64)

        ckv_row_ptrs = ckv_ptr + tok_idx[:, None] * stride_ckv_n
        kpe_row_ptrs = kpe_ptr + tok_idx[:, None] * stride_kpe_n

        k0 = tl.load(ckv_row_ptrs + (0 * D_CKV_CHUNK + offs_c)[None, :], mask=mask_n[:, None], other=0.0, cache_modifier=".cg")
        k1 = tl.load(ckv_row_ptrs + (1 * D_CKV_CHUNK + offs_c)[None, :], mask=mask_n[:, None], other=0.0, cache_modifier=".cg")
        k2 = tl.load(ckv_row_ptrs + (2 * D_CKV_CHUNK + offs_c)[None, :], mask=mask_n[:, None], other=0.0, cache_modifier=".cg")
        k3 = tl.load(ckv_row_ptrs + (3 * D_CKV_CHUNK + offs_c)[None, :], mask=mask_n[:, None], other=0.0, cache_modifier=".cg")
        kp = tl.load(kpe_row_ptrs + offs_p[None, :], mask=mask_n[:, None], other=0.0, cache_modifier=".cg")

        qk = tl.dot(q0, tl.trans(k0))
        qk = tl.dot(q1, tl.trans(k1), qk)
        qk = tl.dot(q2, tl.trans(k2), qk)
        qk = tl.dot(q3, tl.trans(k3), qk)
        qk = tl.dot(qp, tl.trans(kp), qk)
        qk = qk * qk_scale
        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        p_hi = p.to(tl.bfloat16)
        p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)

        acc0 = acc0 * alpha[:, None]
        acc0 = tl.dot(p_hi, k0, acc0)
        acc0 = tl.dot(p_lo, k0, acc0)

        acc1 = acc1 * alpha[:, None]
        acc1 = tl.dot(p_hi, k1, acc1)
        acc1 = tl.dot(p_lo, k1, acc1)

        acc2 = acc2 * alpha[:, None]
        acc2 = tl.dot(p_hi, k2, acc2)
        acc2 = tl.dot(p_lo, k2, acc2)

        acc3 = acc3 * alpha[:, None]
        acc3 = tl.dot(p_hi, k3, acc3)
        acc3 = tl.dot(p_lo, k3, acc3)

        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    acc0 = acc0 * inv_l[:, None]
    acc1 = acc1 * inv_l[:, None]
    acc2 = acc2 * inv_l[:, None]
    acc3 = acc3 * inv_l[:, None]
    lse_val = tl.where(l_i > 0.0, m_i + tl.log2(l_i), float("-inf"))

    o_base = (
        out_ptr
        + bid.to(tl.int64) * stride_o_b
        + sid.to(tl.int64) * stride_o_s
        + offs_h[:, None].to(tl.int64) * stride_o_h
    )
    tl.store(o_base + (0 * D_CKV_CHUNK + offs_c)[None, :], acc0.to(out_ptr.dtype.element_ty), cache_modifier=".cs")
    tl.store(o_base + (1 * D_CKV_CHUNK + offs_c)[None, :], acc1.to(out_ptr.dtype.element_ty), cache_modifier=".cs")
    tl.store(o_base + (2 * D_CKV_CHUNK + offs_c)[None, :], acc2.to(out_ptr.dtype.element_ty), cache_modifier=".cs")
    tl.store(o_base + (3 * D_CKV_CHUNK + offs_c)[None, :], acc3.to(out_ptr.dtype.element_ty), cache_modifier=".cs")

    lse_off = bid.to(tl.int64) * stride_lse_b + sid.to(tl.int64) * stride_lse_s + offs_h
    tl.store(lse_ptr + lse_off, lse_val)


@triton.jit
def _mla_decode_combine_kernel(
    mid_out_ptr,
    mid_lse_ptr,
    out_ptr,
    lse_ptr,
    stride_mo_b,
    stride_mo_s,
    stride_mo_h,
    stride_ml_b,
    stride_ml_s,
    stride_o_b,
    stride_o_h,
    stride_lse_b,
    NUM_SPLITS: tl.constexpr,
    D_CKV: tl.constexpr,
):
    bid = tl.program_id(0)
    hid = tl.program_id(1)

    offs_c = tl.arange(0, D_CKV)
    ml_base = mid_lse_ptr + bid.to(tl.int64) * stride_ml_b + hid
    mo_base = mid_out_ptr + bid.to(tl.int64) * stride_mo_b + hid.to(tl.int64) * stride_mo_h + offs_c

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([D_CKV], dtype=tl.float32)

    for s in range(NUM_SPLITS):
        lse_s = tl.load(ml_base + s * stride_ml_s)
        valid = lse_s > float("-inf")
        if valid:
            o_s = tl.load(mo_base + s * stride_mo_s).to(tl.float32)
            m_new = tl.maximum(m_i, lse_s)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            beta = tl.exp2(lse_s - m_new)
            acc = acc * alpha + o_s * beta
            l_i = l_i * alpha + beta
            m_i = m_new

    if l_i > 0.0:
        acc = acc / l_i
        final_lse = m_i + tl.log2(l_i)
    else:
        acc = tl.zeros([D_CKV], dtype=tl.float32)
        final_lse = float("-inf")

    o_off = bid.to(tl.int64) * stride_o_b + hid.to(tl.int64) * stride_o_h + offs_c
    tl.store(out_ptr + o_off, acc.to(tl.bfloat16))
    tl.store(lse_ptr + bid.to(tl.int64) * stride_lse_b + hid, final_lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    num_kv_indices = kv_indices.shape[0]
    device = q_nope.device

    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty(
        (batch_size, num_qo_heads), dtype=torch.float32, device=device
    )

    if batch_size == 0:
        return output, lse

    avg_len = num_kv_indices // max(batch_size, 1)
    if avg_len <= 32:
        num_splits = 1
    elif batch_size <= 2:
        num_splits = 32 if avg_len >= 512 else 16
    elif batch_size <= 16:
        num_splits = 16
    else:
        num_splits = 8

    BLOCK_H = 16
    BLOCK_N = 16
    D_CKV_CHUNK = 128
    D_KPE = 64

    if num_splits == 1:
        _mla_decode_stage1_kernel[(batch_size, 1)](
            q_nope,
            q_pe,
            ckv_cache,
            kpe_cache,
            kv_indptr,
            kv_indices,
            output,
            lse,
            float(sm_scale),
            q_nope.stride(0),
            q_nope.stride(1),
            q_pe.stride(0),
            q_pe.stride(1),
            ckv_cache.stride(0),
            kpe_cache.stride(0),
            output.stride(0),
            0,
            output.stride(1),
            lse.stride(0),
            0,
            NUM_SPLITS=1,
            BLOCK_H=BLOCK_H,
            BLOCK_N=BLOCK_N,
            D_CKV_CHUNK=D_CKV_CHUNK,
            D_KPE=D_KPE,
            num_warps=4,
            num_stages=2,
        )
    else:
        mid_out = torch.empty(
            (batch_size, num_splits, num_qo_heads, head_dim_ckv),
            dtype=torch.float16,
            device=device,
        )
        mid_lse = torch.empty(
            (batch_size, num_splits, num_qo_heads),
            dtype=torch.float32,
            device=device,
        )
        _mla_decode_stage1_kernel[(batch_size, num_splits)](
            q_nope,
            q_pe,
            ckv_cache,
            kpe_cache,
            kv_indptr,
            kv_indices,
            mid_out,
            mid_lse,
            float(sm_scale),
            q_nope.stride(0),
            q_nope.stride(1),
            q_pe.stride(0),
            q_pe.stride(1),
            ckv_cache.stride(0),
            kpe_cache.stride(0),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            NUM_SPLITS=num_splits,
            BLOCK_H=BLOCK_H,
            BLOCK_N=BLOCK_N,
            D_CKV_CHUNK=D_CKV_CHUNK,
            D_KPE=D_KPE,
            num_warps=4,
            num_stages=2,
        )
        _mla_decode_combine_kernel[(batch_size, num_qo_heads)](
            mid_out,
            mid_lse,
            output,
            lse,
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            output.stride(0),
            output.stride(1),
            lse.stride(0),
            NUM_SPLITS=num_splits,
            D_CKV=head_dim_ckv,
            num_warps=4,
        )

    return output, lse
