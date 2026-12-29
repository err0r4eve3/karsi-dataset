import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, kv_indptr_ptr, kv_indices_ptr,
    out_ptr, lse_ptr,
    sm_scale,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_n, stride_ckv_d,
    stride_kpe_n, stride_kpe_d,
    stride_indptr, stride_idx,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.arange(0, 16)
    d128 = tl.arange(0, BLOCK_D)
    d64 = tl.arange(0, 64)

    b_start = tl.load(kv_indptr_ptr + b * stride_indptr).to(tl.int64)
    b_end = tl.load(kv_indptr_ptr + (b + 1) * stride_indptr).to(tl.int64)
    L = (b_end - b_start).to(tl.int32)

    m = tl.full((16,), -float("inf"), tl.float32)
    l = tl.zeros((16,), tl.float32)
    acc0 = tl.zeros((16, BLOCK_D), tl.float32)
    acc1 = tl.zeros((16, BLOCK_D), tl.float32)
    acc2 = tl.zeros((16, BLOCK_D), tl.float32)
    acc3 = tl.zeros((16, BLOCK_D), tl.float32)
    scale = sm_scale * 1.4426950408889634

    for n0 in range(0, L, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < L
        tok = tl.load(
            kv_indices_ptr + (b_start + offs_n.to(tl.int64)) * stride_idx,
            mask=mask_n,
            other=0,
        ).to(tl.int64)

        qk = tl.zeros((16, BLOCK_N), tl.float32)
        for d0 in range(0, 512, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            q_chunk = tl.load(q_nope_ptr + b * stride_qn_b + h[:, None] * stride_qn_h + d_offs[None, :] * stride_qn_d)
            k_chunk = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + d_offs[None, :] * stride_ckv_d)
            qk = tl.dot(q_chunk, tl.trans(k_chunk), acc=qk, out_dtype=tl.float32)

        qp = tl.load(q_pe_ptr + b * stride_qp_b + h[:, None] * stride_qp_h + d64[None, :] * stride_qp_d)
        kp = tl.load(kpe_ptr + tok[:, None] * stride_kpe_n + d64[None, :] * stride_kpe_d)
        qk = tl.dot(qp, tl.trans(kp), acc=qk, out_dtype=tl.float32)

        logits = qk * scale
        logits = tl.where(mask_n[None, :], logits, -float("inf"))

        block_max = tl.max(logits, axis=1)
        m_new = tl.maximum(m, block_max)
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(logits - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)

        p_bf = p.to(tl.bfloat16)
        k0 = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + d128[None, :] * stride_ckv_d)
        acc0 = tl.dot(p_bf, k0, acc=acc0 * alpha[:, None], out_dtype=tl.float32)
        k1 = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + (128 + d128)[None, :] * stride_ckv_d)
        acc1 = tl.dot(p_bf, k1, acc=acc1 * alpha[:, None], out_dtype=tl.float32)
        k2 = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + (256 + d128)[None, :] * stride_ckv_d)
        acc2 = tl.dot(p_bf, k2, acc=acc2 * alpha[:, None], out_dtype=tl.float32)
        k3 = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + (384 + d128)[None, :] * stride_ckv_d)
        acc3 = tl.dot(p_bf, k3, acc=acc3 * alpha[:, None], out_dtype=tl.float32)
        m = m_new

    l_safe = tl.where(l > 0.0, l, 1.0)
    inv_l = tl.where(l > 0.0, 1.0 / l_safe, 0.0)
    out_offs0 = b * stride_out_b + h[:, None] * stride_out_h + d128[None, :] * stride_out_d
    tl.store(out_ptr + out_offs0, (acc0 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + out_offs0 + 128 * stride_out_d, (acc1 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + out_offs0 + 256 * stride_out_d, (acc2 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + out_offs0 + 384 * stride_out_d, (acc3 * inv_l[:, None]).to(tl.bfloat16))

    lse = tl.where(l > 0.0, m + tl.log2(l_safe), -float("inf"))
    lse_offs = b * stride_lse_b + h * stride_lse_h
    tl.store(lse_ptr + lse_offs, lse)


@triton.jit
def _mla_decode_split_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, kv_indptr_ptr, kv_indices_ptr,
    pacc_ptr, pm_ptr, pl_ptr,
    sm_scale, num_splits,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_n, stride_ckv_d,
    stride_kpe_n, stride_kpe_d,
    stride_indptr, stride_idx,
    stride_pacc_b, stride_pacc_s, stride_pacc_h, stride_pacc_d,
    stride_pm_b, stride_pm_s, stride_pm_h,
    stride_pl_b, stride_pl_s, stride_pl_h,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    h = tl.arange(0, 16)
    d128 = tl.arange(0, BLOCK_D)
    d64 = tl.arange(0, 64)

    b_start = tl.load(kv_indptr_ptr + b * stride_indptr).to(tl.int64)
    b_end = tl.load(kv_indptr_ptr + (b + 1) * stride_indptr).to(tl.int64)
    L = (b_end - b_start).to(tl.int32)

    nblk = (L + BLOCK_N - 1) // BLOCK_N
    eff_s = tl.maximum(1, tl.minimum(num_splits, nblk))
    blk0 = (s * nblk) // eff_s
    blk1 = ((s + 1) * nblk) // eff_s
    tok_start = tl.where(s < eff_s, blk0 * BLOCK_N, 0)
    tok_end = tl.where(s < eff_s, tl.minimum(L, blk1 * BLOCK_N), 0)
    Ls = tl.maximum(0, tok_end - tok_start)

    m = tl.full((16,), -1.0e30, tl.float32)
    l = tl.zeros((16,), tl.float32)
    acc0 = tl.zeros((16, BLOCK_D), tl.float32)
    acc1 = tl.zeros((16, BLOCK_D), tl.float32)
    acc2 = tl.zeros((16, BLOCK_D), tl.float32)
    acc3 = tl.zeros((16, BLOCK_D), tl.float32)
    scale = sm_scale * 1.4426950408889634
    tok_base = b_start + tok_start.to(tl.int64)

    for n0 in range(0, Ls, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < Ls
        tok = tl.load(
            kv_indices_ptr + (tok_base + offs_n.to(tl.int64)) * stride_idx,
            mask=mask_n,
            other=0,
        ).to(tl.int64)

        qk = tl.zeros((16, BLOCK_N), tl.float32)
        for d0 in range(0, 512, BLOCK_D):
            d_offs = d0 + d128
            q_chunk = tl.load(q_nope_ptr + b * stride_qn_b + h[:, None] * stride_qn_h + d_offs[None, :] * stride_qn_d)
            k_chunk = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + d_offs[None, :] * stride_ckv_d)
            qk = tl.dot(q_chunk, tl.trans(k_chunk), acc=qk, out_dtype=tl.float32)

        qp = tl.load(q_pe_ptr + b * stride_qp_b + h[:, None] * stride_qp_h + d64[None, :] * stride_qp_d)
        kp = tl.load(kpe_ptr + tok[:, None] * stride_kpe_n + d64[None, :] * stride_kpe_d)
        qk = tl.dot(qp, tl.trans(kp), acc=qk, out_dtype=tl.float32)

        logits = qk * scale
        logits = tl.where(mask_n[None, :], logits, -1.0e30)

        block_max = tl.max(logits, axis=1)
        m_new = tl.maximum(m, block_max)
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(logits - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)

        p_bf = p.to(tl.bfloat16)
        k0 = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + d128[None, :] * stride_ckv_d)
        acc0 = tl.dot(p_bf, k0, acc=acc0 * alpha[:, None], out_dtype=tl.float32)
        k1 = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + (128 + d128)[None, :] * stride_ckv_d)
        acc1 = tl.dot(p_bf, k1, acc=acc1 * alpha[:, None], out_dtype=tl.float32)
        k2 = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + (256 + d128)[None, :] * stride_ckv_d)
        acc2 = tl.dot(p_bf, k2, acc=acc2 * alpha[:, None], out_dtype=tl.float32)
        k3 = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + (384 + d128)[None, :] * stride_ckv_d)
        acc3 = tl.dot(p_bf, k3, acc=acc3 * alpha[:, None], out_dtype=tl.float32)
        m = m_new

    pacc_base = b * stride_pacc_b + s * stride_pacc_s + h[:, None] * stride_pacc_h + d128[None, :] * stride_pacc_d
    tl.store(pacc_ptr + pacc_base, acc0.to(tl.bfloat16))
    tl.store(pacc_ptr + pacc_base + 128 * stride_pacc_d, acc1.to(tl.bfloat16))
    tl.store(pacc_ptr + pacc_base + 256 * stride_pacc_d, acc2.to(tl.bfloat16))
    tl.store(pacc_ptr + pacc_base + 384 * stride_pacc_d, acc3.to(tl.bfloat16))
    pm_offs = b * stride_pm_b + s * stride_pm_s + h * stride_pm_h
    tl.store(pm_ptr + pm_offs, m)
    pl_offs = b * stride_pl_b + s * stride_pl_s + h * stride_pl_h
    tl.store(pl_ptr + pl_offs, l)


@triton.jit
def _mla_combine_kernel(
    pacc_ptr, pm_ptr, pl_ptr, out_ptr, lse_ptr, num_splits,
    stride_pacc_b, stride_pacc_s, stride_pacc_h, stride_pacc_d,
    stride_pm_b, stride_pm_s, stride_pm_h,
    stride_pl_b, stride_pl_s, stride_pl_h,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    dc = tl.program_id(1)
    h = tl.arange(0, 16)
    d = dc * BLOCK_D + tl.arange(0, BLOCK_D)

    m_glob = tl.full((16,), -1.0e30, tl.float32)
    l_glob = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, BLOCK_D), tl.float32)

    for s in range(0, num_splits):
        ms = tl.load(pm_ptr + b * stride_pm_b + s * stride_pm_s + h * stride_pm_h)
        ls = tl.load(pl_ptr + b * stride_pl_b + s * stride_pl_s + h * stride_pl_h)
        m_new = tl.maximum(m_glob, ms)
        scale_old = tl.where(m_glob > -1.0e29, tl.exp2(m_glob - m_new), 0.0)
        scale_s = tl.where(ms > -1.0e29, tl.exp2(ms - m_new), 0.0)
        l_glob = l_glob * scale_old + ls * scale_s
        acc_s = tl.load(pacc_ptr + b * stride_pacc_b + s * stride_pacc_s + h[:, None] * stride_pacc_h + d[None, :] * stride_pacc_d).to(tl.float32)
        acc = acc * scale_old[:, None] + acc_s * scale_s[:, None]
        m_glob = m_new

    l_safe = tl.where(l_glob > 0.0, l_glob, 1.0)
    inv_l = tl.where(l_glob > 0.0, 1.0 / l_safe, 0.0)
    out_offs = b * stride_out_b + h[:, None] * stride_out_h + d[None, :] * stride_out_d
    tl.store(out_ptr + out_offs, (acc * inv_l[:, None]).to(tl.bfloat16))

    lse = tl.where(l_glob > 0.0, m_glob + tl.log2(l_safe), -float("inf"))
    lse_offs = b * stride_lse_b + h * stride_lse_h
    lse_mask = (h >= 0) & (dc == 0)
    tl.store(lse_ptr + lse_offs, lse, mask=lse_mask)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1
    assert len_indptr == batch_size + 1

    device = q_nope.device
    output = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    BLOCK_N = 32
    BLOCK_D = 128
    num_tokens = kv_indices.shape[0]
    desired = (192 + batch_size - 1) // batch_size
    max_by_tokens = max(1, (num_tokens + BLOCK_N - 1) // BLOCK_N)
    num_splits = max(1, min(desired, max_by_tokens, 64))

    if num_splits == 1:
        _mla_decode_kernel[(batch_size,)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            output, lse,
            sm_scale,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
            num_warps=8,
            num_stages=1,
        )
    else:
        pacc = torch.empty((batch_size, num_splits, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
        pm = torch.empty((batch_size, num_splits, num_qo_heads), dtype=torch.float32, device=device)
        pl = torch.empty_like(pm)
        _mla_decode_split_kernel[(batch_size, num_splits)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            pacc, pm, pl,
            sm_scale, num_splits,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            pacc.stride(0), pacc.stride(1), pacc.stride(2), pacc.stride(3),
            pm.stride(0), pm.stride(1), pm.stride(2),
            pl.stride(0), pl.stride(1), pl.stride(2),
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
            num_warps=8,
            num_stages=1,
        )
        _mla_combine_kernel[(batch_size, 8)](
            pacc, pm, pl, output, lse, num_splits,
            pacc.stride(0), pacc.stride(1), pacc.stride(2), pacc.stride(3),
            pm.stride(0), pm.stride(1), pm.stride(2),
            pl.stride(0), pl.stride(1), pl.stride(2),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            BLOCK_D=64,
            num_warps=4,
            num_stages=1,
        )
    return output, lse
