import torch
import triton
import triton.language as tl


@triton.jit
def _dsa_split_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_ptr,
    kpe_ptr,
    idx_ptr,
    mid_out_ptr,
    mid_lse_ptr,
    sm_scale_log2,
    qn_st, qn_sh, qn_sd,
    qp_st, qp_sh, qp_sd,
    ckv_sp, ckv_so, ckv_sd,
    kpe_sp, kpe_so, kpe_sd,
    idx_st, idx_sk,
    mo_st, mo_ss, mo_sh, mo_sd,
    ml_st, ml_ss, ml_sh,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_PE: tl.constexpr,
    TILES_PER_SPLIT: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)

    offs_h = tl.arange(0, BLOCK_H)
    offs_d0 = tl.arange(0, BLOCK_D)
    offs_d1 = offs_d0 + BLOCK_D
    offs_d2 = offs_d0 + 2 * BLOCK_D
    offs_d3 = offs_d0 + 3 * BLOCK_D
    offs_pe = tl.arange(0, BLOCK_PE)
    offs_n_base = tl.arange(0, BLOCK_N)

    qn_base = q_nope_ptr + tok * qn_st + offs_h[:, None] * qn_sh
    qn0 = tl.load(qn_base + offs_d0[None, :] * qn_sd)
    qn1 = tl.load(qn_base + offs_d1[None, :] * qn_sd)
    qn2 = tl.load(qn_base + offs_d2[None, :] * qn_sd)
    qn3 = tl.load(qn_base + offs_d3[None, :] * qn_sd)
    qp = tl.load(q_pe_ptr + tok * qp_st + offs_h[:, None] * qp_sh + offs_pe[None, :] * qp_sd)

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)

    tile_start = split * TILES_PER_SPLIT
    idx_row_ptr = idx_ptr + tok * idx_st

    for t in range(TILES_PER_SPLIT):
        offs_n = (tile_start + t) * BLOCK_N + offs_n_base
        mask_n = offs_n < TOPK
        idx = tl.load(idx_row_ptr + offs_n * idx_sk, mask=mask_n, other=-1)
        valid = idx >= 0
        has_valid = tl.max(idx, axis=0) >= 0

        if has_valid:
            safe_idx = tl.where(valid, idx, 0).to(tl.int64)
            page_idx = safe_idx >> 6
            page_off = safe_idx & 63
            ckv_row = ckv_ptr + page_idx[:, None] * ckv_sp + page_off[:, None] * ckv_so
            kpe_row = kpe_ptr + page_idx[:, None] * kpe_sp + page_off[:, None] * kpe_so
            vmask = valid[:, None]

            kc0 = tl.load(ckv_row + offs_d0[None, :] * ckv_sd, mask=vmask, other=0.0, cache_modifier=".cg")
            qk = tl.dot(qn0, tl.trans(kc0))

            kc1 = tl.load(ckv_row + offs_d1[None, :] * ckv_sd, mask=vmask, other=0.0, cache_modifier=".cg")
            qk += tl.dot(qn1, tl.trans(kc1))

            kc2 = tl.load(ckv_row + offs_d2[None, :] * ckv_sd, mask=vmask, other=0.0, cache_modifier=".cg")
            qk += tl.dot(qn2, tl.trans(kc2))

            kc3 = tl.load(ckv_row + offs_d3[None, :] * ckv_sd, mask=vmask, other=0.0, cache_modifier=".cg")
            qk += tl.dot(qn3, tl.trans(kc3))

            kp = tl.load(kpe_row + offs_pe[None, :] * kpe_sd, mask=vmask, other=0.0, cache_modifier=".cg")
            qk += tl.dot(qp, tl.trans(kp))

            qk = qk * sm_scale_log2
            qk = tl.where(valid[None, :], qk, float("-inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp2(qk - m_new[:, None]))

            l_i = l_i * alpha + tl.sum(p, axis=1)

            # 2-split BF16 WMMA P@V: ~16-bit mantissa accuracy with zero signed ULP bias
            p_hi = p.to(tl.bfloat16)
            p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)

            acc0 = acc0 * alpha[:, None] + tl.dot(p_hi, kc0) + tl.dot(p_lo, kc0)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_hi, kc1) + tl.dot(p_lo, kc1)
            acc2 = acc2 * alpha[:, None] + tl.dot(p_hi, kc2) + tl.dot(p_lo, kc2)
            acc3 = acc3 * alpha[:, None] + tl.dot(p_hi, kc3) + tl.dot(p_lo, kc3)
            m_i = m_new

    any_valid = tl.sum((m_i > float("-inf")).to(tl.int32), axis=0) > 0
    lse_ptr = mid_lse_ptr + tok * ml_st + split * ml_ss + offs_h * ml_sh
    if any_valid:
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse_val = tl.where(l_i > 0.0, m_i + tl.log2(tl.maximum(l_i, 1e-38)), float("-inf"))
        tl.store(lse_ptr, lse_val)
        mo_base = mid_out_ptr + tok * mo_st + split * mo_ss + offs_h[:, None] * mo_sh
        tl.store(mo_base + offs_d0[None, :] * mo_sd, acc0 * inv_l[:, None], cache_modifier=".cs")
        tl.store(mo_base + offs_d1[None, :] * mo_sd, acc1 * inv_l[:, None], cache_modifier=".cs")
        tl.store(mo_base + offs_d2[None, :] * mo_sd, acc2 * inv_l[:, None], cache_modifier=".cs")
        tl.store(mo_base + offs_d3[None, :] * mo_sd, acc3 * inv_l[:, None], cache_modifier=".cs")
    else:
        tl.store(lse_ptr, tl.full([BLOCK_H], float("-inf"), dtype=tl.float32))


@triton.jit
def _dsa_direct_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_ptr,
    kpe_ptr,
    idx_ptr,
    out_ptr,
    lse_ptr,
    sm_scale_log2,
    qn_st, qn_sh, qn_sd,
    qp_st, qp_sh, qp_sd,
    ckv_sp, ckv_so, ckv_sd,
    kpe_sp, kpe_so, kpe_sd,
    idx_st, idx_sk,
    o_st, o_sh, o_sd,
    l_st, l_sh,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_PE: tl.constexpr,
    NUM_TILES: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)

    offs_h = tl.arange(0, BLOCK_H)
    offs_d0 = tl.arange(0, BLOCK_D)
    offs_d1 = offs_d0 + BLOCK_D
    offs_d2 = offs_d0 + 2 * BLOCK_D
    offs_d3 = offs_d0 + 3 * BLOCK_D
    offs_pe = tl.arange(0, BLOCK_PE)
    offs_n_base = tl.arange(0, BLOCK_N)

    qn_base = q_nope_ptr + tok * qn_st + offs_h[:, None] * qn_sh
    qn0 = tl.load(qn_base + offs_d0[None, :] * qn_sd)
    qn1 = tl.load(qn_base + offs_d1[None, :] * qn_sd)
    qn2 = tl.load(qn_base + offs_d2[None, :] * qn_sd)
    qn3 = tl.load(qn_base + offs_d3[None, :] * qn_sd)
    qp = tl.load(q_pe_ptr + tok * qp_st + offs_h[:, None] * qp_sh + offs_pe[None, :] * qp_sd)

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)

    idx_row_ptr = idx_ptr + tok * idx_st

    for t in range(NUM_TILES):
        offs_n = t * BLOCK_N + offs_n_base
        idx = tl.load(idx_row_ptr + offs_n * idx_sk)
        valid = idx >= 0
        has_valid = tl.max(idx, axis=0) >= 0

        if has_valid:
            safe_idx = tl.where(valid, idx, 0).to(tl.int64)
            page_idx = safe_idx >> 6
            page_off = safe_idx & 63
            ckv_row = ckv_ptr + page_idx[:, None] * ckv_sp + page_off[:, None] * ckv_so
            kpe_row = kpe_ptr + page_idx[:, None] * kpe_sp + page_off[:, None] * kpe_so
            vmask = valid[:, None]

            kc0 = tl.load(ckv_row + offs_d0[None, :] * ckv_sd, mask=vmask, other=0.0, cache_modifier=".cg")
            qk = tl.dot(qn0, tl.trans(kc0))

            kc1 = tl.load(ckv_row + offs_d1[None, :] * ckv_sd, mask=vmask, other=0.0, cache_modifier=".cg")
            qk += tl.dot(qn1, tl.trans(kc1))

            kc2 = tl.load(ckv_row + offs_d2[None, :] * ckv_sd, mask=vmask, other=0.0, cache_modifier=".cg")
            qk += tl.dot(qn2, tl.trans(kc2))

            kc3 = tl.load(ckv_row + offs_d3[None, :] * ckv_sd, mask=vmask, other=0.0, cache_modifier=".cg")
            qk += tl.dot(qn3, tl.trans(kc3))

            kp = tl.load(kpe_row + offs_pe[None, :] * kpe_sd, mask=vmask, other=0.0, cache_modifier=".cg")
            qk += tl.dot(qp, tl.trans(kp))

            qk = qk * sm_scale_log2
            qk = tl.where(valid[None, :], qk, float("-inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp2(qk - m_new[:, None]))

            l_i = l_i * alpha + tl.sum(p, axis=1)

            p_hi = p.to(tl.bfloat16)
            p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)

            acc0 = acc0 * alpha[:, None] + tl.dot(p_hi, kc0) + tl.dot(p_lo, kc0)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_hi, kc1) + tl.dot(p_lo, kc1)
            acc2 = acc2 * alpha[:, None] + tl.dot(p_hi, kc2) + tl.dot(p_lo, kc2)
            acc3 = acc3 * alpha[:, None] + tl.dot(p_hi, kc3) + tl.dot(p_lo, kc3)
            m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    final_lse = tl.where(l_i > 0.0, m_i + tl.log2(tl.maximum(l_i, 1e-38)), float("-inf"))
    tl.store(lse_ptr + tok * l_st + offs_h * l_sh, final_lse)

    o_base = out_ptr + tok * o_st + offs_h[:, None] * o_sh
    tl.store(o_base + offs_d0[None, :] * o_sd, (acc0 * inv_l[:, None]).to(out_ptr.dtype.element_ty), cache_modifier=".cs")
    tl.store(o_base + offs_d1[None, :] * o_sd, (acc1 * inv_l[:, None]).to(out_ptr.dtype.element_ty), cache_modifier=".cs")
    tl.store(o_base + offs_d2[None, :] * o_sd, (acc2 * inv_l[:, None]).to(out_ptr.dtype.element_ty), cache_modifier=".cs")
    tl.store(o_base + offs_d3[None, :] * o_sd, (acc3 * inv_l[:, None]).to(out_ptr.dtype.element_ty), cache_modifier=".cs")


@triton.jit
def _dsa_combine_kernel(
    mid_out_ptr,
    mid_lse_ptr,
    out_ptr,
    lse_ptr,
    mo_st, mo_ss, mo_sh, mo_sd,
    ml_st, ml_ss, ml_sh,
    o_st, o_sh, o_sd,
    l_st, l_sh,
    NUM_SPLITS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_chunk = tl.program_id(2).to(tl.int64)
    col_offs = d_chunk * BLOCK_D + offs_d

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    ml_base = mid_lse_ptr + tok * ml_st + head * ml_sh
    mo_base = mid_out_ptr + tok * mo_st + head * mo_sh + col_offs * mo_sd

    for s in range(NUM_SPLITS):
        lse_s = tl.load(ml_base + s * ml_ss)
        if lse_s > float("-inf"):
            val_s = tl.load(mo_base + s * mo_ss)
            m_new = tl.maximum(m_i, lse_s)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            beta = tl.exp2(lse_s - m_new)
            acc = acc * alpha + val_s * beta
            l_i = l_i * alpha + beta
            m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_val = (acc * inv_l).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + tok * o_st + head * o_sh + col_offs * o_sd, out_val, cache_modifier=".cs")

    if d_chunk == 0:
        final_lse = tl.where(l_i > 0.0, m_i + tl.log2(tl.maximum(l_i, 1e-38)), float("-inf"))
        tl.store(lse_ptr + tok * l_st + head * l_sh, final_lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    topk = sparse_indices.shape[-1]

    BLOCK_N = 32
    num_tiles = topk // BLOCK_N  # 64
    sm_scale_log2 = float(sm_scale) * 1.4426950408889634

    output = torch.empty(
        (num_tokens, num_qo_heads, head_dim_ckv),
        dtype=torch.bfloat16,
        device=q_nope.device,
    )
    lse = torch.empty(
        (num_tokens, num_qo_heads),
        dtype=torch.float32,
        device=q_nope.device,
    )

    if num_tokens > 48:
        _dsa_direct_kernel[(num_tokens,)](
            q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices,
            output, lse,
            sm_scale_log2,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
            sparse_indices.stride(0), sparse_indices.stride(1),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            TOPK=topk,
            BLOCK_H=16,
            BLOCK_N=BLOCK_N,
            BLOCK_D=128,
            BLOCK_PE=64,
            NUM_TILES=num_tiles,
            num_warps=4,
            num_stages=2,
        )
        return output, lse

    if num_tokens <= 1:
        num_splits = 64
    elif num_tokens <= 12:
        num_splits = 8
    elif num_tokens <= 26:
        num_splits = 3
    else:
        num_splits = 2

    tiles_per_split = triton.cdiv(num_tiles, num_splits)

    mid_out = torch.empty(
        (num_tokens, num_splits, num_qo_heads, head_dim_ckv),
        dtype=torch.float32,
        device=q_nope.device,
    )
    mid_lse = torch.empty(
        (num_tokens, num_splits, num_qo_heads),
        dtype=torch.float32,
        device=q_nope.device,
    )

    _dsa_split_kernel[(num_tokens, num_splits)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices,
        mid_out, mid_lse,
        sm_scale_log2,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        TOPK=topk,
        BLOCK_H=16,
        BLOCK_N=BLOCK_N,
        BLOCK_D=128,
        BLOCK_PE=64,
        TILES_PER_SPLIT=tiles_per_split,
        num_warps=4,
        num_stages=2,
    )

    _dsa_combine_kernel[(num_tokens, num_qo_heads, 4)](
        mid_out, mid_lse, output, lse,
        mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        NUM_SPLITS=num_splits,
        BLOCK_D=128,
        num_warps=2,
    )

    return output, lse
