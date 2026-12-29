import torch
import triton
import triton.language as tl


@triton.jit
def _dsa_split1_kernel(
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
    NUM_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_PE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)

    offs_h = tl.arange(0, BLOCK_H)
    offs_n = split * BLOCK_N + tl.arange(0, BLOCK_N)
    idx = tl.load(idx_ptr + tok * idx_st + offs_n * idx_sk)

    ts = tok * NUM_SPLITS + split
    lse_ptr = mid_lse_ptr + ts * BLOCK_H + offs_h

    # Early exit BEFORE loading Q (18 KB) or KV! Skips 80-99.9% of CTAs.
    if tl.max(idx, axis=0) < 0:
        tl.store(lse_ptr, tl.full([BLOCK_H], float("-inf"), dtype=tl.float32))
        return

    offs_d0 = tl.arange(0, BLOCK_D)
    offs_d1 = offs_d0 + BLOCK_D
    offs_d2 = offs_d0 + 2 * BLOCK_D
    offs_d3 = offs_d0 + 3 * BLOCK_D
    offs_pe = tl.arange(0, BLOCK_PE)

    valid = idx >= 0
    safe_idx = tl.where(valid, idx, 0).to(tl.int64)
    page_idx = safe_idx >> 6
    page_off = safe_idx & 63
    ckv_row = ckv_ptr + page_idx[:, None] * ckv_sp + page_off[:, None] * ckv_so
    kpe_row = kpe_ptr + page_idx[:, None] * kpe_sp + page_off[:, None] * kpe_so
    vmask = valid[:, None]

    qn_base = q_nope_ptr + tok * qn_st + offs_h[:, None] * qn_sh
    qn0 = tl.load(qn_base + offs_d0[None, :] * qn_sd)
    kc0 = tl.load(ckv_row + offs_d0[None, :] * ckv_sd, mask=vmask, other=0.0, cache_modifier=".cg")
    qk = tl.dot(qn0, tl.trans(kc0))

    qn1 = tl.load(qn_base + offs_d1[None, :] * qn_sd)
    kc1 = tl.load(ckv_row + offs_d1[None, :] * ckv_sd, mask=vmask, other=0.0, cache_modifier=".cg")
    qk += tl.dot(qn1, tl.trans(kc1))

    qn2 = tl.load(qn_base + offs_d2[None, :] * qn_sd)
    kc2 = tl.load(ckv_row + offs_d2[None, :] * ckv_sd, mask=vmask, other=0.0, cache_modifier=".cg")
    qk += tl.dot(qn2, tl.trans(kc2))

    qn3 = tl.load(qn_base + offs_d3[None, :] * qn_sd)
    kc3 = tl.load(ckv_row + offs_d3[None, :] * ckv_sd, mask=vmask, other=0.0, cache_modifier=".cg")
    qk += tl.dot(qn3, tl.trans(kc3))

    qp = tl.load(q_pe_ptr + tok * qp_st + offs_h[:, None] * qp_sh + offs_pe[None, :] * qp_sd)
    kp = tl.load(kpe_row + offs_pe[None, :] * kpe_sd, mask=vmask, other=0.0, cache_modifier=".cg")
    qk += tl.dot(qp, tl.trans(kp))

    qk = qk * sm_scale_log2
    qk = tl.where(valid[None, :], qk, float("-inf"))

    # Single-tile softmax: NO online alpha rescaling, NO persistent acc0..3 VGPRs!
    m_i = tl.max(qk, axis=1)
    p = tl.where(m_i[:, None] == float("-inf"), 0.0, tl.exp2(qk - m_i[:, None]))
    l_i = tl.sum(p, axis=1)
    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse_val = tl.where(l_i > 0.0, m_i + tl.log2(tl.maximum(l_i, 1e-38)), float("-inf"))
    tl.store(lse_ptr, lse_val)

    mo_base = mid_out_ptr + ts * (BLOCK_H * 512) + offs_h[:, None] * 512
    inv_l_col = inv_l[:, None]
    tl.store(mo_base + offs_d0[None, :], tl.dot(p, kc0.to(tl.float32), input_precision="ieee") * inv_l_col, cache_modifier=".cs")
    tl.store(mo_base + offs_d1[None, :], tl.dot(p, kc1.to(tl.float32), input_precision="ieee") * inv_l_col, cache_modifier=".cs")
    tl.store(mo_base + offs_d2[None, :], tl.dot(p, kc2.to(tl.float32), input_precision="ieee") * inv_l_col, cache_modifier=".cs")
    tl.store(mo_base + offs_d3[None, :], tl.dot(p, kc3.to(tl.float32), input_precision="ieee") * inv_l_col, cache_modifier=".cs")


@triton.jit
def _dsa_combine_kernel(
    mid_out_ptr,
    mid_lse_ptr,
    out_ptr,
    lse_ptr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d_chunk = tl.program_id(2).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    col_offs = d_chunk * BLOCK_D + offs_d

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    ml_base = mid_lse_ptr + tok * (NUM_SPLITS * BLOCK_H) + head
    mo_base = mid_out_ptr + tok * (NUM_SPLITS * BLOCK_H * 512) + head * 512 + col_offs

    for s in range(NUM_SPLITS):
        lse_s = tl.load(ml_base + s * BLOCK_H)
        if lse_s > float("-inf"):
            val_s = tl.load(mo_base + s * (BLOCK_H * 512))
            m_new = tl.maximum(m_i, lse_s)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            beta = tl.exp2(lse_s - m_new)
            acc = acc * alpha + val_s * beta
            l_i = l_i * alpha + beta
            m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_val = (acc * inv_l).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + tok * (BLOCK_H * 512) + head * 512 + col_offs, out_val, cache_modifier=".cs")

    if d_chunk == 0:
        final_lse = tl.where(l_i > 0.0, m_i + tl.log2(tl.maximum(l_i, 1e-38)), float("-inf"))
        tl.store(lse_ptr + tok * BLOCK_H + head, final_lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    topk = sparse_indices.shape[-1]

    BLOCK_N = 32
    num_splits = topk // BLOCK_N  # 64 (1 tile per split, zero online loop!)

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

    sm_scale_log2 = float(sm_scale) * 1.4426950408889634

    _dsa_split1_kernel[(num_tokens, num_splits)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices,
        mid_out, mid_lse,
        sm_scale_log2,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        NUM_SPLITS=num_splits,
        BLOCK_H=16,
        BLOCK_N=BLOCK_N,
        BLOCK_D=128,
        BLOCK_PE=64,
        num_warps=4,
        num_stages=1,
    )

    _dsa_combine_kernel[(num_tokens, num_qo_heads, 4)](
        mid_out, mid_lse, output, lse,
        NUM_SPLITS=num_splits,
        BLOCK_H=16,
        BLOCK_D=128,
        num_warps=2,
    )

    return output, lse
