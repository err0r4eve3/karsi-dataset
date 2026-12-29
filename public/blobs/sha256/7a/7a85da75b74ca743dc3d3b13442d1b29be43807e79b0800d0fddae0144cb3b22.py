import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _dsa_split_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_ptr,
    kpe_ptr,
    si_ptr,
    out_ptr,
    lse_ptr,
    acc_ptr,
    m_ptr,
    l_ptr,
    sm_scale,
    stride_qn_t,
    stride_qn_h,
    stride_qn_d,
    stride_qp_t,
    stride_qp_h,
    stride_qp_d,
    stride_ckv_p,
    stride_ckv_r,
    stride_ckv_d,
    stride_kpe_p,
    stride_kpe_r,
    stride_kpe_d,
    stride_si_t,
    stride_si_k,
    stride_out_t,
    stride_out_h,
    stride_out_d,
    stride_lse_t,
    stride_lse_h,
    stride_acc_t,
    stride_acc_s,
    stride_acc_h,
    stride_acc_d,
    stride_m_t,
    stride_m_s,
    stride_m_h,
    stride_l_t,
    stride_l_s,
    stride_l_h,
    S: tl.constexpr,
    H: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_PE: tl.constexpr,
    D_CKV: tl.constexpr,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid // S
    s = pid % S
    t64 = t.to(tl.int64)

    heads = tl.arange(0, H)
    d_nope = tl.arange(0, D_NOPE)
    d_pe = tl.arange(0, D_PE)
    d_ckv = tl.arange(0, D_CKV)

    qn = tl.load(
        q_nope_ptr
        + t64 * stride_qn_t
        + heads[:, None] * stride_qn_h
        + d_nope[None, :] * stride_qn_d
    )
    qp = tl.load(
        q_pe_ptr
        + t64 * stride_qp_t
        + heads[:, None] * stride_qp_h
        + d_pe[None, :] * stride_qp_d
    )

    m_i = tl.full([H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([H], dtype=tl.float32)
    acc = tl.zeros([H, D_CKV], dtype=tl.float32)

    k_span = TOPK // S
    k_start = s * k_span
    k_end = k_start + k_span

    for k0 in range(0, k_span, BLOCK_K):
        k_offs = k_start + k0 + tl.arange(0, BLOCK_K)
        idx = tl.load(
            si_ptr + t64 * stride_si_t + k_offs * stride_si_k,
            mask=k_offs < k_end,
            other=-1,
        )

        # Sparse traces are dominated by -1 padding. Skip the gather and both
        # MMA stages when this entire split block is empty.
        if tl.max(idx, axis=0) >= 0:
            valid = idx >= 0
            safe_idx = tl.maximum(idx, 0).to(tl.int64)
            pg = safe_idx // PAGE_SIZE
            slot = safe_idx - pg * PAGE_SIZE

            kc = tl.load(
                ckv_ptr
                + pg[:, None] * stride_ckv_p
                + slot[:, None] * stride_ckv_r
                + d_nope[None, :] * stride_ckv_d,
                mask=valid[:, None],
                other=0.0,
            )
            kp = tl.load(
                kpe_ptr
                + pg[:, None] * stride_kpe_p
                + slot[:, None] * stride_kpe_r
                + d_pe[None, :] * stride_kpe_d,
                mask=valid[:, None],
                other=0.0,
            )

            scores = tl.dot(qn, tl.trans(kc)) + tl.dot(qp, tl.trans(kp))
            scores = scores * sm_scale
            scores = tl.where(valid[None, :], scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            new_m = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - new_m)
            p = tl.exp(scores - new_m[:, None])

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), kc.to(tl.float32))
            m_i = new_m

    if S == 1:
        denom = l_i
        safe_denom = tl.where(denom > 0.0, denom, 1.0)
        out = acc / safe_denom[:, None]
        lse_val = tl.log2(safe_denom) + m_i * LOG2E
        lse_val = tl.where(denom > 0.0, lse_val, float("-inf"))
        tl.store(
            out_ptr
            + t64 * stride_out_t
            + heads[:, None] * stride_out_h
            + d_ckv[None, :] * stride_out_d,
            out.to(tl.bfloat16),
        )
        tl.store(
            lse_ptr + t64 * stride_lse_t + heads * stride_lse_h,
            lse_val,
        )
    else:
        tl.store(
            m_ptr + t64 * stride_m_t + s * stride_m_s + heads * stride_m_h,
            m_i,
        )
        tl.store(
            l_ptr + t64 * stride_l_t + s * stride_l_s + heads * stride_l_h,
            l_i,
        )
        tl.store(
            acc_ptr
            + t64 * stride_acc_t
            + s * stride_acc_s
            + heads[:, None] * stride_acc_h
            + d_ckv[None, :] * stride_acc_d,
            acc,
        )


@triton.jit
def _dsa_combine_kernel(
    out_ptr,
    lse_ptr,
    acc_ptr,
    m_ptr,
    l_ptr,
    stride_out_t,
    stride_out_h,
    stride_out_d,
    stride_lse_t,
    stride_lse_h,
    stride_acc_t,
    stride_acc_s,
    stride_acc_h,
    stride_acc_d,
    stride_m_t,
    stride_m_s,
    stride_m_h,
    stride_l_t,
    stride_l_s,
    stride_l_h,
    S: tl.constexpr,
    H: tl.constexpr,
    D_CKV: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_d_blocks = D_CKV // BLOCK_D
    db = pid % num_d_blocks
    th = pid // num_d_blocks
    h = th % H
    t = th // H
    t64 = t.to(tl.int64)

    s_offs = tl.arange(0, S)
    m_parts = tl.load(
        m_ptr + t64 * stride_m_t + s_offs * stride_m_s + h * stride_m_h
    )
    l_parts = tl.load(
        l_ptr + t64 * stride_l_t + s_offs * stride_l_s + h * stride_l_h
    )

    split_valid = l_parts > 0.0
    m_safe = tl.where(split_valid, m_parts, -1.0e30)
    gmax = tl.max(m_safe, axis=0)
    w = tl.where(split_valid, l_parts * tl.exp(m_safe - gmax), 0.0)
    denom = tl.sum(w, axis=0)
    safe_denom = tl.where(denom > 0.0, denom, 1.0)

    d_offs = db * BLOCK_D + tl.arange(0, BLOCK_D)
    acc_parts = tl.load(
        acc_ptr
        + t64 * stride_acc_t
        + s_offs[:, None] * stride_acc_s
        + h * stride_acc_h
        + d_offs[None, :] * stride_acc_d
    )
    weights = (w / safe_denom)[:, None]
    out = tl.sum(acc_parts * weights, axis=0)

    tl.store(
        out_ptr + t64 * stride_out_t + h * stride_out_h + d_offs * stride_out_d,
        out.to(tl.bfloat16),
    )

    if db == 0:
        lse_val = tl.log2(safe_denom) + gmax * LOG2E
        lse_val = tl.where(denom > 0.0, lse_val, float("-inf"))
        tl.store(
            lse_ptr + t64 * stride_lse_t + h * stride_lse_h,
            lse_val,
        )


def _choose_splits(num_tokens):
    if num_tokens >= 48:
        return 1
    if num_tokens <= 2:
        return 64
    target = (96 + num_tokens - 1) // num_tokens
    target = min(32, target)
    splits = 1
    while splits * 2 <= target:
        splits *= 2
    return splits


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
    out = torch.empty(
        (num_tokens, num_qo_heads, head_dim_ckv),
        device=device,
        dtype=q_nope.dtype,
    )
    lse = torch.empty(
        (num_tokens, num_qo_heads), device=device, dtype=torch.float32
    )

    splits = _choose_splits(num_tokens)
    if splits == 1:
        acc_parts = out
        m_parts = lse
        l_parts = lse
    else:
        acc_parts = torch.empty(
            (num_tokens, splits, num_qo_heads, head_dim_ckv),
            device=device,
            dtype=torch.float32,
        )
        m_parts = torch.empty(
            (num_tokens, splits, num_qo_heads),
            device=device, dtype=torch.float32
        )
        l_parts = torch.empty(
            (num_tokens, splits, num_qo_heads),
            device=device, dtype=torch.float32
        )

    _dsa_split_kernel[(num_tokens * splits,)](
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        sparse_indices,
        out,
        lse,
        acc_parts,
        m_parts,
        l_parts,
        sm_scale,
        q_nope.stride(0),
        q_nope.stride(1),
        q_nope.stride(2),
        q_pe.stride(0),
        q_pe.stride(1),
        q_pe.stride(2),
        ckv_cache.stride(0),
        ckv_cache.stride(1),
        ckv_cache.stride(2),
        kpe_cache.stride(0),
        kpe_cache.stride(1),
        kpe_cache.stride(2),
        sparse_indices.stride(0),
        sparse_indices.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        acc_parts.stride(0),
        acc_parts.stride(1),
        acc_parts.stride(2),
        acc_parts.stride(3),
        m_parts.stride(0),
        m_parts.stride(1),
        m_parts.stride(2),
        l_parts.stride(0),
        l_parts.stride(1),
        l_parts.stride(2),
        S=splits,
        H=num_qo_heads,
        D_NOPE=head_dim_ckv,
        D_PE=head_dim_kpe,
        D_CKV=head_dim_ckv,
        TOPK=topk,
        PAGE_SIZE=page_size,
        BLOCK_K=32,
        num_warps=4,
        num_stages=1,
    )

    if splits > 1:
        block_d = 128
        grid = num_tokens * num_qo_heads * (head_dim_ckv // block_d)
        _dsa_combine_kernel[(grid,)](
            out,
            lse,
            acc_parts,
            m_parts,
            l_parts,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            acc_parts.stride(0),
            acc_parts.stride(1),
            acc_parts.stride(2),
            acc_parts.stride(3),
            m_parts.stride(0),
            m_parts.stride(1),
            m_parts.stride(2),
            l_parts.stride(0),
            l_parts.stride(1),
            l_parts.stride(2),
            S=splits,
            H=num_qo_heads,
            D_CKV=head_dim_ckv,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=1,
        )

    return out, lse
