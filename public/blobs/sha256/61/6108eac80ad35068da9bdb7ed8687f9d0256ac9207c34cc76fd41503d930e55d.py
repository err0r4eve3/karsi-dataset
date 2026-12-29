import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_scores_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, indices_ptr,
    logits_ptr, pm_ptr, pl_ptr,
    sm_scale,
    stride_qn_b, stride_qn_h,
    stride_qp_b, stride_qp_h,
    stride_ckv_p,
    stride_kpe_p,
    stride_lg_h,
    stride_pm_b, stride_pm_s,
    num_splits,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    sp = tl.program_id(1)
    H: tl.constexpr = 16
    DP: tl.constexpr = 64
    BLOCK_D: tl.constexpr = 64

    offs_h = tl.arange(0, H)
    offs_dd = tl.arange(0, BLOCK_D)
    offs_dp = tl.arange(0, DP)
    offs_n = tl.arange(0, BLOCK_N)

    page_beg = tl.load(indptr_ptr + b)
    page_end = tl.load(indptr_ptr + b + 1)
    L = page_end - page_beg

    split_len = (L + num_splits - 1) // num_splits
    start = sp * split_len
    end = tl.minimum(L, start + split_len)

    if start >= end:
        m_store = tl.full([H], float("-inf"), dtype=tl.float32)
        l_store = tl.zeros([H], dtype=tl.float32)
        tl.store(pm_ptr + b * stride_pm_b + sp * stride_pm_s + offs_h, m_store)
        tl.store(pl_ptr + b * stride_pm_b + sp * stride_pm_s + offs_h, l_store)
    else:
        qp = tl.load(q_pe_ptr + b * stride_qp_b + offs_h[:, None] * stride_qp_h + offs_dp[None, :])
        m_i = tl.full([H], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([H], dtype=tl.float32)
        scale = sm_scale * 1.4426950408889634
        n_tokens = end - start

        for start_n in range(0, n_tokens, BLOCK_N):
            rel_n = start_n + offs_n
            mask_n = rel_n < n_tokens
            kv_idx = tl.load(indices_ptr + page_beg + start + rel_n, mask=mask_n, other=0).to(tl.int64)

            s = tl.zeros([H, BLOCK_N], dtype=tl.float32)
            for d0 in range(0, 512, BLOCK_D):
                d_offs = d0 + offs_dd
                q_c = tl.load(q_nope_ptr + b * stride_qn_b + offs_h[:, None] * stride_qn_h + d_offs[None, :])
                k_c = tl.load(ckv_ptr + kv_idx[:, None] * stride_ckv_p + d_offs[None, :],
                              mask=mask_n[:, None], other=0.0)
                s += tl.dot(q_c, tl.trans(k_c))
            kp = tl.load(kpe_ptr + kv_idx[:, None] * stride_kpe_p + offs_dp[None, :],
                         mask=mask_n[:, None], other=0.0)
            s += tl.dot(qp, tl.trans(kp))
            s = s * scale
            s = tl.where(mask_n[None, :], s, float("-inf"))

            p_offs = page_beg + start + rel_n
            tl.store(logits_ptr + offs_h[:, None] * stride_lg_h + p_offs[None, :],
                     s, mask=mask_n[None, :])

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(tl.exp2(s - m_new[:, None]), axis=1)
            m_i = m_new

        tl.store(pm_ptr + b * stride_pm_b + sp * stride_pm_s + offs_h, m_i)
        tl.store(pl_ptr + b * stride_pm_b + sp * stride_pm_s + offs_h, l_i)


@triton.jit
def _mla_pv_kernel(
    ckv_ptr, indptr_ptr, indices_ptr, logits_ptr, pm_ptr, pl_ptr,
    out_ptr, lse_ptr,
    stride_ckv_p,
    stride_lg_h,
    stride_pm_b, stride_pm_s,
    stride_o_b, stride_o_h,
    stride_l_b,
    num_splits,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    j = tl.program_id(1)
    H: tl.constexpr = 16

    offs_h = tl.arange(0, H)
    offs_d = j * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    offs_dn = tl.arange(0, BLOCK_D)

    page_beg = tl.load(indptr_ptr + b)
    page_end = tl.load(indptr_ptr + b + 1)
    L = page_end - page_beg

    # combine split m/l partials
    m = tl.full([H], float("-inf"), dtype=tl.float32)
    l = tl.zeros([H], dtype=tl.float32)
    for s in range(0, num_splits):
        m_s = tl.load(pm_ptr + b * stride_pm_b + s * stride_pm_s + offs_h)
        l_s = tl.load(pl_ptr + b * stride_pm_b + s * stride_pm_s + offs_h)
        m_new = tl.maximum(m, m_s)
        alpha = tl.where(l > 0.0, tl.exp2(m - m_new), 0.0)
        beta = tl.where(l_s > 0.0, tl.exp2(m_s - m_new), 0.0)
        l = l * alpha + l_s * beta
        m = m_new

    valid = l > 0.0
    inv_l = tl.where(valid, 1.0 / tl.where(valid, l, 1.0), 0.0)

    acc = tl.zeros([H, BLOCK_D], dtype=tl.float32)

    for start_n in range(0, L, BLOCK_N):
        rel_n = start_n + offs_n
        mask_n = rel_n < L
        p_offs = page_beg + rel_n
        lg = tl.load(logits_ptr + offs_h[:, None] * stride_lg_h + p_offs[None, :],
                     mask=mask_n[None, :], other=float("-inf"))
        pw = tl.exp2(lg - m[:, None])
        pw_bf = pw.to(tl.bfloat16)
        kv_idx = tl.load(indices_ptr + p_offs, mask=mask_n, other=0).to(tl.int64)
        v = tl.load(ckv_ptr + kv_idx[:, None] * stride_ckv_p + offs_d[None, :],
                    mask=mask_n[:, None], other=0.0)
        acc += tl.dot(pw_bf, v)

    outv = (acc * inv_l[:, None]).to(tl.bfloat16)
    tl.store(out_ptr + b * stride_o_b + offs_h[:, None] * stride_o_h + offs_d[None, :], outv)
    if j == 0:
        l_safe = tl.where(valid, l, 1.0)
        lse_v = tl.where(valid, m + tl.log2(l_safe), float("-inf"))
        tl.store(lse_ptr + b * stride_l_b + offs_h, lse_v)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    device = q_nope.device
    total_tokens = kv_indices.shape[0]

    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    num_splits = (total_tokens + 64 * batch_size - 1) // (64 * batch_size)
    num_splits = max(1, min(32, num_splits))

    logits = torch.empty((num_qo_heads, total_tokens), dtype=torch.float32, device=device)
    pm = torch.empty((batch_size, num_splits, num_qo_heads), dtype=torch.float32, device=device)
    pl = torch.empty((batch_size, num_splits, num_qo_heads), dtype=torch.float32, device=device)

    _mla_scores_kernel[(batch_size, num_splits)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        logits, pm, pl,
        float(sm_scale),
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv_cache.stride(0),
        kpe_cache.stride(0),
        logits.stride(0),
        pm.stride(0), pm.stride(1),
        num_splits,
        BLOCK_N=128,
        num_warps=8,
        num_stages=1,
    )

    _mla_pv_kernel[(batch_size, 8)](
        ckv_cache, kv_indptr, kv_indices, logits, pm, pl,
        output, lse,
        ckv_cache.stride(0),
        logits.stride(0),
        pm.stride(0), pm.stride(1),
        output.stride(0), output.stride(1),
        lse.stride(0),
        num_splits,
        BLOCK_N=128,
        BLOCK_D=64,
        num_warps=4,
        num_stages=1,
    )
    return output, lse
