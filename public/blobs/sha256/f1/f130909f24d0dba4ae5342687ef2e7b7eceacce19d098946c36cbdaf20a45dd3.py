import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, indices_ptr,
    out_ptr, lse_ptr,
    part_acc_ptr, part_m_ptr, part_l_ptr,
    sm_scale,
    stride_qn_b, stride_qn_h,
    stride_qp_b, stride_qp_h,
    stride_ckv_p,
    stride_kpe_p,
    stride_o_b, stride_o_h,
    stride_l_b,
    stride_pa_b, stride_pa_s, stride_pa_h,
    stride_pm_b, stride_pm_s,
    num_splits,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DIRECT: tl.constexpr,
):
    b = tl.program_id(0)
    sp = tl.program_id(1)
    H: tl.constexpr = 16
    D: tl.constexpr = 512
    DP: tl.constexpr = 64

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
        if DIRECT:
            offs_d = tl.arange(0, D)
            z = tl.zeros([H, D], dtype=tl.float32).to(tl.bfloat16)
            tl.store(out_ptr + b * stride_o_b + offs_h[:, None] * stride_o_h + offs_d[None, :], z)
            tl.store(lse_ptr + b * stride_l_b + offs_h, m_store)
        else:
            tl.store(part_m_ptr + b * stride_pm_b + sp * stride_pm_s + offs_h, m_store)
            tl.store(part_l_ptr + b * stride_pm_b + sp * stride_pm_s + offs_h, l_store)
    else:
        qp = tl.load(q_pe_ptr + b * stride_qp_b + offs_h[:, None] * stride_qp_h + offs_dp[None, :])

        acc0 = tl.zeros([H, BLOCK_D], dtype=tl.float32)
        acc1 = tl.zeros([H, BLOCK_D], dtype=tl.float32)
        acc2 = tl.zeros([H, BLOCK_D], dtype=tl.float32)
        acc3 = tl.zeros([H, BLOCK_D], dtype=tl.float32)
        m_i = tl.full([H], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([H], dtype=tl.float32)
        scale = sm_scale * 1.4426950408889634
        n_tokens = end - start

        for start_n in range(0, n_tokens, BLOCK_N):
            rel_n = start_n + offs_n
            mask_n = rel_n < n_tokens
            kv_idx = tl.load(indices_ptr + page_beg + start + rel_n, mask=mask_n, other=0).to(tl.int64)

            s = tl.zeros([H, BLOCK_N], dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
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

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc2 = acc2 * alpha[:, None]
            acc3 = acc3 * alpha[:, None]
            p_bf = p.to(tl.bfloat16)

            kc0 = tl.load(ckv_ptr + kv_idx[:, None] * stride_ckv_p + (0 * BLOCK_D + offs_dd)[None, :],
                          mask=mask_n[:, None], other=0.0)
            acc0 += tl.dot(p_bf, kc0)
            kc1 = tl.load(ckv_ptr + kv_idx[:, None] * stride_ckv_p + (1 * BLOCK_D + offs_dd)[None, :],
                          mask=mask_n[:, None], other=0.0)
            acc1 += tl.dot(p_bf, kc1)
            kc2 = tl.load(ckv_ptr + kv_idx[:, None] * stride_ckv_p + (2 * BLOCK_D + offs_dd)[None, :],
                          mask=mask_n[:, None], other=0.0)
            acc2 += tl.dot(p_bf, kc2)
            kc3 = tl.load(ckv_ptr + kv_idx[:, None] * stride_ckv_p + (3 * BLOCK_D + offs_dd)[None, :],
                          mask=mask_n[:, None], other=0.0)
            acc3 += tl.dot(p_bf, kc3)
            m_i = m_new

        if DIRECT:
            l_safe = tl.where(l_i > 0.0, l_i, 1.0)
            inv = 1.0 / l_safe
            ob = out_ptr + b * stride_o_b + offs_h[:, None] * stride_o_h + offs_dd[None, :]
            tl.store(ob, (acc0 * inv[:, None]).to(tl.bfloat16))
            tl.store(ob + 1 * BLOCK_D, (acc1 * inv[:, None]).to(tl.bfloat16))
            tl.store(ob + 2 * BLOCK_D, (acc2 * inv[:, None]).to(tl.bfloat16))
            tl.store(ob + 3 * BLOCK_D, (acc3 * inv[:, None]).to(tl.bfloat16))
            lse_v = tl.where(l_i > 0.0, m_i + tl.log2(l_safe), float("-inf"))
            tl.store(lse_ptr + b * stride_l_b + offs_h, lse_v)
        else:
            pb = part_acc_ptr + b * stride_pa_b + sp * stride_pa_s + offs_h[:, None] * stride_pa_h + offs_dd[None, :]
            tl.store(pb, acc0)
            tl.store(pb + 1 * BLOCK_D, acc1)
            tl.store(pb + 2 * BLOCK_D, acc2)
            tl.store(pb + 3 * BLOCK_D, acc3)
            tl.store(part_m_ptr + b * stride_pm_b + sp * stride_pm_s + offs_h, m_i)
            tl.store(part_l_ptr + b * stride_pm_b + sp * stride_pm_s + offs_h, l_i)


@triton.jit
def _mla_combine_kernel(
    part_acc_ptr, part_m_ptr, part_l_ptr,
    out_ptr, lse_ptr,
    stride_pa_b, stride_pa_s, stride_pa_h,
    stride_pm_b, stride_pm_s,
    stride_o_b, stride_o_h,
    stride_l_b,
    num_splits,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    j = tl.program_id(1)
    H: tl.constexpr = 16
    offs_h = tl.arange(0, H)
    offs_d = j * BLOCK_D + tl.arange(0, BLOCK_D)

    m = tl.full([H], float("-inf"), dtype=tl.float32)
    l = tl.zeros([H], dtype=tl.float32)
    acc = tl.zeros([H, BLOCK_D], dtype=tl.float32)

    for s in range(0, num_splits):
        m_s = tl.load(part_m_ptr + b * stride_pm_b + s * stride_pm_s + offs_h)
        l_s = tl.load(part_l_ptr + b * stride_pm_b + s * stride_pm_s + offs_h)
        pa = tl.load(part_acc_ptr + b * stride_pa_b + s * stride_pa_s + offs_h[:, None] * stride_pa_h + offs_d[None, :])
        m_new = tl.maximum(m, m_s)
        alpha = tl.where(l > 0.0, tl.exp2(m - m_new), 0.0)
        beta = tl.where(l_s > 0.0, tl.exp2(m_s - m_new), 0.0)
        acc = acc * alpha[:, None] + tl.where(l_s[:, None] > 0.0, pa * beta[:, None], 0.0)
        l = l * alpha + l_s * beta
        m = m_new

    valid = l > 0.0
    l_safe = tl.where(valid, l, 1.0)
    outv = acc / l_safe[:, None]
    tl.store(out_ptr + b * stride_o_b + offs_h[:, None] * stride_o_h + offs_d[None, :],
             outv.to(tl.bfloat16))
    if j == 0:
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

    s_tok = (total_tokens + 64 * batch_size - 1) // (64 * batch_size)
    s_cta = (192 + batch_size - 1) // batch_size
    num_splits = max(1, min(16, s_tok, max(1, s_cta)))

    if num_splits == 1:
        dummy = torch.empty((1,), dtype=torch.float32, device=device)
        pa, pm, pl = dummy, dummy, dummy
        spa_b = spa_s = spa_h = 1
        spm_b = spm_s = 1
    else:
        pa = torch.empty((batch_size, num_splits, num_qo_heads, head_dim_ckv),
                         dtype=torch.float32, device=device)
        pm = torch.empty((batch_size, num_splits, num_qo_heads),
                         dtype=torch.float32, device=device)
        pl = torch.empty((batch_size, num_splits, num_qo_heads),
                         dtype=torch.float32, device=device)
        spa_b, spa_s, spa_h = pa.stride(0), pa.stride(1), pa.stride(2)
        spm_b, spm_s = pm.stride(0), pm.stride(1)

    _mla_decode_kernel[(batch_size, num_splits)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse,
        pa, pm, pl,
        float(sm_scale),
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv_cache.stride(0),
        kpe_cache.stride(0),
        output.stride(0), output.stride(1),
        lse.stride(0),
        spa_b, spa_s, spa_h,
        spm_b, spm_s,
        num_splits,
        BLOCK_N=64,
        BLOCK_D=128,
        DIRECT=(num_splits == 1),
        num_warps=4,
        num_stages=1,
    )

    if num_splits > 1:
        _mla_combine_kernel[(batch_size, 4)](
            pa, pm, pl,
            output, lse,
            spa_b, spa_s, spa_h,
            spm_b, spm_s,
            output.stride(0), output.stride(1),
            lse.stride(0),
            num_splits,
            BLOCK_D=128,
            num_warps=4,
            num_stages=1,
        )
    return output, lse
