import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_split_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_ptr,
    kpe_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    partial_acc_ptr,
    partial_m_ptr,
    partial_l_ptr,
    sm_scale,
    stride_qn_b,
    stride_qn_h,
    stride_qn_d,
    stride_qp_b,
    stride_qp_h,
    stride_qp_d,
    stride_ckv_p,
    stride_ckv_d,
    stride_kpe_p,
    stride_kpe_d,
    stride_pa_pid,
    stride_pa_h,
    stride_pa_d,
    stride_pm_pid,
    stride_pm_h,
    num_splits,
    head_dim_ckv,
    head_dim_kpe,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    b = tl.program_id(0)
    split = tl.program_id(1)
    kv_beg = tl.load(kv_indptr_ptr + b)
    kv_end = tl.load(kv_indptr_ptr + b + 1)
    kv_len = kv_end - kv_beg
    chunk = (kv_len + num_splits - 1) // num_splits
    start_rel = split * chunk
    end_rel = tl.minimum(start_rel + chunk, kv_len)
    active_len = tl.maximum(end_rel - start_rel, 0)

    offs_h = tl.arange(0, BLOCK_H)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_dp = tl.arange(0, BLOCK_DPE)

    qp = tl.load(
        q_pe_ptr
        + b * stride_qp_b
        + offs_h[:, None] * stride_qp_h
        + offs_dp[None, :] * stride_qp_d
    )

    scale2 = sm_scale * 1.4426950408889634

    m_i = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK_H,), tl.float32)
    acc0 = tl.zeros((BLOCK_H, BLOCK_DV), tl.float32)
    acc1 = tl.zeros((BLOCK_H, BLOCK_DV), tl.float32)
    acc2 = tl.zeros((BLOCK_H, BLOCK_DV), tl.float32)
    acc3 = tl.zeros((BLOCK_H, BLOCK_DV), tl.float32)

    for offset in range(0, active_len, BLOCK_N):
        offs_n = start_rel + offset + tl.arange(0, BLOCK_N)
        mask_n = offs_n < end_rel
        page_idx = tl.load(kv_indices_ptr + kv_beg + offs_n, mask=mask_n, other=0)
        page_idx = page_idx.to(tl.int64)

        logits_t = tl.zeros((BLOCK_N, BLOCK_H), tl.float32)
        for k0 in range(0, head_dim_ckv, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < head_dim_ckv
            kc_k = tl.load(
                ckv_ptr
                + page_idx[:, None] * stride_ckv_p
                + offs_k[None, :] * stride_ckv_d,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            qn_k = tl.load(
                q_nope_ptr
                + b * stride_qn_b
                + offs_h[:, None] * stride_qn_h
                + offs_k[None, :] * stride_qn_d,
                mask=mask_k[None, :],
                other=0.0,
            )
            logits_t += tl.dot(kc_k, tl.trans(qn_k))

        kp = tl.load(
            kpe_ptr
            + page_idx[:, None] * stride_kpe_p
            + offs_dp[None, :] * stride_kpe_d,
            mask=mask_n[:, None],
            other=0.0,
        )
        logits_t += tl.dot(kp, tl.trans(qp))
        logits = tl.trans(logits_t) * scale2
        logits = tl.where(mask_n[None, :], logits, -float("inf"))

        m_ij = tl.max(logits, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(logits - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf = p.to(tl.bfloat16)

        kc0 = tl.load(
            ckv_ptr
            + page_idx[:, None] * stride_ckv_p
            + offs_dv[None, :] * stride_ckv_d,
            mask=mask_n[:, None],
            other=0.0,
        )
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, kc0)
        kc1 = tl.load(
            ckv_ptr
            + page_idx[:, None] * stride_ckv_p
            + (BLOCK_DV + offs_dv)[None, :] * stride_ckv_d,
            mask=mask_n[:, None],
            other=0.0,
        )
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, kc1)
        kc2 = tl.load(
            ckv_ptr
            + page_idx[:, None] * stride_ckv_p
            + (2 * BLOCK_DV + offs_dv)[None, :] * stride_ckv_d,
            mask=mask_n[:, None],
            other=0.0,
        )
        acc2 = acc2 * alpha[:, None] + tl.dot(p_bf, kc2)
        kc3 = tl.load(
            ckv_ptr
            + page_idx[:, None] * stride_ckv_p
            + (3 * BLOCK_DV + offs_dv)[None, :] * stride_ckv_d,
            mask=mask_n[:, None],
            other=0.0,
        )
        acc3 = acc3 * alpha[:, None] + tl.dot(p_bf, kc3)
        m_i = m_new

    pid_m = b * num_splits + split
    base = (
        partial_acc_ptr
        + pid_m * stride_pa_pid
        + offs_h[:, None] * stride_pa_h
    )
    tl.store(base + offs_dv[None, :] * stride_pa_d, acc0)
    tl.store(base + (BLOCK_DV + offs_dv)[None, :] * stride_pa_d, acc1)
    tl.store(base + (2 * BLOCK_DV + offs_dv)[None, :] * stride_pa_d, acc2)
    tl.store(base + (3 * BLOCK_DV + offs_dv)[None, :] * stride_pa_d, acc3)
    tl.store(partial_m_ptr + pid_m * stride_pm_pid + offs_h * stride_pm_h, m_i)
    tl.store(partial_l_ptr + pid_m * stride_pm_pid + offs_h * stride_pm_h, l_i)


@triton.jit
def _mla_reduce_kernel(
    partial_acc_ptr,
    partial_m_ptr,
    partial_l_ptr,
    out_ptr,
    lse_ptr,
    stride_pa_pid,
    stride_pa_h,
    stride_pa_d,
    stride_pm_pid,
    stride_pm_h,
    stride_out_b,
    stride_out_h,
    stride_out_d,
    stride_lse_b,
    stride_lse_h,
    num_splits,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)

    m_max = tl.load(partial_m_ptr + (b * num_splits) * stride_pm_pid + h * stride_pm_h)
    for s in range(1, num_splits):
        pid_m = b * num_splits + s
        m_s = tl.load(partial_m_ptr + pid_m * stride_pm_pid + h * stride_pm_h)
        m_max = tl.maximum(m_max, m_s)

    l_sum = 0.0
    acc = tl.zeros((BLOCK_D,), tl.float32)
    for s in range(0, num_splits):
        pid_m = b * num_splits + s
        m_s = tl.load(partial_m_ptr + pid_m * stride_pm_pid + h * stride_pm_h)
        l_s = tl.load(partial_l_ptr + pid_m * stride_pm_pid + h * stride_pm_h)
        alpha = tl.where(l_s > 0.0, tl.exp2(m_s - m_max), 0.0)
        l_sum = l_sum + l_s * alpha
        acc_s = tl.load(
            partial_acc_ptr
            + pid_m * stride_pa_pid
            + h * stride_pa_h
            + offs_d * stride_pa_d
        )
        acc = acc + acc_s * alpha

    inv_l = tl.where(l_sum > 0.0, 1.0 / l_sum, 0.0)
    out = acc * inv_l
    tl.store(
        out_ptr
        + b * stride_out_b
        + h * stride_out_h
        + offs_d * stride_out_d,
        out.to(tl.bfloat16),
    )
    lse = tl.where(l_sum > 0.0, m_max + tl.log2(l_sum), -float("inf"))
    tl.store(lse_ptr + b * stride_lse_b + h * stride_lse_h, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]
    num_kv_indices = kv_indices.shape[0]

    # Check constants
    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1

    # Check constraints
    assert len_indptr == batch_size + 1

    device = q_nope.device
    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    if batch_size <= 1:
        num_splits = 8 if num_kv_indices <= 64 else 32
    elif batch_size <= 16:
        num_splits = 8 if num_kv_indices <= 4096 else 16
    else:
        num_splits = 8

    partial_acc = torch.empty(
        (batch_size * num_splits, num_qo_heads, head_dim_ckv),
        dtype=torch.float32,
        device=device,
    )
    partial_m = torch.empty(
        (batch_size * num_splits, num_qo_heads),
        dtype=torch.float32,
        device=device,
    )
    partial_l = torch.empty_like(partial_m)

    sm_scale_f = float(sm_scale)
    _mla_decode_split_kernel[(batch_size, num_splits)](
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        kv_indptr,
        kv_indices,
        partial_acc,
        partial_m,
        partial_l,
        sm_scale_f,
        q_nope.stride(0),
        q_nope.stride(1),
        q_nope.stride(2),
        q_pe.stride(0),
        q_pe.stride(1),
        q_pe.stride(2),
        ckv_cache.stride(0),
        ckv_cache.stride(2),
        kpe_cache.stride(0),
        kpe_cache.stride(2),
        partial_acc.stride(0),
        partial_acc.stride(1),
        partial_acc.stride(2),
        partial_m.stride(0),
        partial_m.stride(1),
        num_splits,
        head_dim_ckv,
        head_dim_kpe,
        BLOCK_N=32,
        BLOCK_H=16,
        BLOCK_D=512,
        BLOCK_DPE=64,
        BLOCK_K=64,
        BLOCK_DV=128,
        num_warps=8,
        num_stages=1,
    )
    _mla_reduce_kernel[(batch_size, num_qo_heads)](
        partial_acc,
        partial_m,
        partial_l,
        output,
        lse,
        partial_acc.stride(0),
        partial_acc.stride(1),
        partial_acc.stride(2),
        partial_m.stride(0),
        partial_m.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        lse.stride(0),
        lse.stride(1),
        num_splits,
        BLOCK_D=512,
        num_warps=8,
        num_stages=1,
    )
    return output, lse
