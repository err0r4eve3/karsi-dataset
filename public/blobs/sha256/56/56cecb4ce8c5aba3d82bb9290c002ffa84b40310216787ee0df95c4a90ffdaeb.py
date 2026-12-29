import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_split_kernel(
    qn_ptr, qp_ptr, ckv_ptr, kpe_ptr, indptr_ptr, idx_ptr,
    pa_ptr, pm_ptr, pl_ptr, out_ptr, lse_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_pa_b, stride_pa_s, stride_pa_h,
    stride_pm_b, stride_pm_s,
    stride_o_b, stride_o_h, stride_l_b,
    sm_scale,
    H: tl.constexpr, D_CKV: tl.constexpr, D_KPE: tl.constexpr,
    BLOCK_N: tl.constexpr, SPLIT: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    lo = tl.load(indptr_ptr + pid_b)
    hi = tl.load(indptr_ptr + pid_b + 1)
    n = hi - lo

    offs_h = tl.arange(0, H)
    offs_k = tl.arange(0, D_KPE)
    offs_n = tl.arange(0, BLOCK_N)
    offs_c = tl.arange(0, 128)
    d0 = offs_c
    d1 = 128 + offs_c
    d2 = 256 + offs_c
    d3 = 384 + offs_c

    qn_base = qn_ptr + pid_b * stride_qn_b + offs_h[:, None] * stride_qn_h
    q0 = tl.load(qn_base + d0[None, :] * stride_qn_d)
    q1 = tl.load(qn_base + d1[None, :] * stride_qn_d)
    q2 = tl.load(qn_base + d2[None, :] * stride_qn_d)
    q3 = tl.load(qn_base + d3[None, :] * stride_qn_d)
    qp = tl.load(
        qp_ptr + pid_b * stride_qp_b
        + offs_h[:, None] * stride_qp_h
        + offs_k[None, :] * stride_qp_d
    )

    m_i = tl.full([H], -float("inf"), tl.float32)
    l_i = tl.zeros([H], tl.float32)
    acc0 = tl.zeros([H, 128], tl.float32)
    acc1 = tl.zeros([H, 128], tl.float32)
    acc2 = tl.zeros([H, 128], tl.float32)
    acc3 = tl.zeros([H, 128], tl.float32)

    n_blocks = tl.cdiv(n, BLOCK_N)
    rem = tl.maximum(n_blocks - pid_s, 0)
    n_iters = (rem + SPLIT - 1) // SPLIT

    for it in range(n_iters):
        blk = pid_s + it * SPLIT
        pos = blk * BLOCK_N + offs_n
        mask_n = pos < n
        mask2 = mask_n[:, None]
        page = tl.load(idx_ptr + lo + pos, mask=mask_n, other=0)
        ckv_row = ckv_ptr + page[:, None] * stride_ckv_p
        kc = tl.load(ckv_row + d0[None, :] * stride_ckv_d, mask=mask2, other=0.0)
        qk = tl.dot(q0, tl.trans(kc))
        kc = tl.load(ckv_row + d1[None, :] * stride_ckv_d, mask=mask2, other=0.0)
        qk += tl.dot(q1, tl.trans(kc))
        kc = tl.load(ckv_row + d2[None, :] * stride_ckv_d, mask=mask2, other=0.0)
        qk += tl.dot(q2, tl.trans(kc))
        kc = tl.load(ckv_row + d3[None, :] * stride_ckv_d, mask=mask2, other=0.0)
        qk += tl.dot(q3, tl.trans(kc))
        kp = tl.load(
            kpe_ptr + page[:, None] * stride_kpe_p + offs_k[None, :] * stride_kpe_d,
            mask=mask2, other=0.0,
        )
        qk += tl.dot(qp, tl.trans(kp))
        qk = qk * (sm_scale * 1.4426950408889634)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        al2 = alpha[:, None]
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        pb = p.to(tl.bfloat16)
        kc = tl.load(ckv_row + d0[None, :] * stride_ckv_d, mask=mask2, other=0.0)
        acc0 = acc0 * al2 + tl.dot(pb, kc)
        kc = tl.load(ckv_row + d1[None, :] * stride_ckv_d, mask=mask2, other=0.0)
        acc1 = acc1 * al2 + tl.dot(pb, kc)
        kc = tl.load(ckv_row + d2[None, :] * stride_ckv_d, mask=mask2, other=0.0)
        acc2 = acc2 * al2 + tl.dot(pb, kc)
        kc = tl.load(ckv_row + d3[None, :] * stride_ckv_d, mask=mask2, other=0.0)
        acc3 = acc3 * al2 + tl.dot(pb, kc)
        m_i = m_new

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    if SPLIT == 1:
        out_base = out_ptr + pid_b * stride_o_b + offs_h[:, None] * stride_o_h
        tl.store(out_base + d0[None, :], (acc0 / l_safe[:, None]).to(tl.bfloat16))
        tl.store(out_base + d1[None, :], (acc1 / l_safe[:, None]).to(tl.bfloat16))
        tl.store(out_base + d2[None, :], (acc2 / l_safe[:, None]).to(tl.bfloat16))
        tl.store(out_base + d3[None, :], (acc3 / l_safe[:, None]).to(tl.bfloat16))
        lse_val = tl.where(l_i > 0.0, m_i + tl.log(l_safe) * 1.4426950408889634, -float("inf"))
        tl.store(lse_ptr + pid_b * stride_l_b + offs_h, lse_val)
    else:
        pa_base = pa_ptr + pid_b * stride_pa_b + pid_s * stride_pa_s + offs_h[:, None] * stride_pa_h
        tl.store(pa_base + d0[None, :], acc0)
        tl.store(pa_base + d1[None, :], acc1)
        tl.store(pa_base + d2[None, :], acc2)
        tl.store(pa_base + d3[None, :], acc3)
        pm_off = pid_b * stride_pm_b + pid_s * stride_pm_s + offs_h
        tl.store(pm_ptr + pm_off, m_i)
        tl.store(pl_ptr + pm_off, l_i)


@triton.jit
def _mla_combine_kernel(
    pa_ptr, pm_ptr, pl_ptr, out_ptr, lse_ptr,
    stride_pa_b, stride_pa_s, stride_pa_h,
    stride_pm_b, stride_pm_s,
    stride_o_b, stride_o_h,
    stride_l_b,
    D_CKV: tl.constexpr, SPLIT: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs = tl.arange(0, D_CKV)
    m = -float("inf")
    l = 0.0
    acc = tl.zeros([D_CKV], tl.float32)
    for s in range(SPLIT):
        pm_off = pid_b * stride_pm_b + s * stride_pm_s + pid_h
        ms = tl.load(pm_ptr + pm_off)
        ls = tl.load(pl_ptr + pm_off)
        a = tl.load(pa_ptr + pid_b * stride_pa_b + s * stride_pa_s + pid_h * stride_pa_h + offs)
        m_new = tl.maximum(m, ms)
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp2(m - m_safe)
        beta = tl.exp2(ms - m_safe)
        acc = acc * alpha + a * beta
        l = l * alpha + ls * beta
        m = m_new
    l_safe = tl.where(l > 0.0, l, 1.0)
    out = acc / l_safe
    tl.store(out_ptr + pid_b * stride_o_b + pid_h * stride_o_h + offs, out.to(tl.bfloat16))
    lse_val = tl.where(l > 0.0, m + tl.log(l_safe) * 1.4426950408889634, -float("inf"))
    tl.store(lse_ptr + pid_b * stride_l_b + pid_h, lse_val)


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
    assert len_indptr == batch_size + 1

    device = q_nope.device

    BLOCK_N = 128
    nblocks_total = max(1, (num_kv_indices + BLOCK_N - 1) // BLOCK_N)
    avg_blocks = max(1, (nblocks_total + batch_size - 1) // max(batch_size, 1))
    target = (96 + batch_size - 1) // batch_size
    split = max(1, min(16, target, avg_blocks, nblocks_total))

    part_acc = torch.empty(
        (batch_size, split, num_qo_heads, head_dim_ckv), dtype=torch.float32, device=device
    )
    part_m = torch.empty((batch_size, split, num_qo_heads), dtype=torch.float32, device=device)
    part_l = torch.empty((batch_size, split, num_qo_heads), dtype=torch.float32, device=device)
    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    _mla_split_kernel[(batch_size, split)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        part_acc, part_m, part_l, output, lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
        part_m.stride(0), part_m.stride(1),
        output.stride(0), output.stride(1), lse.stride(0),
        sm_scale,
        H=num_qo_heads, D_CKV=head_dim_ckv, D_KPE=head_dim_kpe,
        BLOCK_N=BLOCK_N, SPLIT=split,
        num_warps=8, num_stages=1,
    )
    if split > 1:
        _mla_combine_kernel[(batch_size, num_qo_heads)](
            part_acc, part_m, part_l, output, lse,
            part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
            part_m.stride(0), part_m.stride(1),
            output.stride(0), output.stride(1),
            lse.stride(0),
            D_CKV=head_dim_ckv, SPLIT=split,
            num_warps=4,
        )
    return output, lse
