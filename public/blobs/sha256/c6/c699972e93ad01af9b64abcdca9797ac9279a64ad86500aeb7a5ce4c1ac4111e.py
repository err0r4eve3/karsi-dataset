# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM, monotonic physical thresholds).
import torch
import triton
import triton.language as tl

# --- Specialist v0 (mla_paged_decode-wave3a-s0004) ---
@triton.jit
def spec_v0_mla_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, indices_ptr,
    out_ptr, lse_ptr, part_out_ptr, part_m_ptr, part_l_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_h, stride_ckv_d,
    stride_kpe_p, stride_kpe_h, stride_kpe_d,
    stride_indptr, stride_indices,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    stride_po_b, stride_po_s, stride_po_h, stride_po_d,
    stride_pm_b, stride_pm_s, stride_pm_h,
    stride_pl_b, stride_pl_s, stride_pl_h,
    sm_scale_log2,
    SPLIT: tl.constexpr,
    IS_SPLIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D_CKV: tl.constexpr,
    D_KPE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    page_beg = tl.load(indptr_ptr + pid_b * stride_indptr)
    page_end = tl.load(indptr_ptr + (pid_b + 1) * stride_indptr)
    L = page_end - page_beg
    n_blocks = (L + BLOCK_N - 1) // BLOCK_N
    if IS_SPLIT:
        blocks_per_split = (n_blocks + SPLIT - 1) // SPLIT
        blk_start = pid_s * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, n_blocks)
    else:
        blk_start = 0
        blk_end = n_blocks

    offs_h = tl.arange(0, BLOCK_H)
    offs_dn = tl.arange(0, D_CKV)
    offs_dp = tl.arange(0, D_KPE)

    ptr_qn = (
        q_nope_ptr
        + pid_b * stride_qn_b
        + offs_h[:, None] * stride_qn_h
        + offs_dn[None, :] * stride_qn_d
    )
    qn = tl.load(ptr_qn)
    ptr_qp = (
        q_pe_ptr
        + pid_b * stride_qp_b
        + offs_h[:, None] * stride_qp_h
        + offs_dp[None, :] * stride_qp_d
    )
    qp = tl.load(ptr_qp)

    m = tl.full([BLOCK_H], -float("inf"), tl.float32)
    l = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, D_CKV], tl.float32)

    for blk in range(blk_start, blk_end):
        pos = blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = pos < L
        tok = tl.load(
            indices_ptr + (page_beg + pos) * stride_indices,
            mask=mask_n,
            other=0,
        ).to(tl.int64)
        ptr_k = (
            ckv_ptr
            + tok[:, None] * stride_ckv_p
            + offs_dn[None, :] * stride_ckv_d
        )
        k = tl.load(ptr_k, mask=mask_n[:, None], other=0.0)
        ptr_kp = (
            kpe_ptr
            + tok[:, None] * stride_kpe_p
            + offs_dp[None, :] * stride_kpe_d
        )
        kp = tl.load(ptr_kp, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(qn, tl.trans(k)) + tl.dot(qp, tl.trans(kp))
        qk = qk * sm_scale_log2
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_new = tl.maximum(m, tl.max(qk, axis=1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        p_bf = p.to(tl.bfloat16)
        acc = tl.dot(p_bf, k, acc=acc)
        m = m_new

    if IS_SPLIT:
        ptr_po = (
            part_out_ptr
            + pid_b * stride_po_b
            + pid_s * stride_po_s
            + offs_h[:, None] * stride_po_h
            + offs_dn[None, :] * stride_po_d
        )
        tl.store(ptr_po, acc)
        ptr_pm = (
            part_m_ptr
            + pid_b * stride_pm_b
            + pid_s * stride_pm_s
            + offs_h * stride_pm_h
        )
        tl.store(ptr_pm, m)
        ptr_pl = (
            part_l_ptr
            + pid_b * stride_pl_b
            + pid_s * stride_pl_s
            + offs_h * stride_pl_h
        )
        tl.store(ptr_pl, l)
    else:
        safe_l = tl.where(l > 0.0, l, 1.0)
        valid = l > 0.0
        out = tl.where(valid[:, None], acc / safe_l[:, None], 0.0).to(tl.bfloat16)
        ptr_out = (
            out_ptr
            + pid_b * stride_out_b
            + offs_h[:, None] * stride_out_h
            + offs_dn[None, :] * stride_out_d
        )
        tl.store(ptr_out, out)
        lse = tl.where(valid, m + tl.log2(safe_l), -float("inf"))
        ptr_lse = lse_ptr + pid_b * stride_lse_b + offs_h * stride_lse_h
        tl.store(ptr_lse, lse)


@triton.jit
def spec_v0_combine_kernel(
    part_out_ptr, part_m_ptr, part_l_ptr, out_ptr, lse_ptr,
    stride_po_b, stride_po_s, stride_po_h, stride_po_d,
    stride_pm_b, stride_pm_s, stride_pm_h,
    stride_pl_b, stride_pl_s, stride_pl_h,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    SPLIT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    D_CKV: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_h = tl.arange(0, BLOCK_H)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D_CKV

    m_glob = tl.full([BLOCK_H], -float("inf"), tl.float32)
    for s in tl.static_range(SPLIT):
        pm = tl.load(
            part_m_ptr
            + pid_b * stride_pm_b
            + s * stride_pm_s
            + offs_h * stride_pm_h
        )
        m_glob = tl.maximum(m_glob, pm)

    l_glob = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_D], tl.float32)
    for s in tl.static_range(SPLIT):
        pm = tl.load(
            part_m_ptr
            + pid_b * stride_pm_b
            + s * stride_pm_s
            + offs_h * stride_pm_h
        )
        pl = tl.load(
            part_l_ptr
            + pid_b * stride_pl_b
            + s * stride_pl_s
            + offs_h * stride_pl_h
        )
        valid = pm > -float("inf")
        w = tl.where(valid, tl.exp2(pm - m_glob), 0.0)
        l_glob = l_glob + w * pl
        po = tl.load(
            part_out_ptr
            + pid_b * stride_po_b
            + s * stride_po_s
            + offs_h[:, None] * stride_po_h
            + offs_d[None, :] * stride_po_d,
            mask=mask_d[None, :],
            other=0.0,
        )
        acc = acc + w[:, None] * po

    safe_l = tl.where(l_glob > 0.0, l_glob, 1.0)
    valid_h = l_glob > 0.0
    out = tl.where(valid_h[:, None], acc / safe_l[:, None], 0.0).to(tl.bfloat16)
    ptr_out = (
        out_ptr
        + pid_b * stride_out_b
        + offs_h[:, None] * stride_out_h
        + offs_d[None, :] * stride_out_d
    )
    tl.store(ptr_out, out, mask=mask_d[None, :])
    if pid_d == 0:
        lse = tl.where(valid_h, m_glob + tl.log2(safe_l), -float("inf"))
        ptr_lse = lse_ptr + pid_b * stride_lse_b + offs_h * stride_lse_h
        tl.store(ptr_lse, lse)


@torch.no_grad()
def bucket_variant0_run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    num_kv_indices = kv_indices.shape[0]
    device = q_nope.device

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert ckv_cache.shape[1] == 1
    assert kv_indptr.shape[0] == batch_size + 1

    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty(
        (batch_size, num_qo_heads), dtype=torch.float32, device=device
    )

    if batch_size == 1:
        split = 1 if num_kv_indices <= 64 else 16
    elif batch_size <= 16:
        split = 4
    else:
        split = 1

    sm_scale_log2 = float(sm_scale) * 1.4426950408889634
    BLOCK_N = 16
    BLOCK_H = 16
    D_CKV = 512
    D_KPE = 64

    if split == 1:
        spec_v0_mla_decode_kernel[(batch_size, 1)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            output, lse, output, lse, lse,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            0, 0, 0, 0,
            0, 0, 0,
            0, 0, 0,
            sm_scale_log2,
            SPLIT=1, IS_SPLIT=False,
            BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H, D_CKV=D_CKV, D_KPE=D_KPE,
            num_warps=8, num_stages=1,
        )
    else:
        part_out = torch.empty(
            (batch_size, split, num_qo_heads, head_dim_ckv),
            dtype=torch.float32, device=device,
        )
        part_m = torch.empty(
            (batch_size, split, num_qo_heads), dtype=torch.float32, device=device
        )
        part_l = torch.empty(
            (batch_size, split, num_qo_heads), dtype=torch.float32, device=device
        )
        spec_v0_mla_decode_kernel[(batch_size, split)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            output, lse, part_out, part_m, part_l,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            part_out.stride(0), part_out.stride(1), part_out.stride(2), part_out.stride(3),
            part_m.stride(0), part_m.stride(1), part_m.stride(2),
            part_l.stride(0), part_l.stride(1), part_l.stride(2),
            sm_scale_log2,
            SPLIT=split, IS_SPLIT=True,
            BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H, D_CKV=D_CKV, D_KPE=D_KPE,
            num_warps=8, num_stages=1,
        )
        BLOCK_D = 64
        grid_d = triton.cdiv(head_dim_ckv, BLOCK_D)
        spec_v0_combine_kernel[(batch_size, grid_d)](
            part_out, part_m, part_l, output, lse,
            part_out.stride(0), part_out.stride(1), part_out.stride(2), part_out.stride(3),
            part_m.stride(0), part_m.stride(1), part_m.stride(2),
            part_l.stride(0), part_l.stride(1), part_l.stride(2),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            SPLIT=split, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D, D_CKV=D_CKV,
            num_warps=4, num_stages=1,
        )

    return output, lse

# --- Specialist v1 (mla_paged_decode-wave3a-s0002) ---
@triton.jit
def spec_v1_mla_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, indices_ptr,
    out_ptr, lse_ptr, part_out_ptr, part_m_ptr, part_l_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_h, stride_ckv_d,
    stride_kpe_p, stride_kpe_h, stride_kpe_d,
    stride_indptr, stride_indices,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    stride_po_b, stride_po_s, stride_po_h, stride_po_d,
    stride_pm_b, stride_pm_s, stride_pm_h,
    stride_pl_b, stride_pl_s, stride_pl_h,
    sm_scale_log2,
    SPLIT: tl.constexpr,
    IS_SPLIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D_CKV: tl.constexpr,
    D_KPE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    page_beg = tl.load(indptr_ptr + pid_b * stride_indptr)
    page_end = tl.load(indptr_ptr + (pid_b + 1) * stride_indptr)
    L = page_end - page_beg
    n_blocks = (L + BLOCK_N - 1) // BLOCK_N
    if IS_SPLIT:
        blocks_per_split = (n_blocks + SPLIT - 1) // SPLIT
        blk_start = pid_s * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, n_blocks)
    else:
        blk_start = 0
        blk_end = n_blocks

    offs_h = tl.arange(0, BLOCK_H)
    offs_dn = tl.arange(0, D_CKV)
    offs_dp = tl.arange(0, D_KPE)

    ptr_qn = (
        q_nope_ptr
        + pid_b * stride_qn_b
        + offs_h[:, None] * stride_qn_h
        + offs_dn[None, :] * stride_qn_d
    )
    qn = tl.load(ptr_qn)
    ptr_qp = (
        q_pe_ptr
        + pid_b * stride_qp_b
        + offs_h[:, None] * stride_qp_h
        + offs_dp[None, :] * stride_qp_d
    )
    qp = tl.load(ptr_qp)

    m = tl.full([BLOCK_H], -float("inf"), tl.float32)
    l = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, D_CKV], tl.float32)

    for blk in range(blk_start, blk_end):
        pos = blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = pos < L
        tok = tl.load(
            indices_ptr + (page_beg + pos) * stride_indices,
            mask=mask_n,
            other=0,
        ).to(tl.int64)
        ptr_k = (
            ckv_ptr
            + tok[:, None] * stride_ckv_p
            + offs_dn[None, :] * stride_ckv_d
        )
        k = tl.load(ptr_k, mask=mask_n[:, None], other=0.0)
        ptr_kp = (
            kpe_ptr
            + tok[:, None] * stride_kpe_p
            + offs_dp[None, :] * stride_kpe_d
        )
        kp = tl.load(ptr_kp, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(qn, tl.trans(k)) + tl.dot(qp, tl.trans(kp))
        qk = qk * sm_scale_log2
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_new = tl.maximum(m, tl.max(qk, axis=1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        p_bf = p.to(tl.bfloat16)
        acc = tl.dot(p_bf, k, acc=acc)
        m = m_new

    if IS_SPLIT:
        ptr_po = (
            part_out_ptr
            + pid_b * stride_po_b
            + pid_s * stride_po_s
            + offs_h[:, None] * stride_po_h
            + offs_dn[None, :] * stride_po_d
        )
        tl.store(ptr_po, acc)
        ptr_pm = (
            part_m_ptr
            + pid_b * stride_pm_b
            + pid_s * stride_pm_s
            + offs_h * stride_pm_h
        )
        tl.store(ptr_pm, m)
        ptr_pl = (
            part_l_ptr
            + pid_b * stride_pl_b
            + pid_s * stride_pl_s
            + offs_h * stride_pl_h
        )
        tl.store(ptr_pl, l)
    else:
        safe_l = tl.where(l > 0.0, l, 1.0)
        valid = l > 0.0
        out = tl.where(valid[:, None], acc / safe_l[:, None], 0.0).to(tl.bfloat16)
        ptr_out = (
            out_ptr
            + pid_b * stride_out_b
            + offs_h[:, None] * stride_out_h
            + offs_dn[None, :] * stride_out_d
        )
        tl.store(ptr_out, out)
        lse = tl.where(valid, m + tl.log2(safe_l), -float("inf"))
        ptr_lse = lse_ptr + pid_b * stride_lse_b + offs_h * stride_lse_h
        tl.store(ptr_lse, lse)


@triton.jit
def spec_v1_combine_kernel(
    part_out_ptr, part_m_ptr, part_l_ptr, out_ptr, lse_ptr,
    stride_po_b, stride_po_s, stride_po_h, stride_po_d,
    stride_pm_b, stride_pm_s, stride_pm_h,
    stride_pl_b, stride_pl_s, stride_pl_h,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    SPLIT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    D_CKV: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_h = tl.arange(0, BLOCK_H)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D_CKV

    m_glob = tl.full([BLOCK_H], -float("inf"), tl.float32)
    for s in tl.static_range(SPLIT):
        pm = tl.load(
            part_m_ptr
            + pid_b * stride_pm_b
            + s * stride_pm_s
            + offs_h * stride_pm_h
        )
        m_glob = tl.maximum(m_glob, pm)

    l_glob = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_D], tl.float32)
    for s in tl.static_range(SPLIT):
        pm = tl.load(
            part_m_ptr
            + pid_b * stride_pm_b
            + s * stride_pm_s
            + offs_h * stride_pm_h
        )
        pl = tl.load(
            part_l_ptr
            + pid_b * stride_pl_b
            + s * stride_pl_s
            + offs_h * stride_pl_h
        )
        valid = pm > -float("inf")
        w = tl.where(valid, tl.exp2(pm - m_glob), 0.0)
        l_glob = l_glob + w * pl
        po = tl.load(
            part_out_ptr
            + pid_b * stride_po_b
            + s * stride_po_s
            + offs_h[:, None] * stride_po_h
            + offs_d[None, :] * stride_po_d,
            mask=mask_d[None, :],
            other=0.0,
        )
        acc = acc + w[:, None] * po

    safe_l = tl.where(l_glob > 0.0, l_glob, 1.0)
    valid_h = l_glob > 0.0
    out = tl.where(valid_h[:, None], acc / safe_l[:, None], 0.0).to(tl.bfloat16)
    ptr_out = (
        out_ptr
        + pid_b * stride_out_b
        + offs_h[:, None] * stride_out_h
        + offs_d[None, :] * stride_out_d
    )
    tl.store(ptr_out, out, mask=mask_d[None, :])
    if pid_d == 0:
        lse = tl.where(valid_h, m_glob + tl.log2(safe_l), -float("inf"))
        ptr_lse = lse_ptr + pid_b * stride_lse_b + offs_h * stride_lse_h
        tl.store(ptr_lse, lse)


@torch.no_grad()
def bucket_variant1_run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    num_kv_indices = kv_indices.shape[0]
    device = q_nope.device

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert ckv_cache.shape[1] == 1
    assert kv_indptr.shape[0] == batch_size + 1

    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty(
        (batch_size, num_qo_heads), dtype=torch.float32, device=device
    )

    if batch_size == 1:
        split = 1 if num_kv_indices <= 64 else 16
    elif batch_size <= 16:
        split = 4
    else:
        split = 1

    sm_scale_log2 = float(sm_scale) * 1.4426950408889634
    BLOCK_N = 16
    BLOCK_H = 16
    D_CKV = 512
    D_KPE = 64

    if split == 1:
        spec_v1_mla_decode_kernel[(batch_size, 1)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            output, lse, output, lse, lse,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            0, 0, 0, 0,
            0, 0, 0,
            0, 0, 0,
            sm_scale_log2,
            SPLIT=1, IS_SPLIT=False,
            BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H, D_CKV=D_CKV, D_KPE=D_KPE,
            num_warps=4, num_stages=1,
        )
    else:
        part_out = torch.empty(
            (batch_size, split, num_qo_heads, head_dim_ckv),
            dtype=torch.float32, device=device,
        )
        part_m = torch.empty(
            (batch_size, split, num_qo_heads), dtype=torch.float32, device=device
        )
        part_l = torch.empty(
            (batch_size, split, num_qo_heads), dtype=torch.float32, device=device
        )
        spec_v1_mla_decode_kernel[(batch_size, split)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            output, lse, part_out, part_m, part_l,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            part_out.stride(0), part_out.stride(1), part_out.stride(2), part_out.stride(3),
            part_m.stride(0), part_m.stride(1), part_m.stride(2),
            part_l.stride(0), part_l.stride(1), part_l.stride(2),
            sm_scale_log2,
            SPLIT=split, IS_SPLIT=True,
            BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H, D_CKV=D_CKV, D_KPE=D_KPE,
            num_warps=4, num_stages=1,
        )
        BLOCK_D = 64
        grid_d = triton.cdiv(head_dim_ckv, BLOCK_D)
        spec_v1_combine_kernel[(batch_size, grid_d)](
            part_out, part_m, part_l, output, lse,
            part_out.stride(0), part_out.stride(1), part_out.stride(2), part_out.stride(3),
            part_m.stride(0), part_m.stride(1), part_m.stride(2),
            part_l.stride(0), part_l.stride(1), part_l.stride(2),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            SPLIT=split, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D, D_CKV=D_CKV,
            num_warps=4, num_stages=1,
        )

    return output, lse

BUCKET_NUMEL_THRESHOLDS = (
    (570059070, 0),
    (570429826, 1),
)

def select_bucket_slot(args, kwargs) -> int:
    numel = 0
    for a in args:
        if torch.is_tensor(a):
            numel += a.numel()
    if numel == 0 and kwargs:
        for a in kwargs.values():
            if torch.is_tensor(a):
                numel += a.numel()
    if numel <= 570059070:
        return 0
    if numel <= 570429826:
        return 1
    return 0

def run(*args, **kwargs):
    slot = select_bucket_slot(args, kwargs)
    if slot == 1:
        return bucket_variant1_run(*args, **kwargs)
    return bucket_variant0_run(*args, **kwargs)
