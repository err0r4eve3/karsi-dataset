import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    Q_NOPE, Q_PE, CKV, KPE, IND_PTR, INDICES,
    OUT, LSE, PART_ACC, PART_M, PART_L,
    sm_scale_log2,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_o_b, stride_o_h, stride_o_d,
    stride_l_b, stride_l_h,
    stride_pa_b, stride_pa_s, stride_pa_h, stride_pa_d,
    stride_pm_b, stride_pm_s, stride_pm_h,
    stride_pl_b, stride_pl_s, stride_pl_h,
    NUM_HEADS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    WRITE_PARTIAL: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // NUM_SPLITS
    s = pid % NUM_SPLITS

    start = tl.load(IND_PTR + b)
    end = tl.load(IND_PTR + b + 1)
    L = end - start

    num_blocks = (L + BLOCK_N - 1) // BLOCK_N
    blocks_per_split = (num_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    j_start = s * blocks_per_split
    j_end = tl.minimum(j_start + blocks_per_split, num_blocks)
    j_end = tl.maximum(j_end, j_start)

    offs_h = tl.arange(0, NUM_HEADS)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    offs_p = tl.arange(0, 64)
    d0 = offs_d
    d1 = BLOCK_D + offs_d
    d2 = 2 * BLOCK_D + offs_d
    d3 = 3 * BLOCK_D + offs_d

    m_i = tl.full([NUM_HEADS], float("-inf"), tl.float32)
    l_i = tl.zeros([NUM_HEADS], tl.float32)
    acc0 = tl.zeros([NUM_HEADS, BLOCK_D], tl.float32)
    acc1 = tl.zeros([NUM_HEADS, BLOCK_D], tl.float32)
    acc2 = tl.zeros([NUM_HEADS, BLOCK_D], tl.float32)
    acc3 = tl.zeros([NUM_HEADS, BLOCK_D], tl.float32)

    q_row_base = b * stride_qn_b + offs_h[:, None] * stride_qn_h
    qp_row_base = b * stride_qp_b + offs_h[:, None] * stride_qp_h

    for j in range(j_start, j_end):
        tok = j * BLOCK_N + offs_n
        mask = tok < L
        idx = tl.load(INDICES + start + tok, mask=mask, other=0).to(tl.int64)
        idx2 = idx[:, None]
        kv_mask = mask[:, None]

        qk = tl.zeros([NUM_HEADS, BLOCK_N], tl.float32)
        k0 = tl.load(CKV + idx2 * stride_ckv_p + d0[None, :] * stride_ckv_d, mask=kv_mask, other=0.0)
        q0 = tl.load(Q_NOPE + q_row_base + d0[None, :] * stride_qn_d)
        qk = tl.dot(q0, tl.trans(k0), qk)
        k1 = tl.load(CKV + idx2 * stride_ckv_p + d1[None, :] * stride_ckv_d, mask=kv_mask, other=0.0)
        q1 = tl.load(Q_NOPE + q_row_base + d1[None, :] * stride_qn_d)
        qk = tl.dot(q1, tl.trans(k1), qk)
        k2 = tl.load(CKV + idx2 * stride_ckv_p + d2[None, :] * stride_ckv_d, mask=kv_mask, other=0.0)
        q2 = tl.load(Q_NOPE + q_row_base + d2[None, :] * stride_qn_d)
        qk = tl.dot(q2, tl.trans(k2), qk)
        k3 = tl.load(CKV + idx2 * stride_ckv_p + d3[None, :] * stride_ckv_d, mask=kv_mask, other=0.0)
        q3 = tl.load(Q_NOPE + q_row_base + d3[None, :] * stride_qn_d)
        qk = tl.dot(q3, tl.trans(k3), qk)
        kp = tl.load(KPE + idx2 * stride_kpe_p + offs_p[None, :] * stride_kpe_d, mask=kv_mask, other=0.0)
        qp = tl.load(Q_PE + qp_row_base + offs_p[None, :] * stride_qp_d)
        qk = tl.dot(qp, tl.trans(kp), qk)

        qk = qk * sm_scale_log2
        qk = tl.where(mask[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        acc2 = acc2 * alpha[:, None]
        acc3 = acc3 * alpha[:, None]

        p_bf = p.to(tl.bfloat16)
        v0 = tl.load(CKV + idx2 * stride_ckv_p + d0[None, :] * stride_ckv_d, mask=kv_mask, other=0.0)
        acc0 = tl.dot(p_bf, v0, acc0)
        v1 = tl.load(CKV + idx2 * stride_ckv_p + d1[None, :] * stride_ckv_d, mask=kv_mask, other=0.0)
        acc1 = tl.dot(p_bf, v1, acc1)
        v2 = tl.load(CKV + idx2 * stride_ckv_p + d2[None, :] * stride_ckv_d, mask=kv_mask, other=0.0)
        acc2 = tl.dot(p_bf, v2, acc2)
        v3 = tl.load(CKV + idx2 * stride_ckv_p + d3[None, :] * stride_ckv_d, mask=kv_mask, other=0.0)
        acc3 = tl.dot(p_bf, v3, acc3)

    if WRITE_PARTIAL:
        pa_base = b * stride_pa_b + s * stride_pa_s + offs_h[:, None] * stride_pa_h
        tl.store(PART_ACC + pa_base + d0[None, :] * stride_pa_d, acc0)
        tl.store(PART_ACC + pa_base + d1[None, :] * stride_pa_d, acc1)
        tl.store(PART_ACC + pa_base + d2[None, :] * stride_pa_d, acc2)
        tl.store(PART_ACC + pa_base + d3[None, :] * stride_pa_d, acc3)
        pm_base = b * stride_pm_b + s * stride_pm_s + offs_h * stride_pm_h
        tl.store(PART_M + pm_base, m_i)
        pl_base = b * stride_pl_b + s * stride_pl_s + offs_h * stride_pl_h
        tl.store(PART_L + pl_base, l_i)
    else:
        has = l_i > 0
        l_safe = tl.where(has, l_i, 1.0)
        inv = tl.where(has, 1.0 / l_safe, 0.0)
        o_base = b * stride_o_b + offs_h[:, None] * stride_o_h
        tl.store(OUT + o_base + d0[None, :] * stride_o_d, (acc0 * inv[:, None]).to(tl.bfloat16))
        tl.store(OUT + o_base + d1[None, :] * stride_o_d, (acc1 * inv[:, None]).to(tl.bfloat16))
        tl.store(OUT + o_base + d2[None, :] * stride_o_d, (acc2 * inv[:, None]).to(tl.bfloat16))
        tl.store(OUT + o_base + d3[None, :] * stride_o_d, (acc3 * inv[:, None]).to(tl.bfloat16))
        lse_vals = tl.where(has, m_i + tl.log2(l_safe), float("-inf"))
        tl.store(LSE + b * stride_l_b + offs_h * stride_l_h, lse_vals)


@triton.jit
def _mla_combine_kernel(
    PART_ACC, PART_M, PART_L, OUT, LSE,
    stride_pa_b, stride_pa_s, stride_pa_h, stride_pa_d,
    stride_pm_b, stride_pm_s, stride_pm_h,
    stride_pl_b, stride_pl_s, stride_pl_h,
    stride_o_b, stride_o_h, stride_o_d,
    stride_l_b, stride_l_h,
    D_NOPE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // 16
    h = pid % 16
    offs_d = tl.arange(0, D_NOPE)

    m = tl.load(PART_M + b * stride_pm_b + h * stride_pm_h)
    for s in range(1, NUM_SPLITS):
        ms = tl.load(PART_M + b * stride_pm_b + s * stride_pm_s + h * stride_pm_h)
        m = tl.maximum(m, ms)

    m_use = tl.where(m == float("-inf"), 0.0, m)
    l = 0.0
    acc = tl.zeros([D_NOPE], tl.float32)
    for s in range(NUM_SPLITS):
        ms = tl.load(PART_M + b * stride_pm_b + s * stride_pm_s + h * stride_pm_h)
        ls = tl.load(PART_L + b * stride_pl_b + s * stride_pl_s + h * stride_pl_h)
        w = tl.exp2(ms - m_use)
        l = l + w * ls
        av = tl.load(PART_ACC + b * stride_pa_b + s * stride_pa_s + h * stride_pa_h + offs_d * stride_pa_d)
        acc = acc + av * w

    has = l > 0.0
    l_safe = tl.where(has, l, 1.0)
    inv = tl.where(has, 1.0 / l_safe, 0.0)
    tl.store(OUT + b * stride_o_b + h * stride_o_h + offs_d * stride_o_d, (acc * inv).to(tl.bfloat16))
    lse_v = tl.where(has, m + tl.log2(l_safe), float("-inf"))
    tl.store(LSE + b * stride_l_b + h * stride_l_h, lse_v)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1

    device = q_nope.device
    num_kv_indices = kv_indices.shape[0]

    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    sm_scale_log2 = float(sm_scale) * 1.4426950408889634

    NUM_HEADS = 16
    D_NOPE = 512
    BLOCK_N = 64
    BLOCK_D = 128

    max_splits = (num_kv_indices + batch_size * BLOCK_N - 1) // (batch_size * BLOCK_N)
    if max_splits < 1:
        max_splits = 1
    target_splits = (192 + batch_size - 1) // batch_size
    num_splits = min(target_splits, max_splits, 32)
    if num_splits < 1:
        num_splits = 1

    if num_splits > 1:
        part_acc = torch.empty(
            (batch_size, num_splits, NUM_HEADS, D_NOPE), dtype=torch.float32, device=device
        )
        part_m = torch.empty(
            (batch_size, num_splits, NUM_HEADS), dtype=torch.float32, device=device
        )
        part_l = torch.empty(
            (batch_size, num_splits, NUM_HEADS), dtype=torch.float32, device=device
        )
        write_partial = True
        pa_strides = (
            part_acc.stride(0), part_acc.stride(1), part_acc.stride(2), part_acc.stride(3),
            part_m.stride(0), part_m.stride(1), part_m.stride(2),
            part_l.stride(0), part_l.stride(1), part_l.stride(2),
        )
    else:
        part_acc = output
        part_m = lse
        part_l = lse
        write_partial = False
        pa_strides = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    _mla_decode_kernel[(batch_size * num_splits,)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse, part_acc, part_m, part_l,
        sm_scale_log2,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        pa_strides[0], pa_strides[1], pa_strides[2], pa_strides[3],
        pa_strides[4], pa_strides[5], pa_strides[6],
        pa_strides[7], pa_strides[8], pa_strides[9],
        NUM_HEADS=NUM_HEADS,
        BLOCK_D=BLOCK_D,
        BLOCK_N=BLOCK_N,
        NUM_SPLITS=num_splits,
        WRITE_PARTIAL=write_partial,
        num_warps=4,
        num_stages=1,
    )

    if num_splits > 1:
        _mla_combine_kernel[(batch_size * NUM_HEADS,)](
            part_acc, part_m, part_l, output, lse,
            part_acc.stride(0), part_acc.stride(1), part_acc.stride(2), part_acc.stride(3),
            part_m.stride(0), part_m.stride(1), part_m.stride(2),
            part_l.stride(0), part_l.stride(1), part_l.stride(2),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            D_NOPE=D_NOPE,
            NUM_SPLITS=num_splits,
            num_warps=4,
            num_stages=1,
        )

    return output, lse
