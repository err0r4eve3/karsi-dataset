import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_split_kernel(
    qn_ptr, qp_ptr, ckc_ptr, kpc_ptr, indptr_ptr, indices_ptr,
    out_ptr, lse_ptr, po_ptr, plse_ptr,
    sm_scale,
    stride_qnb, stride_qnh, stride_qnd,
    stride_qpb, stride_qph, stride_qpd,
    stride_ckp, stride_ckd,
    stride_kpp, stride_kpd,
    stride_indptr, stride_ind,
    stride_ob, stride_oh, stride_od,
    stride_lsb, stride_lsh,
    stride_pob, stride_pos, stride_poh, stride_pod,
    stride_plb, stride_pls, stride_plh,
    num_splits,
    HEAD_DIM_CKV: tl.constexpr,
    HEAD_DIM_KPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, HEAD_DIM_CKV)
    offs_p = tl.arange(0, HEAD_DIM_KPE)

    qn_ptrs = qn_ptr + pid_b * stride_qnb + offs_h[:, None] * stride_qnh + offs_d[None, :] * stride_qnd
    qn = tl.load(qn_ptrs)
    qp_ptrs = qp_ptr + pid_b * stride_qpb + offs_h[:, None] * stride_qph + offs_p[None, :] * stride_qpd
    qp = tl.load(qp_ptrs)

    beg = tl.load(indptr_ptr + pid_b * stride_indptr).to(tl.int64)
    end = tl.load(indptr_ptr + (pid_b + 1) * stride_indptr).to(tl.int64)
    L = end - beg

    num_blocks = (L + BLOCK_N - 1) // BLOCK_N
    cnt = tl.where(num_blocks > pid_s, (num_blocks - pid_s + num_splits - 1) // num_splits, 0)

    m_i = tl.full([BLOCK_H], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM_CKV], tl.float32)

    scale2 = sm_scale * 1.4426950408889634

    for it in range(0, cnt):
        bi = pid_s + it * num_splits
        offs_n = bi * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < L
        page_idx = tl.load(indices_ptr + (beg + offs_n) * stride_ind, mask=mask_n, other=0).to(tl.int64)

        kc_ptrs = ckc_ptr + page_idx[:, None] * stride_ckp + offs_d[None, :] * stride_ckd
        kc = tl.load(kc_ptrs, mask=mask_n[:, None], other=0.0)
        kp_ptrs = kpc_ptr + page_idx[:, None] * stride_kpp + offs_p[None, :] * stride_kpd
        kp = tl.load(kp_ptrs, mask=mask_n[:, None], other=0.0)

        logits = tl.dot(qn, tl.trans(kc), out_dtype=tl.float32)
        logits += tl.dot(qp, tl.trans(kp), out_dtype=tl.float32)
        logits = logits * scale2
        logits = tl.where(mask_n[None, :], logits, -float("inf"))

        block_max = tl.max(logits, axis=1)
        m_new = tl.maximum(m_i, block_max)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(logits - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(tl.bfloat16), kc, out_dtype=tl.float32)
        m_i = m_new

    l_safe = tl.where(l_i > 0, l_i, 1.0)
    acc_n = acc / l_safe[:, None]
    lse2 = tl.where(l_i > 0, m_i + tl.log2(l_safe), -float("inf"))

    if SPLIT:
        po_ptrs = po_ptr + pid_b * stride_pob + pid_s * stride_pos + offs_h[:, None] * stride_poh + offs_d[None, :] * stride_pod
        tl.store(po_ptrs, acc_n)
        plse_ptrs = plse_ptr + pid_b * stride_plb + pid_s * stride_pls + offs_h * stride_plh
        tl.store(plse_ptrs, lse2)
    else:
        out_ptrs = out_ptr + pid_b * stride_ob + offs_h[:, None] * stride_oh + offs_d[None, :] * stride_od
        tl.store(out_ptrs, acc_n.to(tl.bfloat16))
        lse_ptrs = lse_ptr + pid_b * stride_lsb + offs_h * stride_lsh
        tl.store(lse_ptrs, lse2)


@triton.jit
def _mla_decode_combine_kernel(
    po_ptr, plse_ptr, out_ptr, lse_ptr,
    stride_pob, stride_pos, stride_poh, stride_pod,
    stride_plb, stride_pls, stride_plh,
    stride_ob, stride_oh, stride_od,
    stride_lsb, stride_lsh,
    num_splits,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM_CKV: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // NUM_HEADS
    h = pid % NUM_HEADS

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < num_splits
    lse_ptrs = plse_ptr + b * stride_plb + offs_s * stride_pls + h * stride_plh
    lse_s = tl.load(lse_ptrs, mask=mask_s, other=-float("inf"))
    m = tl.max(lse_s, axis=0)
    m_safe = tl.where(m == -float("inf"), 0.0, m)
    w = tl.exp2(lse_s - m_safe)
    l_tot = tl.sum(w, axis=0)
    l_safe = tl.where(l_tot > 0, l_tot, 1.0)

    for c in range(0, HEAD_DIM_CKV // BLOCK_D):
        offs_d = c * BLOCK_D + tl.arange(0, BLOCK_D)
        po_ptrs = po_ptr + b * stride_pob + offs_s[:, None] * stride_pos + h * stride_poh + offs_d[None, :] * stride_pod
        tile = tl.load(po_ptrs, mask=mask_s[:, None], other=0.0)
        val = tl.sum(tile * w[:, None], axis=0) / l_safe
        out_ptrs = out_ptr + b * stride_ob + h * stride_oh + offs_d * stride_od
        tl.store(out_ptrs, val.to(tl.bfloat16))

    lse_val = tl.where(l_tot > 0, m_safe + tl.log2(l_safe), -float("inf"))
    tl.store(lse_ptr + b * stride_lsb + h * stride_lsh, lse_val)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]
    num_kv_indices = kv_indices.shape[0]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1
    assert len_indptr == batch_size + 1

    device = q_nope.device
    output = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)
    if batch_size == 0:
        return output, lse

    if isinstance(sm_scale, torch.Tensor):
        sm_scale = float(sm_scale)

    BLOCK_N = 16
    MAX_SPLITS = 32
    total_blocks = (num_kv_indices + BLOCK_N - 1) // BLOCK_N
    need = (96 + batch_size - 1) // batch_size
    cap = max(1, total_blocks // batch_size)
    num_splits = min(MAX_SPLITS, need, cap)
    if num_splits < 1:
        num_splits = 1

    if num_splits == 1:
        _mla_decode_split_kernel[(batch_size, 1)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            output, lse, lse, lse,
            sm_scale,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            1, 1, 1, 1, 1, 1, 1,
            num_splits,
            HEAD_DIM_CKV=512, HEAD_DIM_KPE=64, BLOCK_H=16, BLOCK_N=BLOCK_N, SPLIT=False,
            num_warps=4,
            num_stages=1,
        )
        return output, lse

    partial_out = torch.empty(
        (batch_size, num_splits, num_qo_heads, head_dim_ckv), dtype=torch.float32, device=device
    )
    partial_lse = torch.empty(
        (batch_size, num_splits, num_qo_heads), dtype=torch.float32, device=device
    )
    _mla_decode_split_kernel[(batch_size, num_splits)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse, partial_out, partial_lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        kv_indptr.stride(0), kv_indices.stride(0),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        partial_out.stride(0), partial_out.stride(1), partial_out.stride(2), partial_out.stride(3),
        partial_lse.stride(0), partial_lse.stride(1), partial_lse.stride(2),
        num_splits,
        HEAD_DIM_CKV=512, HEAD_DIM_KPE=64, BLOCK_H=16, BLOCK_N=BLOCK_N, SPLIT=True,
        num_warps=4,
        num_stages=1,
    )
    BLOCK_S = triton.next_power_of_2(num_splits)
    _mla_decode_combine_kernel[(batch_size * num_qo_heads,)](
        partial_out, partial_lse, output, lse,
        partial_out.stride(0), partial_out.stride(1), partial_out.stride(2), partial_out.stride(3),
        partial_lse.stride(0), partial_lse.stride(1), partial_lse.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        num_splits,
        NUM_HEADS=16, HEAD_DIM_CKV=512, BLOCK_S=BLOCK_S, BLOCK_D=128,
        num_warps=4,
    )
    return output, lse
