import math
import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _mla_attn_kernel(
    QN, QP, CKV, KPE, IND, IDX,
    OUT, LSE, PO, PM, PL,
    scale,
    s_qn_b, s_qn_h, s_qn_d,
    s_qp_b, s_qp_h, s_qp_d,
    s_c_n, s_c_d,
    s_p_n, s_p_d,
    s_ind, s_idx,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // NUM_SPLITS
    split = pid % NUM_SPLITS
    b64 = b.to(tl.int64)

    L = tl.load(IND + b64 * s_ind + s_ind) - tl.load(IND + b64 * s_ind)
    chunk = tl.cdiv(L, NUM_SPLITS)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, L)

    off_m = tl.arange(0, 16)
    off_d = tl.arange(0, 512)
    off_p = tl.arange(0, 64)

    qn = tl.load(
        QN + b64 * s_qn_b
        + off_m[:, None].to(tl.int64) * s_qn_h
        + off_d[None, :].to(tl.int64) * s_qn_d
    )
    qp = tl.load(
        QP + b64 * s_qp_b
        + off_m[:, None].to(tl.int64) * s_qp_h
        + off_p[None, :].to(tl.int64) * s_qp_d
    )

    m_i = tl.full([16], -1.0e30, tl.float32)
    l_i = tl.zeros([16], tl.float32)
    acc = tl.zeros([16, 512], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    n_tiles = tl.cdiv(tl.maximum(hi - lo, 0), BLOCK_N)
    for t in range(n_tiles):
        n_pos = lo + t * BLOCK_N + offs_n
        mask_n = n_pos < hi
        tok = tl.load(IDX + n_pos.to(tl.int64) * s_idx, mask=mask_n, other=0).to(tl.int64)
        kT = tl.load(
            CKV + tok[None, :] * s_c_n
            + off_d[:, None].to(tl.int64) * s_c_d,
            mask=mask_n[None, :],
            other=0.0,
        )
        kpT = tl.load(
            KPE + tok[None, :] * s_p_n
            + off_p[:, None].to(tl.int64) * s_p_d,
            mask=mask_n[None, :],
            other=0.0,
        )
        s = tl.dot(qn, kT, allow_bf16_reduced_precision_reduction=False) + tl.dot(kpT, qp, allow_bf16_reduced_precision_reduction=False) if False else tl.dot(qn, kT, allow_bf16_reduced_precision_reduction=False) + tl.dot(qp, kpT, allow_bf16_reduced_precision_reduction=False)
        s = s * scale
        s = tl.where(mask_n[None, :], s, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.where(mask_n[None, :], tl.exp2(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        k = tl.load(
            CKV + tok[:, None] * s_c_n
            + off_d[None, :].to(tl.int64) * s_c_d,
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(
            p.to(tl.bfloat16), k, allow_bf16_reduced_precision_reduction=False
        )
        m_i = m_new

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    o_norm = acc / l_safe[:, None]
    if NUM_SPLITS == 1:
        tl.store(
            OUT + (b64 * 16 + off_m[:, None].to(tl.int64)) * 512
            + off_d[None, :].to(tl.int64),
            o_norm.to(tl.bfloat16),
        )
        lse = tl.where(l_i > 0.0, m_i + tl.log2(l_safe), -float("inf"))
        tl.store(LSE + b64 * 16 + off_m, lse)
    else:
        slot = b64 * NUM_SPLITS + split
        tl.store(
            PO + (slot * 16 + off_m[:, None].to(tl.int64)) * 512
            + off_d[None, :].to(tl.int64),
            o_norm.to(tl.bfloat16),
        )
        tl.store(PM + slot * 16 + off_m, m_i)
        tl.store(PL + slot * 16 + off_m, l_i)


@triton.jit
def _mla_combine_kernel(
    PO, PM, PL, OUT, LSE,
    NUM_SPLITS: tl.constexpr,
    P: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // 16
    h = pid % 16
    b64 = b.to(tl.int64)
    off_s = tl.arange(0, P)
    mask_s = off_s < NUM_SPLITS
    off_d = tl.arange(0, 512)

    slot = b64 * NUM_SPLITS + off_s.to(tl.int64)
    m_all = tl.load(PM + slot * 16 + h, mask=mask_s, other=-1.0e30)
    l_all = tl.load(PL + slot * 16 + h, mask=mask_s, other=0.0)
    m_glob = tl.max(m_all, axis=0)
    w = tl.where(l_all > 0.0, tl.exp2(m_all - m_glob), 0.0) * l_all
    l_tot = tl.sum(w, axis=0)
    part = tl.load(
        PO + (slot[:, None] * 16 + h) * 512 + off_d[None, :].to(tl.int64),
        mask=mask_s[:, None],
        other=0.0,
    ).to(tl.float32)
    acc = tl.sum(part * w[:, None], axis=0)
    l_safe = tl.where(l_tot > 0.0, l_tot, 1.0)
    out = acc / l_safe
    tl.store(
        OUT + (b64 * 16 + h) * 512 + off_d.to(tl.int64),
        out.to(tl.bfloat16),
    )
    lse = tl.where(l_tot > 0.0, m_glob + tl.log2(l_safe), -float("inf"))
    tl.store(LSE + b64 * 16 + h, lse)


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
    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    scale = float(sm_scale) * _LOG2E

    avg_len = num_kv_indices / max(batch_size, 1)
    if avg_len <= 64.0 or num_kv_indices <= 64:
        num_splits = 1
    else:
        s_par = (96 + batch_size - 1) // batch_size
        s_tok = max(1, int(avg_len // 256))
        cap = max(1, int(avg_len // 64))
        num_splits = max(1, min(16, max(s_tok, s_par), cap))

    if num_splits == 1:
        po = output
        pm = lse
        pl = lse
    else:
        po = torch.empty(
            (batch_size, num_splits, 16, 512), dtype=torch.bfloat16, device=device
        )
        pm = torch.empty(
            (batch_size, num_splits, 16), dtype=torch.float32, device=device
        )
        pl = torch.empty_like(pm)

    _mla_attn_kernel[(batch_size * num_splits,)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse, po, pm, pl,
        scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        kv_indptr.stride(0), kv_indices.stride(0),
        NUM_SPLITS=num_splits,
        BLOCK_N=32,
        num_warps=2,
        num_stages=1,
    )
    if num_splits > 1:
        _mla_combine_kernel[(batch_size * 16,)](
            po, pm, pl, output, lse,
            NUM_SPLITS=num_splits,
            P=triton.next_power_of_2(num_splits),
            num_warps=4,
        )
    return output, lse
