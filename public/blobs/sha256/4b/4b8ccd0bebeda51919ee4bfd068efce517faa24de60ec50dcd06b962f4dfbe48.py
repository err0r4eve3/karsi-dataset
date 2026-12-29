import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_logits_kernel(
    Qn, Qp, Kc, Kp, Indptr, Indices, Logits,
    sqn_b, sqn_h, sqn_d,
    sqp_b, sqp_h, sqp_d,
    skc_n, skc_d,
    skp_n, skp_d,
    slog_h, slog_n,
    sm_scale,
    NUM_SPLITS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    DP: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_b = tl.program_id(1)

    kv_beg = tl.load(Indptr + pid_b)
    kv_end = tl.load(Indptr + pid_b + 1)
    kv_len = kv_end - kv_beg
    chunk = tl.cdiv(kv_len, NUM_SPLITS)
    s_beg = kv_beg + pid_s * chunk
    s_end = tl.minimum(kv_end, s_beg + chunk)

    h_offs = tl.arange(0, H)
    dp_offs = tl.arange(0, DP)
    d_offs = tl.arange(0, BD)

    q_base = pid_b * sqn_b + h_offs[:, None] * sqn_h
    qp_base = pid_b * sqp_b + h_offs[:, None] * sqp_h + dp_offs[None, :] * sqp_d

    scale = sm_scale * 1.4426950408889634

    n_offs = tl.arange(0, BN)
    for start in range(s_beg, s_end, BN):
        n = start + n_offs
        mask = n < s_end
        tok = tl.load(Indices + n, mask=mask, other=0).to(tl.int64)
        tok_n = tok[:, None] * skc_n
        kmask = mask[:, None]

        qq = tl.load(Qn + q_base + (0 * BD + d_offs)[None, :] * sqn_d, volatile=True)
        kk = tl.load(Kc + tok_n + (0 * BD + d_offs)[None, :] * skc_d, mask=kmask, other=0.0)
        s_acc = tl.dot(qq, tl.trans(kk))
        qq = tl.load(Qn + q_base + (1 * BD + d_offs)[None, :] * sqn_d, volatile=True)
        kk = tl.load(Kc + tok_n + (1 * BD + d_offs)[None, :] * skc_d, mask=kmask, other=0.0)
        s_acc += tl.dot(qq, tl.trans(kk))
        qq = tl.load(Qn + q_base + (2 * BD + d_offs)[None, :] * sqn_d, volatile=True)
        kk = tl.load(Kc + tok_n + (2 * BD + d_offs)[None, :] * skc_d, mask=kmask, other=0.0)
        s_acc += tl.dot(qq, tl.trans(kk))
        qq = tl.load(Qn + q_base + (3 * BD + d_offs)[None, :] * sqn_d, volatile=True)
        kk = tl.load(Kc + tok_n + (3 * BD + d_offs)[None, :] * skc_d, mask=kmask, other=0.0)
        s_acc += tl.dot(qq, tl.trans(kk))
        qq = tl.load(Qp + qp_base, volatile=True)
        kp_t = tl.load(Kp + tok[:, None] * skp_n + dp_offs[None, :] * skp_d, mask=kmask, other=0.0)
        s_acc += tl.dot(qq, tl.trans(kp_t))

        s_acc = s_acc * scale
        log_base = Logits + h_offs[:, None] * slog_h + n[None, :] * slog_n
        tl.store(log_base, s_acc, mask=mask[None, :])


@triton.jit
def _mla_attn_kernel(
    Kc, Indptr, Indices, Logits, Acc, ML,
    skc_n, skc_d,
    slog_h, slog_n,
    sacc_b, sacc_s, sacc_h, sacc_d,
    sml_b, sml_s, sml_h,
    NUM_SPLITS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_b = tl.program_id(1)

    kv_beg = tl.load(Indptr + pid_b)
    kv_end = tl.load(Indptr + pid_b + 1)
    kv_len = kv_end - kv_beg
    chunk = tl.cdiv(kv_len, NUM_SPLITS)
    s_beg = kv_beg + pid_s * chunk
    s_end = tl.minimum(kv_end, s_beg + chunk)

    h_offs = tl.arange(0, H)
    d_offs = tl.arange(0, BD)
    m_i = tl.full([H], float("-inf"), tl.float32)
    l_i = tl.zeros([H], tl.float32)
    acc0 = tl.zeros([H, BD], tl.float32)
    acc1 = tl.zeros([H, BD], tl.float32)
    acc2 = tl.zeros([H, BD], tl.float32)
    acc3 = tl.zeros([H, BD], tl.float32)
    n_offs = tl.arange(0, BN)

    for start in range(s_beg, s_end, BN):
        n = start + n_offs
        mask = n < s_end
        s_acc = tl.load(Logits + h_offs[:, None] * slog_h + n[None, :] * slog_n, mask=mask[None, :], other=float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s_acc, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s_acc - m_new[:, None])
        p = tl.where(mask[None, :], p, 0.0)
        p_bf = p.to(tl.bfloat16)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        a2 = alpha[:, None]

        tok = tl.load(Indices + n, mask=mask, other=0).to(tl.int64)
        tok_n = tok[:, None] * skc_n
        kmask = mask[:, None]
        kk = tl.load(Kc + tok_n + (0 * BD + d_offs)[None, :] * skc_d, mask=kmask, other=0.0)
        acc0 = acc0 * a2 + tl.dot(p_bf, kk)
        kk = tl.load(Kc + tok_n + (1 * BD + d_offs)[None, :] * skc_d, mask=kmask, other=0.0)
        acc1 = acc1 * a2 + tl.dot(p_bf, kk)
        kk = tl.load(Kc + tok_n + (2 * BD + d_offs)[None, :] * skc_d, mask=kmask, other=0.0)
        acc2 = acc2 * a2 + tl.dot(p_bf, kk)
        kk = tl.load(Kc + tok_n + (3 * BD + d_offs)[None, :] * skc_d, mask=kmask, other=0.0)
        acc3 = acc3 * a2 + tl.dot(p_bf, kk)

    acc_base = Acc + pid_b * sacc_b + pid_s * sacc_s + h_offs[:, None] * sacc_h
    tl.store(acc_base + (0 * BD + d_offs)[None, :] * sacc_d, acc0)
    tl.store(acc_base + (1 * BD + d_offs)[None, :] * sacc_d, acc1)
    tl.store(acc_base + (2 * BD + d_offs)[None, :] * sacc_d, acc2)
    tl.store(acc_base + (3 * BD + d_offs)[None, :] * sacc_d, acc3)
    ml_base = ML + pid_b * sml_b + pid_s * sml_s + h_offs * sml_h
    tl.store(ml_base, m_i)
    tl.store(ml_base + 1, l_i)


@triton.jit
def _combine_kernel(
    Acc, ML, Out, Lse,
    sacc_b, sacc_s, sacc_h, sacc_d,
    sml_b, sml_s, sml_h,
    sout_b, sout_h, sout_d,
    slse_b,
    NUM_SPLITS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_b = pid // H
    pid_h = pid % H

    s_offs = tl.arange(0, NUM_SPLITS)
    ml_base = ML + pid_b * sml_b + pid_h * sml_h + s_offs * sml_s
    m_s = tl.load(ml_base)
    l_s = tl.load(ml_base + 1)
    m_max = tl.max(m_s, axis=0)
    has = m_max > float("-inf")
    w = tl.where(has, tl.exp2(m_s - m_max), 0.0)
    l_sum = tl.sum(w * l_s, axis=0)

    d_offs = tl.arange(0, D)
    acc_base = Acc + pid_b * sacc_b + pid_h * sacc_h + s_offs[:, None] * sacc_s + d_offs[None, :] * sacc_d
    a = tl.load(acc_base)
    acc_sum = tl.sum(a * w[:, None], axis=0)

    valid = l_sum > 0.0
    inv_l = tl.where(valid, 1.0 / l_sum, 0.0)
    out = acc_sum * inv_l
    lse = tl.where(valid, m_max + tl.log2(l_sum), float("-inf"))

    tl.store(Out + pid_b * sout_b + pid_h * sout_h + d_offs * sout_d, out.to(tl.bfloat16))
    tl.store(Lse + pid_b * slse_b + pid_h, lse)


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
    H = 16
    D = 512
    DP = 64
    BN = 128
    BD = 128

    avg_len = num_kv_indices / batch_size
    num_splits = 1
    while num_splits < 16 and batch_size * num_splits < 128 and (avg_len / (num_splits * 2.0)) >= 32.0:
        num_splits *= 2

    acc = torch.empty((batch_size, num_splits, H, D), dtype=torch.float32, device=device)
    ml = torch.empty((batch_size, num_splits, H, 2), dtype=torch.float32, device=device)
    out = torch.empty((batch_size, H, D), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, H), dtype=torch.float32, device=device)
    logits = torch.empty((H, num_kv_indices), dtype=torch.float32, device=device)
    sm = float(sm_scale)

    _mla_logits_kernel[(num_splits, batch_size)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, logits,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        logits.stride(0), logits.stride(1),
        sm,
        NUM_SPLITS=num_splits, H=H, D=D, DP=DP, BN=BN, BD=BD,
        num_warps=8, num_stages=1,
    )
    _mla_attn_kernel[(num_splits, batch_size)](
        ckv_cache, kv_indptr, kv_indices, logits, acc, ml,
        ckv_cache.stride(0), ckv_cache.stride(2),
        logits.stride(0), logits.stride(1),
        acc.stride(0), acc.stride(1), acc.stride(2), acc.stride(3),
        ml.stride(0), ml.stride(1), ml.stride(2),
        NUM_SPLITS=num_splits, H=H, D=D, BN=BN, BD=BD,
        num_warps=8, num_stages=1,
    )
    _combine_kernel[(batch_size * H,)](
        acc, ml, out, lse,
        acc.stride(0), acc.stride(1), acc.stride(2), acc.stride(3),
        ml.stride(0), ml.stride(1), ml.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0),
        NUM_SPLITS=num_splits, H=H, D=D,
        num_warps=4, num_stages=1,
    )
    return out, lse
