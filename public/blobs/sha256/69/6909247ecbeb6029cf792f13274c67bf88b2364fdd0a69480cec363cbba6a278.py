import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _mla_split_attn(
    QN_ptr, QP_ptr, CKV_ptr, KPE_ptr, INDPTR_ptr, IDX_ptr,
    M_ptr, L_ptr, ACC_ptr,
    sm_scale,
    qn_sb, qn_sh, qp_sb, qp_sh, ckv_st, kpe_st,
    H: tl.constexpr, S: tl.constexpr,
    DQ: tl.constexpr, DKP: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // S
    s = pid % S

    beg = tl.load(INDPTR_ptr + b)
    end = tl.load(INDPTR_ptr + b + 1)
    Lq = end - beg

    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, DQ)
    offs_k = tl.arange(0, DKP)

    qn = tl.load(QN_ptr + b * qn_sb + offs_h[:, None] * qn_sh + offs_d[None, :])
    qp = tl.load(QP_ptr + b * qp_sb + offs_h[:, None] * qp_sh + offs_k[None, :])

    qk_scale = sm_scale * LOG2E

    m_i = tl.full([H], -1e30, tl.float32)
    l_i = tl.zeros([H], tl.float32)
    acc = tl.zeros([H, DQ], tl.float32)

    chunk = (Lq + S - 1) // S
    start = s * chunk
    if start < Lq:
        n_end = tl.minimum(start + chunk, Lq)
        for n0 in range(start, n_end, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_end
            tok = tl.load(IDX_ptr + beg + offs_n, mask=mask_n, other=0)
            kc = tl.load(
                CKV_ptr + tok[:, None] * ckv_st + offs_d[None, :],
                mask=mask_n[:, None], other=0.0,
            )
            kp = tl.load(
                KPE_ptr + tok[:, None] * kpe_st + offs_k[None, :],
                mask=mask_n[:, None], other=0.0,
            )
            qk = tl.dot(qn, tl.trans(kc))
            qk += tl.dot(qp, tl.trans(kp))
            qk = qk * qk_scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            p_hi = p.to(tl.bfloat16)
            acc = tl.dot(p_hi, kc, acc)
            p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(p_lo, kc, acc)
            m_i = m_new

    base = (b * S + s) * H + offs_h
    tl.store(M_ptr + base, m_i)
    tl.store(L_ptr + base, l_i)
    tl.store(
        ACC_ptr + base[:, None] * DQ + offs_d[None, :],
        acc,
        mask=(l_i > 0)[:, None],
    )


@triton.jit
def _mla_combine(
    M_ptr, L_ptr, ACC_ptr, OUT_ptr, LSE_ptr,
    S: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    offs_s = tl.arange(0, S)
    offs_d = tl.arange(0, D)

    base = (b * S + offs_s) * H + h
    m_vec = tl.load(M_ptr + base)
    l_vec = tl.load(L_ptr + base)

    m_tot = tl.max(m_vec)
    m_safe = tl.maximum(m_tot, -1e30)
    w = tl.exp2(m_vec - m_safe)
    l_tot = tl.sum(l_vec * w, 0)

    accm = tl.load(
        ACC_ptr + base[:, None] * D + offs_d[None, :],
        mask=(l_vec > 0)[:, None], other=0.0,
    )
    out = tl.sum(accm * w[:, None], 0)

    empty = l_tot == 0.0
    denom = tl.where(empty, 1.0, l_tot)
    out = (out / denom).to(tl.bfloat16)
    tl.store(OUT_ptr + pid * D + offs_d, out)

    lse = tl.where(empty, float("-inf"), m_tot + tl.log2(l_tot))
    tl.store(LSE_ptr + pid, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]

    device = q_nope.device

    # Power-of-2 KV split factor sized to fill the 96 CUs.
    S = 1
    while S < 32 and batch_size * S < 384:
        S *= 2

    M = torch.empty(
        (batch_size, S, num_qo_heads), dtype=torch.float32, device=device
    )
    Lp = torch.empty_like(M)
    ACC = torch.empty(
        (batch_size, S, num_qo_heads, head_dim_ckv),
        dtype=torch.float32, device=device,
    )

    _mla_split_attn[(batch_size * S,)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        M, Lp, ACC,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv_cache.stride(0), kpe_cache.stride(0),
        H=num_qo_heads, S=S,
        DQ=head_dim_ckv, DKP=head_dim_kpe,
        BLOCK_N=16,
        num_warps=8, num_stages=2,
    )

    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv),
        dtype=torch.bfloat16, device=device,
    )
    lse = torch.empty(
        (batch_size, num_qo_heads), dtype=torch.float32, device=device
    )

    _mla_combine[(batch_size * num_qo_heads,)](
        M, Lp, ACC, output, lse,
        S=S, H=num_qo_heads, D=head_dim_ckv,
        num_warps=4,
    )

    return output, lse
