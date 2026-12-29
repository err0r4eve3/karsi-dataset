import math
import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _dsa_scan(
    qn_ptr, qp_ptr, ckv_ptr, kpe_ptr, idx_ptr,
    m_ptr, l_ptr, acc_ptr,
    S, sm_scale,
    s_qn_t, s_qn_h, s_qn_d,
    s_qp_t, s_qp_h, s_qp_d,
    s_ck_p, s_ck_r, s_ck_d,
    s_kp_p, s_kp_r, s_kp_d,
    s_idx_t, s_idx_k,
    HEADS: tl.constexpr, DN: tl.constexpr, DP: tl.constexpr,
    DC: tl.constexpr, BN: tl.constexpr, TOPK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_t = tl.program_id(1)

    offs_h = tl.arange(0, HEADS)
    offs_n = tl.arange(0, BN)
    d0 = tl.arange(0, DC)
    dp0 = tl.arange(0, DP)

    qn_base = qn_ptr + pid_t * s_qn_t + offs_h[:, None] * s_qn_h
    q0 = tl.load(qn_base + (d0 * s_qn_d)[None, :])
    q1 = tl.load(qn_base + ((DC + d0) * s_qn_d)[None, :])
    q2 = tl.load(qn_base + ((2 * DC + d0) * s_qn_d)[None, :])
    q3 = tl.load(qn_base + ((3 * DC + d0) * s_qn_d)[None, :])
    qp = tl.load(qp_ptr + pid_t * s_qp_t + offs_h[:, None] * s_qp_h + (dp0 * s_qp_d)[None, :])

    kps = tl.cdiv(TOPK, S)
    start = pid_s * kps
    end = tl.minimum(start + kps, TOPK)
    nb = tl.maximum(tl.cdiv(end - start, BN), 0)

    m_i = tl.full((HEADS,), float("-inf"), tl.float32)
    l_i = tl.zeros((HEADS,), tl.float32)
    acc0 = tl.zeros((HEADS, DC), tl.float32)
    acc1 = tl.zeros((HEADS, DC), tl.float32)
    acc2 = tl.zeros((HEADS, DC), tl.float32)
    acc3 = tl.zeros((HEADS, DC), tl.float32)

    scale = sm_scale * LOG2E

    for i in range(0, nb):
        offs_k = start + i * BN + offs_n
        kmask = offs_k < end
        idx = tl.load(idx_ptr + pid_t * s_idx_t + offs_k * s_idx_k, mask=kmask, other=-1)
        valid = idx >= 0
        safe = tl.where(valid, idx, 0)
        pg = safe // 64
        rw = safe - pg * 64
        kc = pg * s_ck_p + rw * s_ck_r
        kpb = pg * s_kp_p + rw * s_kp_r

        kc0 = tl.load(ckv_ptr + kc[:, None] + (d0 * s_ck_d)[None, :])
        kc1 = tl.load(ckv_ptr + kc[:, None] + ((DC + d0) * s_ck_d)[None, :])
        kc2 = tl.load(ckv_ptr + kc[:, None] + ((2 * DC + d0) * s_ck_d)[None, :])
        kc3 = tl.load(ckv_ptr + kc[:, None] + ((3 * DC + d0) * s_ck_d)[None, :])
        kpt = tl.load(kpe_ptr + kpb[:, None] + (dp0 * s_kp_d)[None, :])

        s = tl.dot(q0, tl.trans(kc0))
        s += tl.dot(q1, tl.trans(kc1))
        s += tl.dot(q2, tl.trans(kc2))
        s += tl.dot(q3, tl.trans(kc3))
        s += tl.dot(qp, tl.trans(kpt))

        s = s * scale
        s = tl.where(valid[None, :], s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_use)
        p = tl.math.exp2(s - m_use[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        pb = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(pb, kc0)
        acc1 = acc1 * alpha[:, None] + tl.dot(pb, kc1)
        acc2 = acc2 * alpha[:, None] + tl.dot(pb, kc2)
        acc3 = acc3 * alpha[:, None] + tl.dot(pb, kc3)
        m_i = m_new

    row = (pid_t * S + pid_s) * HEADS + offs_h
    tl.store(m_ptr + row, m_i)
    tl.store(l_ptr + row, l_i)
    abase = row[:, None] * DN
    tl.store(acc_ptr + abase + d0[None, :], acc0)
    tl.store(acc_ptr + abase + (DC + d0)[None, :], acc1)
    tl.store(acc_ptr + abase + (2 * DC + d0)[None, :], acc2)
    tl.store(acc_ptr + abase + (3 * DC + d0)[None, :], acc3)


@triton.jit
def _dsa_combine(
    m_ptr, l_ptr, acc_ptr, out_ptr, lse_ptr,
    S,
    HEADS: tl.constexpr, DN: tl.constexpr, BS: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid // HEADS
    h = pid - t * HEADS

    offs_s = tl.arange(0, BS)
    smask = offs_s < S
    mbase = t * S * HEADS + h
    mvec = tl.load(m_ptr + mbase + offs_s * HEADS, mask=smask, other=float("-inf"))
    lvec = tl.load(l_ptr + mbase + offs_s * HEADS, mask=smask, other=0.0)
    mvec = tl.where(lvec > 0, mvec, float("-inf"))
    M = tl.max(mvec)
    M = tl.where(M == float("-inf"), 0.0, M)

    offs_d = tl.arange(0, DN)
    o = tl.zeros((DN,), tl.float32)
    L = 0.0
    for s_i in range(0, S):
        ms = tl.load(m_ptr + mbase + s_i * HEADS)
        ls = tl.load(l_ptr + mbase + s_i * HEADS)
        good = ls > 0
        w = tl.where(good, tl.math.exp2(ms - M), 0.0)
        a = tl.load(acc_ptr + (mbase + s_i * HEADS) * DN + offs_d,
                    mask=(offs_d >= 0) & good, other=0.0)
        o += a * w
        L += tl.where(good, w * ls, 0.0)

    invL = 1.0 / L
    tl.store(out_ptr + pid * DN + offs_d, (o * invL).to(tl.bfloat16))
    lse = M + tl.log(L) * LOG2E
    tl.store(lse_ptr + pid, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    num_pages, page_size, _ = ckv_cache.shape
    topk = sparse_indices.shape[-1]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 64
    assert topk == 2048
    assert sparse_indices.shape[0] == num_tokens
    assert sparse_indices.shape[-1] == topk
    assert ckv_cache.shape[1] == page_size

    T = num_tokens
    S = 512 // T
    if S < 8:
        S = 8
    if S > 64:
        S = 64

    dev = q_nope.device
    m_buf = torch.empty((T, S, 16), device=dev, dtype=torch.float32)
    l_buf = torch.empty((T, S, 16), device=dev, dtype=torch.float32)
    acc_buf = torch.empty((T, S, 16, 512), device=dev, dtype=torch.float32)
    out = torch.empty((T, 16, 512), device=dev, dtype=torch.bfloat16)
    lse = torch.empty((T, 16), device=dev, dtype=torch.float32)

    _dsa_scan[(S, T)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices,
        m_buf, l_buf, acc_buf,
        S, sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        HEADS=16, DN=512, DP=64, DC=128, BN=32, TOPK=2048,
        num_warps=8, num_stages=1,
    )
    _dsa_combine[(T * 16,)](
        m_buf, l_buf, acc_buf, out, lse,
        S, HEADS=16, DN=512, BS=64,
        num_warps=4, num_stages=1,
    )
    return out, lse
