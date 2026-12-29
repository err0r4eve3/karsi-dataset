import math
import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)
LN2 = tl.constexpr(0.6931471805599453)


@triton.jit
def _dsa_split(qn_ptr, qp_ptr, ckv_ptr, kpe_ptr, sp_ptr,
               outp_ptr, lp_ptr, mp_ptr,
               sqn0, sqn1, sqn2, sqp0, sqp1, sqp2,
               sc0, sc1, sc2, sk0, sk1, sk2, ss0, ss1,
               sm_scale,
               HEADS: tl.constexpr, D: tl.constexpr, DK: tl.constexpr,
               PAGE: tl.constexpr, SPLIT: tl.constexpr, NKB: tl.constexpr,
               BLOCK_K: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    t = pid // SPLIT
    s = pid % SPLIT
    offs_h = tl.arange(0, HEADS)
    offs_k = tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, BD)
    offs_dk = tl.arange(0, DK)

    qb = qn_ptr + t * sqn0 + offs_h[:, None] * sqn1
    qn0 = tl.load(qb + (0 * BD + offs_d)[None, :] * sqn2)
    qn1 = tl.load(qb + (1 * BD + offs_d)[None, :] * sqn2)
    qn2 = tl.load(qb + (2 * BD + offs_d)[None, :] * sqn2)
    qn3 = tl.load(qb + (3 * BD + offs_d)[None, :] * sqn2)
    qp = tl.load(qp_ptr + t * sqp0 + offs_h[:, None] * sqp1 + offs_dk[None, :] * sqp2)

    m_i = tl.full([HEADS], float('-inf'), tl.float32)

    for kb in tl.range(0, NKB):
        kbase = (s * NKB + kb) * BLOCK_K
        idx = tl.load(sp_ptr + t * ss0 + (kbase + offs_k) * ss1, other=-1)
        valid = idx >= 0
        row = tl.where(valid, idx, 0)
        pg = row // PAGE
        rw = row % PAGE
        cb = ckv_ptr + pg[None, :] * sc0 + rw[None, :] * sc1
        msk = valid[None, :]
        kt0 = tl.load(cb + (0 * BD + offs_d)[:, None] * sc2, mask=msk, other=0.0)
        kt1 = tl.load(cb + (1 * BD + offs_d)[:, None] * sc2, mask=msk, other=0.0)
        kt2 = tl.load(cb + (2 * BD + offs_d)[:, None] * sc2, mask=msk, other=0.0)
        kt3 = tl.load(cb + (3 * BD + offs_d)[:, None] * sc2, mask=msk, other=0.0)
        kpt = tl.load(kpe_ptr + pg[None, :] * sk0 + rw[None, :] * sk1 + offs_dk[:, None] * sk2,
                      mask=msk, other=0.0)
        lg = tl.dot(qn0, kt0) + tl.dot(qn1, kt1) + tl.dot(qn2, kt2) \
            + tl.dot(qn3, kt3) + tl.dot(qp, kpt)
        lg = lg * sm_scale
        lg = tl.where(msk, lg, float('-inf'))
        m_i = tl.maximum(m_i, tl.max(lg, 1))

    m_safe = tl.where(m_i == float('-inf'), 0.0, m_i)
    l_i = tl.zeros([HEADS], tl.float32)
    o0 = tl.zeros([HEADS, BD], tl.float32)
    o1 = tl.zeros([HEADS, BD], tl.float32)
    o2 = tl.zeros([HEADS, BD], tl.float32)
    o3 = tl.zeros([HEADS, BD], tl.float32)

    for kb in tl.range(0, NKB):
        kbase = (s * NKB + kb) * BLOCK_K
        idx = tl.load(sp_ptr + t * ss0 + (kbase + offs_k) * ss1, other=-1)
        valid = idx >= 0
        row = tl.where(valid, idx, 0)
        pg = row // PAGE
        rw = row % PAGE
        cb = ckv_ptr + pg[None, :] * sc0 + rw[None, :] * sc1
        msk = valid[None, :]
        kt0 = tl.load(cb + (0 * BD + offs_d)[:, None] * sc2, mask=msk, other=0.0)
        kt1 = tl.load(cb + (1 * BD + offs_d)[:, None] * sc2, mask=msk, other=0.0)
        kt2 = tl.load(cb + (2 * BD + offs_d)[:, None] * sc2, mask=msk, other=0.0)
        kt3 = tl.load(cb + (3 * BD + offs_d)[:, None] * sc2, mask=msk, other=0.0)
        kpt = tl.load(kpe_ptr + pg[None, :] * sk0 + rw[None, :] * sk1 + offs_dk[:, None] * sk2,
                      mask=msk, other=0.0)
        lg = tl.dot(qn0, kt0) + tl.dot(qn1, kt1) + tl.dot(qn2, kt2) \
            + tl.dot(qn3, kt3) + tl.dot(qp, kpt)
        lg = lg * sm_scale
        lg = tl.where(msk, lg, float('-inf'))
        p = tl.exp2((lg - m_safe[:, None]) * LOG2E)
        l_i += tl.sum(p, 1)
        pb = p.to(tl.bfloat16)
        o0 += tl.dot(pb, tl.trans(kt0))
        o1 += tl.dot(pb, tl.trans(kt1))
        o2 += tl.dot(pb, tl.trans(kt2))
        o3 += tl.dot(pb, tl.trans(kt3))

    base = (t * SPLIT + s) * HEADS + offs_h
    tl.store(mp_ptr + base, m_i)
    tl.store(lp_ptr + base, l_i)
    ob = outp_ptr + base[:, None] * D
    tl.store(ob + (0 * BD + offs_d)[None, :], o0)
    tl.store(ob + (1 * BD + offs_d)[None, :], o1)
    tl.store(ob + (2 * BD + offs_d)[None, :], o2)
    tl.store(ob + (3 * BD + offs_d)[None, :], o3)


@triton.jit
def _dsa_merge(outp_ptr, lp_ptr, mp_ptr, out_ptr, lse_ptr,
               so0, so1, so2, sl0, sl1,
               HEADS: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
               SPLIT: tl.constexpr):
    t = tl.program_id(0)
    offs_s = tl.arange(0, SPLIT)
    offs_h = tl.arange(0, HEADS)
    base = (t * SPLIT + offs_s)[:, None] * HEADS + offs_h[None, :]
    m_all = tl.load(mp_ptr + base)
    m_tot = tl.max(m_all, 0)
    m_safe = tl.where(m_tot == float('-inf'), 0.0, m_tot)
    w = tl.exp2((m_all - m_safe[None, :]) * LOG2E)
    l_all = tl.load(lp_ptr + base)
    l_tot = tl.sum(l_all * w, 0)
    for dc in tl.range(0, D // BD):
        offs_d = dc * BD + tl.arange(0, BD)
        tile = tl.load(outp_ptr + base[:, :, None] * D + offs_d[None, None, :])
        o = tl.sum(tile * w[:, :, None], 0) / l_tot[None, :]
        tl.store(out_ptr + t * so0 + offs_h[:, None] * so1 + offs_d[None, :] * so2,
                 o.to(tl.bfloat16))
    lse = (m_tot + tl.log(l_tot)) * (1.0 / LN2)
    tl.store(lse_ptr + t * sl0 + offs_h * sl1, lse)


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
    assert ckv_cache.shape[1] == page_size

    device = q_nope.device
    T = num_tokens
    SPLIT = 8
    NKB = topk // (SPLIT * 128)

    outp = torch.empty((T, SPLIT, 16, 512), dtype=torch.float32, device=device)
    lp = torch.empty((T, SPLIT, 16), dtype=torch.float32, device=device)
    mp = torch.empty((T, SPLIT, 16), dtype=torch.float32, device=device)
    out = torch.empty((T, 16, 512), dtype=q_nope.dtype, device=device)
    lse = torch.empty((T, 16), dtype=torch.float32, device=device)

    _dsa_split[(T * SPLIT,)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices,
        outp, lp, mp,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        sm_scale,
        HEADS=16, D=512, DK=64, PAGE=64, SPLIT=SPLIT, NKB=NKB,
        BLOCK_K=128, BD=128,
        num_warps=4, num_stages=2,
    )
    _dsa_merge[(T,)](
        outp, lp, mp, out, lse,
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        HEADS=16, D=512, BD=128, SPLIT=SPLIT,
        num_warps=4,
    )
    return out, lse
