import math
import torch
import triton
import triton.language as tl


@triton.jit
def _dsa_compact(idx_ptr, idx_stride, out_ptr, cnt_ptr, TOPK: tl.constexpr):
    t = tl.program_id(0)
    offs = tl.arange(0, TOPK)
    idx = tl.load(idx_ptr + t * idx_stride + offs)
    valid = idx >= 0
    vi = valid.to(tl.int32)
    pos = tl.cumsum(vi, axis=0) - 1
    tl.store(out_ptr + t * TOPK + pos, idx, mask=valid)
    tl.store(cnt_ptr + t, tl.sum(vi, axis=0))


@triton.jit
def _dsa_attn(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, cid_ptr, cnt_ptr,
    o_part_ptr, m_part_ptr, l_part_ptr,
    qk_scale,
    sqt, sqh, sqd,
    spt, sph, spd,
    sc0, sc1, sc2,
    sp0, sp1, sp2,
    TOPK: tl.constexpr, H: tl.constexpr, D_N: tl.constexpr, D_P: tl.constexpr,
    PS: tl.constexpr, SPLITS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    t = tl.program_id(0)
    sp = tl.program_id(1)

    offs_h = tl.arange(0, H)
    offs_dn = tl.arange(0, D_N)
    offs_dp = tl.arange(0, D_P)

    qn = tl.load(q_nope_ptr + t * sqt + offs_h[:, None] * sqh + offs_dn[None, :] * sqd)
    qp = tl.load(q_pe_ptr + t * spt + offs_h[:, None] * sph + offs_dp[None, :] * spd)

    n_valid = tl.load(cnt_ptr + t)
    chunk = (n_valid + SPLITS - 1) // SPLITS
    start = sp * chunk
    end = tl.minimum(start + chunk, n_valid)

    m_i = tl.full([H], float("-inf"), tl.float32)
    l_i = tl.zeros([H], tl.float32)
    acc = tl.zeros([H, D_N], tl.float32)

    for i in range(0, end - start, BLOCK_N):
        offs_n = start + i + tl.arange(0, BLOCK_N)
        mrow = offs_n < end
        idx = tl.load(cid_ptr + t * TOPK + offs_n, mask=mrow, other=0)
        page = idx // PS
        slot = idx % PS
        rc = page * sc0 + slot * sc1
        rp = page * sp0 + slot * sp1
        kn = tl.load(ckv_ptr + rc[:, None] + offs_dn[None, :] * sc2)
        kp = tl.load(kpe_ptr + rp[:, None] + offs_dp[None, :] * sp2)
        s = tl.dot(qp, tl.trans(kp))
        s = tl.dot(qn, tl.trans(kn), s)
        s = s * qk_scale
        s = tl.where(mrow[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), kn, acc)
        m_i = m_new

    base = (t * SPLITS + sp) * H
    tl.store(o_part_ptr + (base + offs_h[:, None]) * D_N + offs_dn[None, :], acc)
    tl.store(m_part_ptr + base + offs_h, m_i)
    tl.store(l_part_ptr + base + offs_h, l_i)


@triton.jit
def _dsa_merge(o_part_ptr, m_part_ptr, l_part_ptr, o_ptr, lse_ptr,
               H: tl.constexpr, D_N: tl.constexpr, SPLITS: tl.constexpr):
    pid = tl.program_id(0)
    t = pid // H
    h = pid % H
    offs_s = tl.arange(0, SPLITS)
    offs_d = tl.arange(0, D_N)
    m_all = tl.load(m_part_ptr + (t * SPLITS + offs_s) * H + h)
    m_max = tl.max(m_all, 0)
    w = tl.where(m_all > float("-inf"), tl.exp2(m_all - m_max), 0.0)
    l_all = tl.load(l_part_ptr + (t * SPLITS + offs_s) * H + h)
    L = tl.sum(w * l_all, 0)
    o_all = tl.load(o_part_ptr + ((t * SPLITS + offs_s) * H + h)[:, None] * D_N + offs_d[None, :])
    acc = tl.sum(o_all * w[:, None], 0)
    tl.store(o_ptr + pid * D_N + offs_d, (acc / L).to(tl.bfloat16))
    tl.store(lse_ptr + pid, m_max + tl.log2(L))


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

    device = q_nope.device
    H, D_N, D_P = 16, 512, 64

    need = (192 + num_tokens - 1) // num_tokens
    splits = 1
    while splits < need and splits < 16:
        splits *= 2

    cnt = torch.empty((num_tokens,), dtype=torch.int32, device=device)
    cid = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    o_part = torch.empty((num_tokens, splits, H, D_N), dtype=torch.float32, device=device)
    m_part = torch.empty((num_tokens, splits, H), dtype=torch.float32, device=device)
    l_part = torch.empty((num_tokens, splits, H), dtype=torch.float32, device=device)
    out = torch.empty((num_tokens, H, D_N), dtype=torch.bfloat16, device=device)
    lse = torch.empty((num_tokens, H), dtype=torch.float32, device=device)

    _dsa_compact[(num_tokens,)](
        sparse_indices, sparse_indices.stride(0), cid, cnt,
        TOPK=topk, num_warps=8,
    )

    _dsa_attn[(num_tokens, splits)](
        q_nope, q_pe, ckv_cache, kpe_cache, cid, cnt,
        o_part, m_part, l_part,
        float(sm_scale) * 1.4426950408889634,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        TOPK=topk, H=H, D_N=D_N, D_P=D_P, PS=page_size,
        SPLITS=splits, BLOCK_N=16,
        num_warps=4, num_stages=2,
    )

    _dsa_merge[(num_tokens * H,)](
        o_part, m_part, l_part, out, lse,
        H=H, D_N=D_N, SPLITS=splits,
        num_warps=4,
    )

    return out, lse
