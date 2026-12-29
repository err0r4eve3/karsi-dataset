import torch
import triton
import triton.language as tl


@triton.jit
def _nsa_sparse_attn(
    qn_ptr, qp_ptr, ckv_ptr, kpe_ptr, idx_ptr,
    out_ptr, lse_ptr, opart_ptr, m_ptr, l_ptr,
    sm_scale,
    sqn_t, sqn_h, sqn_d,
    sqp_t, sqp_h, sqp_d,
    sckv_p, sckv_r, sckv_d,
    skpe_p, skpe_r, skpe_d,
    sidx_t, sidx_k,
    num_splits, keys_per_split,
    HEADS: tl.constexpr, BLOCK_N: tl.constexpr,
    D_NOPE: tl.constexpr, D_CHUNK: tl.constexpr, D_KPE: tl.constexpr,
):
    t = tl.program_id(0)
    sp = tl.program_id(1)

    heads = tl.arange(0, HEADS)
    qn_base = qn_ptr + t * sqn_t + heads[:, None] * sqn_h
    qp_base = qp_ptr + t * sqp_t + heads[:, None] * sqp_h

    m = tl.full((HEADS,), -1.0e30, tl.float32)
    l = tl.zeros((HEADS,), tl.float32)
    o0 = tl.zeros((HEADS, D_CHUNK), tl.float32)
    o1 = tl.zeros((HEADS, D_CHUNK), tl.float32)
    o2 = tl.zeros((HEADS, D_CHUNK), tl.float32)
    o3 = tl.zeros((HEADS, D_CHUNK), tl.float32)

    d0 = tl.arange(0, D_CHUNK)
    d1 = D_CHUNK + d0
    d2 = 2 * D_CHUNK + d0
    d3 = 3 * D_CHUNK + d0
    dk = tl.arange(0, D_KPE)

    # Q tiles are loop-invariant: hoist into registers so only one K tile is
    # staged through LDS per dot inside the key loop.
    qc0 = tl.load(qn_base + d0[None, :] * sqn_d)
    qc1 = tl.load(qn_base + d1[None, :] * sqn_d)
    qc2 = tl.load(qn_base + d2[None, :] * sqn_d)
    qc3 = tl.load(qn_base + d3[None, :] * sqn_d)
    qpc = tl.load(qp_base + dk[None, :] * sqp_d)

    n_start = sp * keys_per_split
    n_end = n_start + keys_per_split

    for n0 in tl.range(n_start, n_end, BLOCK_N):
        ns = n0 + tl.arange(0, BLOCK_N)
        idx = tl.load(idx_ptr + t * sidx_t + ns * sidx_k)
        valid = idx != -1
        safe = tl.where(valid, idx, 0)
        page = safe // 64
        row = safe % 64
        koff = page * sckv_p + row * sckv_r
        pkoff = page * skpe_p + row * skpe_r

        acc = tl.zeros((HEADS, BLOCK_N), tl.float32)
        kc = tl.load(ckv_ptr + koff[None, :] + d0[:, None] * sckv_d,
                     mask=valid[None, :], other=0.0)
        acc = tl.dot(qc0, kc, acc)
        kc = tl.load(ckv_ptr + koff[None, :] + d1[:, None] * sckv_d,
                     mask=valid[None, :], other=0.0)
        acc = tl.dot(qc1, kc, acc)
        kc = tl.load(ckv_ptr + koff[None, :] + d2[:, None] * sckv_d,
                     mask=valid[None, :], other=0.0)
        acc = tl.dot(qc2, kc, acc)
        kc = tl.load(ckv_ptr + koff[None, :] + d3[:, None] * sckv_d,
                     mask=valid[None, :], other=0.0)
        acc = tl.dot(qc3, kc, acc)
        kpc = tl.load(kpe_ptr + pkoff[None, :] + dk[:, None] * skpe_d,
                      mask=valid[None, :], other=0.0)
        acc = tl.dot(qpc, kpc, acc)

        x2 = acc * (sm_scale * 1.4426950408889634)
        x2 = tl.where(valid[None, :], x2, float("-inf"))
        m_new = tl.maximum(m, tl.max(x2, axis=1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(x2 - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        pb = p.to(tl.bfloat16)

        o0 = o0 * alpha[:, None]
        o1 = o1 * alpha[:, None]
        o2 = o2 * alpha[:, None]
        o3 = o3 * alpha[:, None]
        kc0 = tl.load(ckv_ptr + koff[:, None] + d0[None, :] * sckv_d,
                      mask=valid[:, None], other=0.0)
        o0 = tl.dot(pb, kc0, o0)
        kc1 = tl.load(ckv_ptr + koff[:, None] + d1[None, :] * sckv_d,
                      mask=valid[:, None], other=0.0)
        o1 = tl.dot(pb, kc1, o1)
        kc2 = tl.load(ckv_ptr + koff[:, None] + d2[None, :] * sckv_d,
                      mask=valid[:, None], other=0.0)
        o2 = tl.dot(pb, kc2, o2)
        kc3 = tl.load(ckv_ptr + koff[:, None] + d3[None, :] * sckv_d,
                      mask=valid[:, None], other=0.0)
        o3 = tl.dot(pb, kc3, o3)

    if num_splits == 1:
        ob_out = out_ptr + t * HEADS * D_NOPE + heads[:, None] * D_NOPE
        tl.store(ob_out + d0[None, :], (o0 / l[:, None]).to(tl.bfloat16))
        tl.store(ob_out + d1[None, :], (o1 / l[:, None]).to(tl.bfloat16))
        tl.store(ob_out + d2[None, :], (o2 / l[:, None]).to(tl.bfloat16))
        tl.store(ob_out + d3[None, :], (o3 / l[:, None]).to(tl.bfloat16))
        tl.store(lse_ptr + t * HEADS + heads, m + tl.log2(l))
    else:
        ob_part = opart_ptr + (t * num_splits + sp) * (HEADS * D_NOPE) + heads[:, None] * D_NOPE
        tl.store(ob_part + d0[None, :], o0)
        tl.store(ob_part + d1[None, :], o1)
        tl.store(ob_part + d2[None, :], o2)
        tl.store(ob_part + d3[None, :], o3)
        tl.store(m_ptr + (t * num_splits + sp) * HEADS + heads, m)
        tl.store(l_ptr + (t * num_splits + sp) * HEADS + heads, l)


@triton.jit
def _nsa_combine(
    opart_ptr, m_ptr, l_ptr, out_ptr, lse_ptr, num_splits,
    HEADS: tl.constexpr, D_NOPE: tl.constexpr, SPLIT_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid // HEADS
    h = pid % HEADS
    ss = tl.arange(0, SPLIT_PAD)
    smask = ss < num_splits
    mbase = m_ptr + (t * num_splits) * HEADS + h
    lbase = l_ptr + (t * num_splits) * HEADS + h
    ms = tl.load(mbase + ss * HEADS, mask=smask, other=-1.0e30)
    ls = tl.load(lbase + ss * HEADS, mask=smask, other=0.0)
    m_tot = tl.max(ms, axis=0)
    l_tot = tl.sum(ls * tl.exp2(ms - m_tot), axis=0)

    d = tl.arange(0, D_NOPE)
    o_acc = tl.zeros((D_NOPE,), tl.float32)
    for s in range(num_splits):
        ms_i = tl.load(mbase + s * HEADS)
        ls_i = tl.load(lbase + s * HEADS)
        w = ls_i * tl.exp2(ms_i - m_tot)
        ov = tl.load(opart_ptr + ((t * num_splits + s) * HEADS + h) * D_NOPE + d)
        o_acc += ov * w

    tl.store(out_ptr + (t * HEADS + h) * D_NOPE + d, (o_acc / l_tot).to(tl.bfloat16))
    tl.store(lse_ptr + t * HEADS + h, m_tot + tl.log2(l_tot))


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
    T = num_tokens

    # split the 2048 sparse keys across programs so T * num_splits fills the
    # 96-CU machine (powers of two keep every block a multiple of BLOCK_N)
    num_splits = 1
    while num_splits < 16 and T * num_splits < 96:
        num_splits *= 2
    keys_per_split = topk // num_splits

    out = torch.empty((T, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((T, num_qo_heads), dtype=torch.float32, device=device)

    if num_splits > 1:
        opart = torch.empty((T, num_splits, num_qo_heads, head_dim_ckv),
                            dtype=torch.float32, device=device)
        mbuf = torch.empty((T, num_splits, num_qo_heads), dtype=torch.float32, device=device)
        lbuf = torch.empty((T, num_splits, num_qo_heads), dtype=torch.float32, device=device)
    else:
        opart = lse
        mbuf = lse
        lbuf = lse

    _nsa_sparse_attn[(T, num_splits)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices,
        out, lse, opart, mbuf, lbuf,
        float(sm_scale),
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        num_splits, keys_per_split,
        HEADS=num_qo_heads, BLOCK_N=64,
        D_NOPE=head_dim_ckv, D_CHUNK=128, D_KPE=head_dim_kpe,
        num_warps=8, num_stages=1,
    )

    if num_splits > 1:
        _nsa_combine[(T * num_qo_heads,)](
            opart, mbuf, lbuf, out, lse,
            num_splits,
            HEADS=num_qo_heads, D_NOPE=head_dim_ckv, SPLIT_PAD=16,
            num_warps=4,
        )

    return out, lse
