import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _dsa_partial_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, idx_ptr,
    pacc_ptr, pm_ptr, pl_ptr,
    sqn0, sqn1, sqn2,
    sqp0, sqp1, sqp2,
    sck0, sck1, sck2,
    skp0, skp1, skp2,
    six0, six1,
    spacc0, spacc1, spacc2,
    spm0, spm1, spm2,
    spl0, spl1, spl2,
    qk_scale,
    H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
    PAGE: tl.constexpr, BLOCK_K: tl.constexpr,
    KEYS_PER_SPLIT: tl.constexpr, CHUNK: tl.constexpr,
):
    t = tl.program_id(0)
    ks = tl.program_id(1)
    ds = tl.program_id(2)
    h_offs = tl.arange(0, H)
    d_offs = tl.arange(0, D)
    dp_offs = tl.arange(0, DP)
    c_offs = ds * CHUNK + tl.arange(0, CHUNK)

    qnT = tl.load(q_nope_ptr + t * sqn0 + d_offs[:, None] * sqn2 + h_offs[None, :] * sqn1)
    qpT = tl.load(q_pe_ptr + t * sqp0 + dp_offs[:, None] * sqp2 + h_offs[None, :] * sqp1)

    m_i = tl.full((H,), float("-inf"), tl.float32)
    l_i = tl.zeros((H,), tl.float32)
    acc = tl.zeros((H, CHUNK), tl.float32)

    k_base = ks * KEYS_PER_SPLIT
    for k0 in range(0, KEYS_PER_SPLIT, BLOCK_K):
        ko = tl.arange(0, BLOCK_K)
        idx = tl.load(idx_ptr + t * six0 + (k_base + k0 + ko) * six1)
        if tl.max(idx) >= 0:
            valid = idx >= 0
            rows = tl.where(valid, idx, 0)
            page = (rows // PAGE).to(tl.int64)
            inpage = (rows % PAGE).to(tl.int64)
            crow = ckv_ptr + page * sck0 + inpage * sck1
            krow = kpe_ptr + page * skp0 + inpage * skp1

            kc = tl.load(crow[:, None] + (d_offs * sck2)[None, :], mask=valid[:, None], other=0.0)
            kp = tl.load(krow[:, None] + (dp_offs * skp2)[None, :], mask=valid[:, None], other=0.0)

            s = (tl.dot(kc, qnT) + tl.dot(kp, qpT)) * qk_scale
            s = tl.where(valid[:, None], s, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(s, axis=0))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            p = tl.exp2(s - m_safe[None, :])
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha[:, None]
            m_i = m_new

            kcp = tl.load(crow[:, None] + (c_offs * sck2)[None, :], mask=valid[:, None], other=0.0)
            acc += tl.dot(tl.trans(p).to(tl.bfloat16), kcp)

    tl.store(pacc_ptr + t * spacc0 + ks * spacc1 + h_offs[:, None] * spacc2 + c_offs[None, :], acc)
    tl.store(pm_ptr + t * spm0 + ks * spm1 + h_offs * spm2, m_i)
    tl.store(pl_ptr + t * spl0 + ks * spl1 + h_offs * spl2, l_i)


@triton.jit
def _dsa_merge_kernel(
    pacc_ptr, pm_ptr, pl_ptr, out_ptr, lse_ptr,
    spacc0, spacc1, spacc2,
    spm0, spm1, spm2,
    spl0, spl1, spl2,
    sout0, sout1, sout2,
    slse0, slse1,
    H: tl.constexpr, CHUNK: tl.constexpr, KSPLIT: tl.constexpr,
):
    t = tl.program_id(0)
    ds = tl.program_id(1)
    h_offs = tl.arange(0, H)
    ks_offs = tl.arange(0, KSPLIT)
    c_offs = ds * CHUNK + tl.arange(0, CHUNK)

    pm = tl.load(pm_ptr + t * spm0 + ks_offs[:, None] * spm1 + h_offs[None, :] * spm2)
    pl = tl.load(pl_ptr + t * spl0 + ks_offs[:, None] * spl1 + h_offs[None, :] * spl2)

    m_g = tl.max(pm, axis=0)
    m_gs = tl.where(m_g == float("-inf"), 0.0, m_g)
    w = tl.exp2(pm - m_gs[None, :])
    denom = tl.sum(w * pl, axis=0)

    pa = tl.load(
        pacc_ptr + t * spacc0 + ks_offs[:, None, None] * spacc1
        + h_offs[None, :, None] * spacc2 + c_offs[None, None, :]
    )
    o = tl.sum(w[:, :, None] * pa, axis=0) / denom[:, None]
    tl.store(out_ptr + t * sout0 + h_offs[:, None] * sout1 + c_offs[None, :] * sout2, o.to(tl.bfloat16))
    if ds == 0:
        lse = m_g + tl.log2(denom)
        tl.store(lse_ptr + t * slse0 + h_offs * slse1, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    topk = sparse_indices.shape[-1]

    device = q_nope.device
    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=device)

    KSPLIT = 4
    DSPLIT = 4
    keys_per_split = topk // KSPLIT
    chunk = head_dim_ckv // DSPLIT

    pacc = torch.empty((num_tokens, KSPLIT, num_qo_heads, head_dim_ckv), dtype=torch.float32, device=device)
    pm = torch.empty((num_tokens, KSPLIT, num_qo_heads), dtype=torch.float32, device=device)
    pl = torch.empty_like(pm)

    _dsa_partial_kernel[(num_tokens, KSPLIT, DSPLIT)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, pacc, pm, pl,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        pacc.stride(0), pacc.stride(1), pacc.stride(2),
        pm.stride(0), pm.stride(1), pm.stride(2),
        pl.stride(0), pl.stride(1), pl.stride(2),
        sm_scale * _LOG2E,
        H=num_qo_heads, D=head_dim_ckv, DP=head_dim_kpe,
        PAGE=page_size, BLOCK_K=32,
        KEYS_PER_SPLIT=keys_per_split, CHUNK=chunk,
        num_warps=8, num_stages=1,
    )
    _dsa_merge_kernel[(num_tokens, DSPLIT)](
        pacc, pm, pl, out, lse,
        pacc.stride(0), pacc.stride(1), pacc.stride(2),
        pm.stride(0), pm.stride(1), pm.stride(2),
        pl.stride(0), pl.stride(1), pl.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        H=num_qo_heads, CHUNK=chunk, KSPLIT=KSPLIT,
        num_warps=4, num_stages=1,
    )
    return out, lse
