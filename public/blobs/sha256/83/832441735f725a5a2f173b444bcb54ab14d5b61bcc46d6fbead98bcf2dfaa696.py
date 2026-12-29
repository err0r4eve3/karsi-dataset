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
    KEYS_PER_SPLIT: tl.constexpr,
):
    t = tl.program_id(0)
    ks = tl.program_id(1)
    h_offs = tl.arange(0, H)
    d_offs = tl.arange(0, D)
    dp_offs = tl.arange(0, DP)

    qnT = tl.load(q_nope_ptr + t * sqn0 + d_offs[:, None] * sqn2 + h_offs[None, :] * sqn1)
    qpT = tl.load(q_pe_ptr + t * sqp0 + dp_offs[:, None] * sqp2 + h_offs[None, :] * sqp1)

    m_i = tl.full((H,), float("-inf"), tl.float32)
    l_i = tl.zeros((H,), tl.float32)
    acc = tl.zeros((H, D), tl.float32)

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

            acc += tl.dot(tl.trans(p).to(tl.bfloat16), kc)

    tl.store(pacc_ptr + t * spacc0 + ks * spacc1 + h_offs[:, None] * spacc2 + d_offs[None, :], acc)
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
    H: tl.constexpr, D: tl.constexpr, KSPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid // H
    h = pid % H
    ks_offs = tl.arange(0, KSPLIT)
    d_offs = tl.arange(0, D)

    pm = tl.load(pm_ptr + t * spm0 + h * spm2 + ks_offs * spm1)
    pl = tl.load(pl_ptr + t * spl0 + h * spl2 + ks_offs * spl1)

    m_g = tl.max(pm, axis=0)
    m_gs = tl.where(m_g == float("-inf"), 0.0, m_g)
    w = tl.exp2(pm - m_gs)
    denom = tl.sum(w * pl, axis=0)

    pa = tl.load(pacc_ptr + t * spacc0 + h * spacc2 + ks_offs[:, None] * spacc1 + d_offs[None, :])
    o = tl.sum(w[:, None] * pa, axis=0) / denom
    tl.store(out_ptr + t * sout0 + h * sout1 + d_offs * sout2, o.to(tl.bfloat16))
    lse = m_g + tl.log2(denom)
    tl.store(lse_ptr + t * slse0 + h * slse1, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    topk = sparse_indices.shape[-1]

    device = q_nope.device
    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=device)

    KSPLIT = 16
    keys_per_split = topk // KSPLIT

    pacc = torch.empty((num_tokens, KSPLIT, num_qo_heads, head_dim_ckv), dtype=torch.float32, device=device)
    pm = torch.empty((num_tokens, KSPLIT, num_qo_heads), dtype=torch.float32, device=device)
    pl = torch.empty_like(pm)

    _dsa_partial_kernel[(num_tokens, KSPLIT)](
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
        KEYS_PER_SPLIT=keys_per_split,
        num_warps=8, num_stages=2,
    )
    _dsa_merge_kernel[(num_tokens * num_qo_heads,)](
        pacc, pm, pl, out, lse,
        pacc.stride(0), pacc.stride(1), pacc.stride(2),
        pm.stride(0), pm.stride(1), pm.stride(2),
        pl.stride(0), pl.stride(1), pl.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        H=num_qo_heads, D=head_dim_ckv, KSPLIT=KSPLIT,
        num_warps=4, num_stages=1,
    )
    return out, lse
