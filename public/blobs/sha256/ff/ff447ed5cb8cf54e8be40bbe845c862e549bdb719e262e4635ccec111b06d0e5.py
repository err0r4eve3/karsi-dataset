import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _dsa_attn_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, idx_ptr, out_ptr, lse_ptr,
    sqn0, sqn1, sqn2,
    sqp0, sqp1, sqp2,
    sck0, sck1, sck2,
    skp0, skp1, skp2,
    six0, six1,
    sout0, sout1, sout2,
    slse0, slse1,
    qk_scale,
    TOPK: tl.constexpr, H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
    PAGE: tl.constexpr, BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    h_offs = tl.arange(0, H)
    d_offs = tl.arange(0, D)
    dp_offs = tl.arange(0, DP)

    qn = tl.load(q_nope_ptr + t * sqn0 + h_offs[:, None] * sqn1 + d_offs[None, :] * sqn2)
    qp = tl.load(q_pe_ptr + t * sqp0 + h_offs[:, None] * sqp1 + dp_offs[None, :] * sqp2)

    m_i = tl.full((H,), float("-inf"), tl.float32)
    l_i = tl.zeros((H,), tl.float32)
    acc = tl.zeros((H, D), tl.float32)

    for k0 in range(0, TOPK, BLOCK_K):
        ko = tl.arange(0, BLOCK_K)
        idx = tl.load(idx_ptr + t * six0 + (k0 + ko) * six1)
        valid = idx >= 0
        rows = tl.where(valid, idx, 0)
        page = (rows // PAGE).to(tl.int64)
        inpage = (rows % PAGE).to(tl.int64)
        crow = ckv_ptr + page * sck0 + inpage * sck1
        krow = kpe_ptr + page * skp0 + inpage * skp1

        kc_t = tl.load(crow[None, :] + (d_offs * sck2)[:, None], mask=valid[None, :], other=0.0)
        logits = tl.dot(qn, kc_t)

        kp_t = tl.load(krow[None, :] + (dp_offs * skp2)[:, None], mask=valid[None, :], other=0.0)
        logits += tl.dot(qp, kp_t)

        s = logits * qk_scale
        s = tl.where(valid[None, :], s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        m_i = m_new

        kc = tl.load(crow[:, None] + (d_offs * sck2)[None, :], mask=valid[:, None], other=0.0)
        acc += tl.dot(p.to(tl.bfloat16), kc)

    o = acc / l_i[:, None]
    tl.store(out_ptr + t * sout0 + h_offs[:, None] * sout1 + d_offs[None, :] * sout2, o.to(tl.bfloat16))
    lse = m_i + tl.log2(l_i)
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

    _dsa_attn_kernel[(num_tokens,)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        sm_scale * _LOG2E,
        TOPK=topk, H=num_qo_heads, D=head_dim_ckv, DP=head_dim_kpe,
        PAGE=page_size, BLOCK_K=32,
        num_warps=4, num_stages=1,
    )
    return out, lse
