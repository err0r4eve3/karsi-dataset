import torch
import triton
import triton.language as tl

INV_LN2 = tl.constexpr(1.4426950408889634)


@triton.jit
def _dsa_fused(q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, idx_ptr, out_ptr, lse_ptr,
               sm_scale,
               s_qn_tok, s_qn_h, s_qp_tok, s_qp_h,
               s_ckv_pg, s_ckv_row, s_kpe_pg, s_kpe_row,
               s_idx_tok, s_out_tok, s_out_h,
               NUM_HEADS: tl.constexpr, D_CKV: tl.constexpr, D_KPE: tl.constexpr,
               TOPK: tl.constexpr, PAGE: tl.constexpr, BLOCK_K: tl.constexpr,
               BLOCK_D: tl.constexpr):
    tok = tl.program_id(0)
    offs_h = tl.arange(0, NUM_HEADS)
    offs_k = tl.arange(0, BLOCK_K)
    offs_e = tl.arange(0, D_KPE)
    offs_c = tl.arange(0, BLOCK_D)

    qn_base = q_nope_ptr + tok * s_qn_tok + offs_h[:, None] * s_qn_h
    qp = tl.load(q_pe_ptr + tok * s_qp_tok + offs_h[:, None] * s_qp_h + offs_e[None, :])
    q0 = tl.load(qn_base + (0 * BLOCK_D + offs_c)[None, :])
    q1 = tl.load(qn_base + (1 * BLOCK_D + offs_c)[None, :])
    q2 = tl.load(qn_base + (2 * BLOCK_D + offs_c)[None, :])
    q3 = tl.load(qn_base + (3 * BLOCK_D + offs_c)[None, :])

    m_i = tl.full([NUM_HEADS], float('-inf'), tl.float32)
    l_i = tl.zeros([NUM_HEADS], tl.float32)
    acc0 = tl.zeros([NUM_HEADS, BLOCK_D], tl.float32)
    acc1 = tl.zeros([NUM_HEADS, BLOCK_D], tl.float32)
    acc2 = tl.zeros([NUM_HEADS, BLOCK_D], tl.float32)
    acc3 = tl.zeros([NUM_HEADS, BLOCK_D], tl.float32)

    idx_base = idx_ptr + tok * s_idx_tok
    for k0 in range(0, TOPK, BLOCK_K):
        idx = tl.load(idx_base + k0 + offs_k)
        valid = idx >= 0
        page = idx // PAGE
        row = idx % PAGE
        koff = page * s_ckv_pg + row * s_ckv_row
        poff = page * s_kpe_pg + row * s_kpe_row

        kc0 = tl.load(ckv_ptr + koff[:, None] + (0 * BLOCK_D + offs_c)[None, :],
                      mask=valid[:, None], other=0.0)
        kc1 = tl.load(ckv_ptr + koff[:, None] + (1 * BLOCK_D + offs_c)[None, :],
                      mask=valid[:, None], other=0.0)
        kc2 = tl.load(ckv_ptr + koff[:, None] + (2 * BLOCK_D + offs_c)[None, :],
                      mask=valid[:, None], other=0.0)
        kc3 = tl.load(ckv_ptr + koff[:, None] + (3 * BLOCK_D + offs_c)[None, :],
                      mask=valid[:, None], other=0.0)
        kp = tl.load(kpe_ptr + poff[:, None] + offs_e[None, :],
                     mask=valid[:, None], other=0.0)

        lg = (tl.dot(q0, tl.trans(kc0)) + tl.dot(q1, tl.trans(kc1))
              + tl.dot(q2, tl.trans(kc2)) + tl.dot(q3, tl.trans(kc3))
              + tl.dot(qp, tl.trans(kp)))
        lg = lg * sm_scale
        lg = tl.where(valid[None, :], lg, float('-inf'))

        m_new = tl.maximum(m_i, tl.max(lg, axis=1))
        m_safe = tl.where(m_new == float('-inf'), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(lg - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        pb = p.to(tl.bfloat16)
        a = alpha[:, None]
        acc0 = tl.dot(pb, kc0, acc0 * a)
        acc1 = tl.dot(pb, kc1, acc1 * a)
        acc2 = tl.dot(pb, kc2, acc2 * a)
        acc3 = tl.dot(pb, kc3, acc3 * a)
        m_i = m_safe

    lse = (m_i + tl.log(l_i)) * INV_LN2
    tl.store(lse_ptr + tok * NUM_HEADS + offs_h, lse)
    li = l_i[:, None]
    ob = out_ptr + tok * s_out_tok + offs_h[:, None] * s_out_h
    tl.store(ob + (0 * BLOCK_D + offs_c)[None, :], (acc0 / li).to(tl.bfloat16))
    tl.store(ob + (1 * BLOCK_D + offs_c)[None, :], (acc1 / li).to(tl.bfloat16))
    tl.store(ob + (2 * BLOCK_D + offs_c)[None, :], (acc2 / li).to(tl.bfloat16))
    tl.store(ob + (3 * BLOCK_D + offs_c)[None, :], (acc3 / li).to(tl.bfloat16))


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
    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv),
                      dtype=torch.bfloat16, device=device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=device)

    _dsa_fused[(num_tokens,)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse, sm_scale,
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv_cache.stride(0), ckv_cache.stride(1),
        kpe_cache.stride(0), kpe_cache.stride(1),
        sparse_indices.stride(0),
        out.stride(0), out.stride(1),
        NUM_HEADS=num_qo_heads, D_CKV=head_dim_ckv, D_KPE=head_dim_kpe,
        TOPK=topk, PAGE=page_size, BLOCK_K=32, BLOCK_D=128,
        num_warps=8, num_stages=1,
    )
    return out, lse
