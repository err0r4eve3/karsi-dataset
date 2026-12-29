import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _dsa_compact(idx_ptr, compact_ptr, count_ptr, idx_s0, idx_s1,
                 TOPK: tl.constexpr):
    t = tl.program_id(0)
    offs = tl.arange(0, TOPK)
    idx = tl.load(idx_ptr + t * idx_s0 + offs * idx_s1)
    valid = idx >= 0
    v = valid.to(tl.int32)
    pos = tl.cumsum(v, axis=0) - 1
    tl.store(compact_ptr + t * TOPK + pos, idx, mask=valid)
    tl.store(count_ptr + t, tl.sum(v, axis=0))


@triton.jit
def _dsa_attn(q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, compact_ptr,
              count_ptr, out_ptr, lse_ptr, sm_scale,
              sq0, sq1, sq2, spq0, spq1, spq2,
              ks0, ks1, ks2, kps0, kps1, kps2,
              so0, so1, so2, sl0, sl1,
              LOG2E: tl.constexpr, NQH: tl.constexpr,
              DCKV: tl.constexpr, DKPE: tl.constexpr, TOPK: tl.constexpr,
              PAGE: tl.constexpr, BLOCK_N: tl.constexpr, DCH: tl.constexpr):
    t = tl.program_id(0)
    cnt = tl.load(count_ptr + t)

    offs_h = tl.arange(0, NQH)
    offs_c0 = tl.arange(0, DCH)
    offs_c1 = DCH + tl.arange(0, DCH)
    offs_pk = tl.arange(0, DKPE)

    qnb = q_nope_ptr + t * sq0
    qnT0 = tl.load(qnb + offs_c0[:, None] * sq2 + offs_h[None, :] * sq1)
    qnT1 = tl.load(qnb + offs_c1[:, None] * sq2 + offs_h[None, :] * sq1)
    qpb = q_pe_ptr + t * spq0
    qpT = tl.load(qpb + offs_pk[:, None] * spq2 + offs_h[None, :] * spq1)

    m_i = tl.full([NQH], float("-inf"), tl.float32)
    l_i = tl.zeros([NQH], tl.float32)
    acc0 = tl.zeros([NQH, DCH], tl.float32)
    acc1 = tl.zeros([NQH, DCH], tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    for n0 in range(0, cnt, BLOCK_N):
        nm = offs_n < (cnt - n0)
        cidx = tl.load(compact_ptr + t * TOPK + n0 + offs_n, mask=nm, other=0)
        page = cidx // PAGE
        rinc = cidx % PAGE
        koff = page * ks0 + rinc * ks1
        poff = page * kps0 + rinc * kps1
        kc0 = tl.load(ckv_ptr + koff[:, None] + offs_c0[None, :] * ks2,
                      mask=nm[:, None], other=0.0)
        kc1 = tl.load(ckv_ptr + koff[:, None] + offs_c1[None, :] * ks2,
                      mask=nm[:, None], other=0.0)
        kp = tl.load(kpe_ptr + poff[:, None] + offs_pk[None, :] * kps2,
                     mask=nm[:, None], other=0.0)

        lgT = tl.dot(kc0, qnT0) + tl.dot(kc1, qnT1) + tl.dot(kp, qpT)
        lgT = tl.where(nm[:, None], lgT * sm_scale, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(lgT, axis=0))
        pT = tl.exp2((lgT - m_new[None, :]) * LOG2E)
        alpha = tl.exp2((m_i - m_new) * LOG2E)
        l_i = l_i * alpha + tl.sum(pT, axis=0)
        m_i = m_new

        pmat = tl.trans(pT).to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(pmat, kc0)
        acc1 = acc1 * alpha[:, None] + tl.dot(pmat, kc1)

    out0 = acc0 / l_i[:, None]
    out1 = acc1 / l_i[:, None]
    ob = out_ptr + t * so0
    tl.store(ob + offs_h[:, None] * so1 + offs_c0[None, :] * so2,
             out0.to(tl.bfloat16))
    tl.store(ob + offs_h[:, None] * so1 + offs_c1[None, :] * so2,
             out1.to(tl.bfloat16))
    lse = m_i * LOG2E + tl.log2(l_i)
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
    assert sparse_indices.shape[-1] == topk
    assert ckv_cache.shape[1] == page_size

    device = q_nope.device
    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv),
                      dtype=torch.bfloat16, device=device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32,
                      device=device)
    if num_tokens == 0:
        return out, lse

    compact = torch.empty((num_tokens, topk), dtype=torch.int32,
                          device=device)
    counts = torch.empty((num_tokens,), dtype=torch.int32, device=device)

    _dsa_compact[(num_tokens,)](
        sparse_indices, compact, counts,
        sparse_indices.stride(0), sparse_indices.stride(1),
        TOPK=topk, num_warps=8)

    _dsa_attn[(num_tokens,)](
        q_nope, q_pe, ckv_cache, kpe_cache, compact, counts, out, lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        LOG2E=_LOG2E, NQH=num_qo_heads, DCKV=head_dim_ckv,
        DKPE=head_dim_kpe, TOPK=topk, PAGE=page_size,
        BLOCK_N=32, DCH=256, num_warps=8, num_stages=1)

    return out, lse
