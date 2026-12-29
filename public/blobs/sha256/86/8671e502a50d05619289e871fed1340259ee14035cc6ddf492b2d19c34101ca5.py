import math
import torch
import triton
import triton.language as tl


@triton.jit
def _dsa_attn_kernel(
    qn_ptr, qp_ptr, ckv_ptr, kpe_ptr, idx_ptr, out_ptr, lse_ptr,
    sm_scale,
    stride_qnt, stride_qnh, stride_qnd,
    stride_qpt, stride_qph, stride_qpd,
    stride_ckp, stride_cks, stride_ckd,
    stride_kpp, stride_kps, stride_kpd,
    stride_it, stride_itk,
    stride_ot, stride_oh, stride_od,
    TOPK: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    D_CKV: tl.constexpr,
    D_KPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    pid = tl.program_id(0)
    t = pid // NUM_HEADS
    h = pid % NUM_HEADS

    offs_d = tl.arange(0, D_CKV)
    offs_p = tl.arange(0, D_KPE)

    qn = tl.load(qn_ptr + t * stride_qnt + h * stride_qnh + offs_d * stride_qnd).to(tl.float32)
    qp = tl.load(qp_ptr + t * stride_qpt + h * stride_qph + offs_p * stride_qpd).to(tl.float32)

    m_i = tl.full([], float("-inf"), tl.float32)
    l_i = tl.full([], 0.0, tl.float32)
    acc = tl.zeros([D_CKV], dtype=tl.float32)

    idx_base = idx_ptr + t * stride_it

    for start in range(0, TOPK, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        idx = tl.load(idx_base + offs_n * stride_itk)
        valid = idx >= 0
        safe = tl.where(valid, idx, 0)
        page = (safe // PAGE_SIZE).to(tl.int64)
        poff = (safe % PAGE_SIZE).to(tl.int64)
        cbase = page * stride_ckp + poff * stride_cks
        pbase = page * stride_kpp + poff * stride_kps

        kn = tl.load(ckv_ptr + cbase[:, None] + offs_d[None, :] * stride_ckd,
                     mask=valid[:, None], other=0.0).to(tl.float32)
        kp = tl.load(kpe_ptr + pbase[:, None] + offs_p[None, :] * stride_kpd,
                     mask=valid[:, None], other=0.0).to(tl.float32)

        logits = tl.sum(kn * qn[None, :], axis=1) + tl.sum(kp * qp[None, :], axis=1)
        logits = logits * (sm_scale * LOG2E)
        logits = tl.where(valid, logits, float("-inf"))

        blk_max = tl.max(logits, axis=0)
        m_new = tl.maximum(m_i, blk_max)
        alpha = tl.where(m_new > float("-inf"), tl.exp2(m_i - m_new), 0.0)
        p = tl.where(valid, tl.exp2(logits - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * kn, axis=0)
        m_i = m_new

    out = acc / l_i
    out_offs = t * stride_ot + h * stride_oh + offs_d * stride_od
    tl.store(out_ptr + out_offs, out.to(tl.bfloat16))
    lse = m_i + tl.log2(l_i)
    tl.store(lse_ptr + t * NUM_HEADS + h, lse)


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

    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=q_nope.device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=q_nope.device)

    BLOCK_N = 16
    grid = (num_tokens * num_qo_heads,)
    _dsa_attn_kernel[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        TOPK=topk,
        NUM_HEADS=num_qo_heads,
        D_CKV=head_dim_ckv,
        D_KPE=head_dim_kpe,
        PAGE_SIZE=page_size,
        BLOCK_N=BLOCK_N,
        num_warps=8,
        num_stages=1,
    )
    return out, lse
