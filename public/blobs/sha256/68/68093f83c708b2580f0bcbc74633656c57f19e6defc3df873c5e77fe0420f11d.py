import math

import torch
import triton
import triton.language as tl

LOG2E = math.log2(math.e)


@triton.jit
def _dsa_sparse_attn(
    q_nope_ptr, q_pe_ptr, kc_ptr, kp_ptr, idx_ptr, out_ptr, lse_ptr,
    sm_scale,
    s_qn_t, s_qn_h, s_qn_d,
    s_qp_t, s_qp_h, s_qp_d,
    s_kc_p, s_kc_o, s_kc_d,
    s_kp_p, s_kp_o, s_kp_d,
    s_ix_t, s_ix_k,
    s_ot, s_oh, s_od,
    s_lt, s_lh,
    num_rows,
    TOPK: tl.constexpr,
    D_PE: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOG2E_C: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_t = tl.program_id(1)

    dA = tl.arange(0, BLOCK_D)
    dB = dA + BLOCK_D
    dC = dA + 2 * BLOCK_D
    dD = dA + 3 * BLOCK_D

    qn_base = q_nope_ptr + pid_t * s_qn_t + pid_h * s_qn_h
    qn0 = tl.load(qn_base + dA * s_qn_d).to(tl.float32)
    qn1 = tl.load(qn_base + dB * s_qn_d).to(tl.float32)
    qn2 = tl.load(qn_base + dC * s_qn_d).to(tl.float32)
    qn3 = tl.load(qn_base + dD * s_qn_d).to(tl.float32)
    qp = tl.load(
        q_pe_ptr + pid_t * s_qp_t + pid_h * s_qp_h + tl.arange(0, D_PE) * s_qp_d
    ).to(tl.float32)

    kk = tl.arange(0, BLOCK_K)
    dpe = tl.arange(0, D_PE)

    m_i = -1e30
    l_i = 0.0
    acc0 = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_D], dtype=tl.float32)

    for k0 in range(0, TOPK, BLOCK_K):
        koff = k0 + kk
        idx = tl.load(idx_ptr + pid_t * s_ix_t + koff * s_ix_k)
        valid = idx >= 0
        row = tl.minimum(tl.where(valid, idx, 0).to(tl.int64), num_rows - 1)
        pg = row // PAGE
        of = row - pg * PAGE
        kc_base = kc_ptr + pg * s_kc_p + of * s_kc_o
        kp_base = kp_ptr + pg * s_kp_p + of * s_kp_o

        qk = tl.sum(
            tl.load(kc_base[:, None] + dA[None, :] * s_kc_d).to(tl.float32) * qn0[None, :],
            axis=1,
        )
        qk += tl.sum(
            tl.load(kc_base[:, None] + dB[None, :] * s_kc_d).to(tl.float32) * qn1[None, :],
            axis=1,
        )
        qk += tl.sum(
            tl.load(kc_base[:, None] + dC[None, :] * s_kc_d).to(tl.float32) * qn2[None, :],
            axis=1,
        )
        qk += tl.sum(
            tl.load(kc_base[:, None] + dD[None, :] * s_kc_d).to(tl.float32) * qn3[None, :],
            axis=1,
        )
        qk += tl.sum(
            tl.load(kp_base[:, None] + dpe[None, :] * s_kp_d).to(tl.float32) * qp[None, :],
            axis=1,
        )

        qk = qk * sm_scale
        qk = tl.where(valid, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp2((m_i - m_new) * LOG2E_C)
        p = tl.exp2((qk - m_new) * LOG2E_C)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

        acc0 = acc0 * alpha + tl.sum(
            p[:, None] * tl.load(kc_base[:, None] + dA[None, :] * s_kc_d).to(tl.float32),
            axis=0,
        )
        acc1 = acc1 * alpha + tl.sum(
            p[:, None] * tl.load(kc_base[:, None] + dB[None, :] * s_kc_d).to(tl.float32),
            axis=0,
        )
        acc2 = acc2 * alpha + tl.sum(
            p[:, None] * tl.load(kc_base[:, None] + dC[None, :] * s_kc_d).to(tl.float32),
            axis=0,
        )
        acc3 = acc3 * alpha + tl.sum(
            p[:, None] * tl.load(kc_base[:, None] + dD[None, :] * s_kc_d).to(tl.float32),
            axis=0,
        )

    inv_l = 1.0 / l_i
    o_base = out_ptr + pid_t * s_ot + pid_h * s_oh
    tl.store(o_base + dA * s_od, (acc0 * inv_l).to(tl.bfloat16))
    tl.store(o_base + dB * s_od, (acc1 * inv_l).to(tl.bfloat16))
    tl.store(o_base + dC * s_od, (acc2 * inv_l).to(tl.bfloat16))
    tl.store(o_base + dD * s_od, (acc3 * inv_l).to(tl.bfloat16))
    lse_val = m_i * LOG2E_C + tl.log2(l_i)
    tl.store(lse_ptr + pid_t * s_lt + pid_h * s_lh, lse_val)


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

    out = torch.empty(
        (num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty(
        (num_tokens, num_qo_heads), dtype=torch.float32, device=device
    )

    num_rows = num_pages * page_size
    grid = (num_qo_heads, num_tokens)
    _dsa_sparse_attn[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        num_rows,
        TOPK=topk,
        D_PE=head_dim_kpe,
        PAGE=page_size,
        BLOCK_K=64,
        BLOCK_D=128,
        LOG2E_C=LOG2E,
        num_warps=8,
    )
    return out, lse
