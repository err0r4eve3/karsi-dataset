import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_paged_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr,
    kv_indptr_ptr, kv_indices_ptr,
    out_ptr, lse_ptr,
    q_nope_s0, q_nope_s1, q_nope_s2,
    q_pe_s0, q_pe_s1, q_pe_s2,
    ckv_s0, ckv_s2,
    kpe_s0, kpe_s2,
    out_s0, out_s1, out_s2,
    lse_s0, lse_s1,
    sm_scale,
    NUM_QO_HEADS: tl.constexpr,
    HEAD_DIM_CKV: tl.constexpr,
    HEAD_DIM_KPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    beg = tl.load(kv_indptr_ptr + pid)
    end = tl.load(kv_indptr_ptr + pid + 1)
    n_tokens = end - beg

    offs_h = tl.arange(0, NUM_QO_HEADS)
    offs_d = tl.arange(0, HEAD_DIM_CKV)
    offs_pe = tl.arange(0, HEAD_DIM_KPE)

    out_ptrs = out_ptr + pid * out_s0 + offs_h[:, None] * out_s1 + offs_d[None, :] * out_s2
    lse_ptrs = lse_ptr + pid * lse_s0 + offs_h * lse_s1

    if n_tokens <= 0:
        tl.store(out_ptrs, tl.zeros((NUM_QO_HEADS, HEAD_DIM_CKV), dtype=tl.bfloat16))
        tl.store(lse_ptrs, tl.full((NUM_QO_HEADS,), float("-inf"), dtype=tl.float32))
    else:
        qn = tl.load(
            q_nope_ptr + pid * q_nope_s0
            + offs_h[:, None] * q_nope_s1
            + offs_d[None, :] * q_nope_s2
        )
        qp = tl.load(
            q_pe_ptr + pid * q_pe_s0
            + offs_h[:, None] * q_pe_s1
            + offs_pe[None, :] * q_pe_s2
        )

        scale2 = sm_scale * 1.4426950408889634

        m_i = tl.full((NUM_QO_HEADS,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((NUM_QO_HEADS,), dtype=tl.float32)
        acc = tl.zeros((NUM_QO_HEADS, HEAD_DIM_CKV), dtype=tl.float32)

        for start in range(0, n_tokens, BLOCK_N):
            offs_n = start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_tokens
            tok = tl.load(kv_indices_ptr + beg + offs_n, mask=mask_n, other=0).to(tl.int64)

            kc = tl.load(
                ckv_ptr + tok[:, None] * ckv_s0 + offs_d[None, :] * ckv_s2,
                mask=mask_n[:, None],
                other=0.0,
            )
            kp = tl.load(
                kpe_ptr + tok[:, None] * kpe_s0 + offs_pe[None, :] * kpe_s2,
                mask=mask_n[:, None],
                other=0.0,
            )

            qk = tl.dot(qn, tl.trans(kc)) + tl.dot(qp, tl.trans(kp))
            qk = qk * scale2
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kc)
            m_i = m_new

        out = acc / l_i[:, None]
        lse = m_i + tl.log2(l_i)

        tl.store(out_ptrs, out.to(tl.bfloat16))
        tl.store(lse_ptrs, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1
    assert len_indptr == batch_size + 1

    device = q_nope.device
    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    grid = (batch_size,)
    _mla_paged_decode_kernel[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        float(sm_scale),
        NUM_QO_HEADS=16,
        HEAD_DIM_CKV=512,
        HEAD_DIM_KPE=64,
        BLOCK_N=32,
        num_warps=4,
        num_stages=1,
    )

    return output, lse
