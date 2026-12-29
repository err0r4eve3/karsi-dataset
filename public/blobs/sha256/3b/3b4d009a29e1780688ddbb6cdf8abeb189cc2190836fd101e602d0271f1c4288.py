import torch
import triton
import triton.language as tl


@triton.jit
def _mla_paged_decode_kernel(
    Qn_ptr, Qp_ptr, Ckv_ptr, Kpe_ptr, Indptr_ptr, Indices_ptr,
    Out_ptr, Lse_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_indptr, stride_indices,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    sm_scale,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    KPE_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    offs_m = tl.arange(0, NUM_HEADS)
    offs_d = tl.arange(0, BLOCK_D)
    offs_kpe = tl.arange(0, KPE_DIM)
    offs_n0 = tl.arange(0, BLOCK_N)

    start = tl.load(Indptr_ptr + b * stride_indptr)
    end = tl.load(Indptr_ptr + (b + 1) * stride_indptr)

    qn_base = Qn_ptr + b * stride_qn_b + offs_m[:, None] * stride_qn_h
    qp_base = Qp_ptr + b * stride_qp_b + offs_m[:, None] * stride_qp_h

    acc0 = tl.zeros([NUM_HEADS, BLOCK_D], dtype=tl.float32)
    acc1 = tl.zeros([NUM_HEADS, BLOCK_D], dtype=tl.float32)
    acc2 = tl.zeros([NUM_HEADS, BLOCK_D], dtype=tl.float32)
    acc3 = tl.zeros([NUM_HEADS, BLOCK_D], dtype=tl.float32)
    m_i = tl.full([NUM_HEADS], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([NUM_HEADS], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634
    n_tokens = end - start
    num_blocks = (n_tokens + BLOCK_N - 1) // BLOCK_N

    for blk in range(0, num_blocks):
        offs_n = start + blk * BLOCK_N + offs_n0
        mask_n = offs_n < end
        tok = tl.load(Indices_ptr + offs_n * stride_indices, mask=mask_n, other=0)
        kbase = Ckv_ptr + tok[:, None] * stride_ckv_p
        q = tl.load(qn_base + (0 * BLOCK_D + offs_d)[None, :] * stride_qn_d)
        k = tl.load(kbase + (0 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k))
        q = tl.load(qn_base + (1 * BLOCK_D + offs_d)[None, :] * stride_qn_d)
        k = tl.load(kbase + (1 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k), logits)
        q = tl.load(qn_base + (2 * BLOCK_D + offs_d)[None, :] * stride_qn_d)
        k = tl.load(kbase + (2 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k), logits)
        q = tl.load(qn_base + (3 * BLOCK_D + offs_d)[None, :] * stride_qn_d)
        k = tl.load(kbase + (3 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k), logits)
        qp = tl.load(qp_base + offs_kpe[None, :] * stride_qp_d)
        kp = tl.load(
            Kpe_ptr + tok[:, None] * stride_kpe_p + offs_kpe[None, :] * stride_kpe_d,
            mask=mask_n[:, None], other=0.0,
        )
        logits = tl.dot(qp, tl.trans(kp), logits)
        logits = logits * qk_scale
        logits = tl.where(mask_n[None, :], logits, float("-inf"))

        m_ij = tl.max(logits, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(logits - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        p_bf = p.to(tl.bfloat16)
        v = tl.load(kbase + (0 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, v)
        v = tl.load(kbase + (1 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, v)
        v = tl.load(kbase + (2 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        acc2 = acc2 * alpha[:, None] + tl.dot(p_bf, v)
        v = tl.load(kbase + (3 * BLOCK_D + offs_d)[None, :] * stride_ckv_d, mask=mask_n[:, None], other=0.0)
        acc3 = acc3 * alpha[:, None] + tl.dot(p_bf, v)

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    inv_l = 1.0 / l_safe
    out_base = Out_ptr + b * stride_out_b + offs_m[:, None] * stride_out_h
    tl.store(out_base + (0 * BLOCK_D + offs_d)[None, :] * stride_out_d, (acc0 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_base + (1 * BLOCK_D + offs_d)[None, :] * stride_out_d, (acc1 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_base + (2 * BLOCK_D + offs_d)[None, :] * stride_out_d, (acc2 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_base + (3 * BLOCK_D + offs_d)[None, :] * stride_out_d, (acc3 * inv_l[:, None]).to(tl.bfloat16))
    lse_val = tl.where(l_i > 0.0, m_i + tl.log2(l_safe), float("-inf"))
    tl.store(Lse_ptr + b * stride_lse_b + offs_m * stride_lse_h, lse_val)


def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    device = q_nope.device
    output = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)
    BLOCK_N = 64
    BLOCK_D = 128
    grid = (batch_size,)
    _mla_paged_decode_kernel[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        kv_indptr.stride(0), kv_indices.stride(0),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        sm_scale,
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        NUM_HEADS=16,
        KPE_DIM=64,
        num_warps=8,
        num_stages=1,
    )
    return output, lse
