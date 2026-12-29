import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, kv_indptr_ptr, kv_indices_ptr,
    out_ptr, lse_ptr,
    sm_scale,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_n, stride_ckv_d,
    stride_kpe_n, stride_kpe_d,
    stride_indptr, stride_idx,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.arange(0, 16)
    d128 = tl.arange(0, BLOCK_D)
    d64 = tl.arange(0, 64)

    b_start = tl.load(kv_indptr_ptr + b * stride_indptr).to(tl.int64)
    b_end = tl.load(kv_indptr_ptr + (b + 1) * stride_indptr).to(tl.int64)
    L = (b_end - b_start).to(tl.int32)

    m = tl.full((16,), -float("inf"), tl.float32)
    l = tl.zeros((16,), tl.float32)
    acc0 = tl.zeros((16, BLOCK_D), tl.float32)
    acc1 = tl.zeros((16, BLOCK_D), tl.float32)
    acc2 = tl.zeros((16, BLOCK_D), tl.float32)
    acc3 = tl.zeros((16, BLOCK_D), tl.float32)
    scale = sm_scale * 1.4426950408889634

    for n0 in range(0, L, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < L
        tok = tl.load(
            kv_indices_ptr + (b_start + offs_n.to(tl.int64)) * stride_idx,
            mask=mask_n,
            other=0,
        ).to(tl.int64)

        qk = tl.zeros((16, BLOCK_N), tl.float32)
        for d0 in range(0, 512, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            q_chunk = tl.load(q_nope_ptr + b * stride_qn_b + h[:, None] * stride_qn_h + d_offs[None, :] * stride_qn_d)
            k_chunk = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + d_offs[None, :] * stride_ckv_d)
            qk = tl.dot(q_chunk, tl.trans(k_chunk), acc=qk, out_dtype=tl.float32)

        qp = tl.load(q_pe_ptr + b * stride_qp_b + h[:, None] * stride_qp_h + d64[None, :] * stride_qp_d)
        kp = tl.load(kpe_ptr + tok[:, None] * stride_kpe_n + d64[None, :] * stride_kpe_d)
        qk = tl.dot(qp, tl.trans(kp), acc=qk, out_dtype=tl.float32)

        logits = qk * scale
        logits = tl.where(mask_n[None, :], logits, -float("inf"))

        block_max = tl.max(logits, axis=1)
        m_new = tl.maximum(m, block_max)
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(logits - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)

        p_bf = p.to(tl.bfloat16)
        k0 = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + d128[None, :] * stride_ckv_d)
        acc0 = tl.dot(p_bf, k0, acc=acc0 * alpha[:, None], out_dtype=tl.float32)
        k1 = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + (128 + d128)[None, :] * stride_ckv_d)
        acc1 = tl.dot(p_bf, k1, acc=acc1 * alpha[:, None], out_dtype=tl.float32)
        k2 = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + (256 + d128)[None, :] * stride_ckv_d)
        acc2 = tl.dot(p_bf, k2, acc=acc2 * alpha[:, None], out_dtype=tl.float32)
        k3 = tl.load(ckv_ptr + tok[:, None] * stride_ckv_n + (384 + d128)[None, :] * stride_ckv_d)
        acc3 = tl.dot(p_bf, k3, acc=acc3 * alpha[:, None], out_dtype=tl.float32)
        m = m_new

    l_safe = tl.where(l > 0.0, l, 1.0)
    inv_l = tl.where(l > 0.0, 1.0 / l_safe, 0.0)
    out_offs0 = b * stride_out_b + h[:, None] * stride_out_h + d128[None, :] * stride_out_d
    tl.store(out_ptr + out_offs0, (acc0 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + out_offs0 + 128 * stride_out_d, (acc1 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + out_offs0 + 256 * stride_out_d, (acc2 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + out_offs0 + 384 * stride_out_d, (acc3 * inv_l[:, None]).to(tl.bfloat16))

    lse = tl.where(l > 0.0, m + tl.log2(l_safe), -float("inf"))
    lse_offs = b * stride_lse_b + h * stride_lse_h
    tl.store(lse_ptr + lse_offs, lse)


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

    jaw = q_nope.new_empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16)
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=q_nope.device)

    grid = (batch_size,)
    _mla_decode_kernel[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        jaw, lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        kv_indptr.stride(0), kv_indices.stride(0),
        jaw.stride(0), jaw.stride(1), jaw.stride(2),
        lse.stride(0), lse.stride(1),
        BLOCK_N=32,
        BLOCK_D=128,
        num_warps=8,
        num_stages=1,
    )
    return jaw, lse
