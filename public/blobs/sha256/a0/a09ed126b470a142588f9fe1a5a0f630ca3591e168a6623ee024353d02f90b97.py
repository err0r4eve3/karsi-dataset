import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    qn_ptr, qp_ptr, ckv_ptr, kpe_ptr, indptr_ptr, indices_ptr,
    out_ptr, lse_ptr,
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
):
    b = tl.program_id(0)
    start = tl.load(indptr_ptr + b * stride_indptr)
    end = tl.load(indptr_ptr + (b + 1) * stride_indptr)

    offs_h = tl.arange(0, 16)
    offs_d = tl.arange(0, BLOCK_D)
    offs_k = tl.arange(0, 64)

    if start >= end:
        for d0 in range(0, 512, BLOCK_D):
            d = d0 + offs_d
            out_ptrs = out_ptr + b * stride_out_b + offs_h[:, None] * stride_out_h + d[None, :] * stride_out_d
            tl.store(out_ptrs, tl.zeros((16, BLOCK_D), dtype=tl.bfloat16))
        lse_ptrs = lse_ptr + b * stride_lse_b + offs_h * stride_lse_h
        tl.store(lse_ptrs, tl.full((16,), -float("inf"), dtype=tl.float32))
    else:
        qp = tl.load(qp_ptr + b * stride_qp_b + offs_h[:, None] * stride_qp_h + offs_k[None, :] * stride_qp_d)

        seq_len = end - start
        m_i = tl.full((16,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((16,), dtype=tl.float32)
        acc0 = tl.zeros((16, BLOCK_D), dtype=tl.float32)
        acc1 = tl.zeros((16, BLOCK_D), dtype=tl.float32)
        acc2 = tl.zeros((16, BLOCK_D), dtype=tl.float32)
        acc3 = tl.zeros((16, BLOCK_D), dtype=tl.float32)
        scale_log2 = sm_scale * 1.4426950408889634

        for t0 in range(0, seq_len, BLOCK_N):
            tok = t0 + tl.arange(0, BLOCK_N)
            mask_t = tok < seq_len
            idx = tl.load(indices_ptr + (start + tok) * stride_indices, mask=mask_t, other=0)
            qk = tl.zeros((16, BLOCK_N), dtype=tl.float32)
            for d0 in range(0, 512, BLOCK_D):
                d = d0 + offs_d
                q = tl.load(qn_ptr + b * stride_qn_b + offs_h[:, None] * stride_qn_h + d[None, :] * stride_qn_d)
                k = tl.load(
                    ckv_ptr + idx[:, None] * stride_ckv_p + d[None, :] * stride_ckv_d,
                    mask=mask_t[:, None],
                    other=0.0,
                )
                qk = tl.dot(q, tl.trans(k), qk)
            kp = tl.load(
                kpe_ptr + idx[:, None] * stride_kpe_p + offs_k[None, :] * stride_kpe_d,
                mask=mask_t[:, None],
                other=0.0,
            )
            qk = tl.dot(qp, tl.trans(kp), qk) * scale_log2
            qk = tl.where(mask_t[None, :], qk, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(qk - m_new[:, None])
            p = tl.where(mask_t[None, :], p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
            p_bf = p.to(tl.bfloat16)
            a = alpha[:, None]

            k0 = tl.load(
                ckv_ptr + idx[:, None] * stride_ckv_p + (0 + offs_d)[None, :] * stride_ckv_d,
                mask=mask_t[:, None],
                other=0.0,
            )
            acc0 = tl.dot(p_bf, k0, acc0 * a)
            k1 = tl.load(
                ckv_ptr + idx[:, None] * stride_ckv_p + (BLOCK_D + offs_d)[None, :] * stride_ckv_d,
                mask=mask_t[:, None],
                other=0.0,
            )
            acc1 = tl.dot(p_bf, k1, acc1 * a)
            k2 = tl.load(
                ckv_ptr + idx[:, None] * stride_ckv_p + (2 * BLOCK_D + offs_d)[None, :] * stride_ckv_d,
                mask=mask_t[:, None],
                other=0.0,
            )
            acc2 = tl.dot(p_bf, k2, acc2 * a)
            k3 = tl.load(
                ckv_ptr + idx[:, None] * stride_ckv_p + (3 * BLOCK_D + offs_d)[None, :] * stride_ckv_d,
                mask=mask_t[:, None],
                other=0.0,
            )
            acc3 = tl.dot(p_bf, k3, acc3 * a)

        inv_l = 1.0 / l_i
        out0 = (acc0 * inv_l[:, None]).to(tl.bfloat16)
        tl.store(out_ptr + b * stride_out_b + offs_h[:, None] * stride_out_h + (0 + offs_d)[None, :] * stride_out_d, out0)
        out1 = (acc1 * inv_l[:, None]).to(tl.bfloat16)
        tl.store(out_ptr + b * stride_out_b + offs_h[:, None] * stride_out_h + (BLOCK_D + offs_d)[None, :] * stride_out_d, out1)
        out2 = (acc2 * inv_l[:, None]).to(tl.bfloat16)
        tl.store(out_ptr + b * stride_out_b + offs_h[:, None] * stride_out_h + (2 * BLOCK_D + offs_d)[None, :] * stride_out_d, out2)
        out3 = (acc3 * inv_l[:, None]).to(tl.bfloat16)
        tl.store(out_ptr + b * stride_out_b + offs_h[:, None] * stride_out_h + (3 * BLOCK_D + offs_d)[None, :] * stride_out_d, out3)
        lse = m_i + tl.log(l_i) * 1.4426950408889634
        lse_ptrs = lse_ptr + b * stride_lse_b + offs_h * stride_lse_h
        tl.store(lse_ptrs, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    device = q_nope.device

    output = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    _mla_decode_kernel[(batch_size,)](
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
        BLOCK_N=16,
        BLOCK_D=128,
        num_warps=8,
        num_stages=1,
    )
    return output, lse
