import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    qn_ptr, qp_ptr, ckv_ptr, kpe_ptr, indptr_ptr, indices_ptr,
    out_ptr, lse_ptr, partial_ptr, pm_ptr, pl_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_indptr, stride_indices,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    stride_pb, stride_ps, stride_ph, stride_pd,
    stride_mb, stride_ms, stride_mh,
    stride_lb, stride_ls, stride_lh,
    num_splits, sm_scale,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    b = tl.program_id(0)
    orig_start = tl.load(indptr_ptr + b * stride_indptr)
    orig_end = tl.load(indptr_ptr + (b + 1) * stride_indptr)

    if IS_SPLIT:
        s = tl.program_id(1)
        seq_total = orig_end - orig_start
        chunk = (seq_total + num_splits - 1) // num_splits
        start = orig_start + s * chunk
        end = tl.minimum(orig_end, start + chunk)
    else:
        start = orig_start
        end = orig_end

    offs_h = tl.arange(0, 16)
    offs_d = tl.arange(0, BLOCK_D)
    offs_k = tl.arange(0, 64)

    if start >= end:
        if IS_SPLIT:
            s = tl.program_id(1)
            for d0 in range(0, 512, BLOCK_D):
                d = d0 + offs_d
                tl.store(partial_ptr + b * stride_pb + s * stride_ps + offs_h[:, None] * stride_ph + d[None, :] * stride_pd, tl.zeros((16, BLOCK_D), dtype=tl.float32))
            tl.store(pm_ptr + b * stride_mb + s * stride_ms + offs_h * stride_mh, tl.full((16,), -1.0e30, dtype=tl.float32))
            tl.store(pl_ptr + b * stride_lb + s * stride_ls + offs_h * stride_lh, tl.zeros((16,), dtype=tl.float32))
        else:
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

        if IS_SPLIT:
            s = tl.program_id(1)
            tl.store(partial_ptr + b * stride_pb + s * stride_ps + offs_h[:, None] * stride_ph + (0 + offs_d)[None, :] * stride_pd, acc0)
            tl.store(partial_ptr + b * stride_pb + s * stride_ps + offs_h[:, None] * stride_ph + (BLOCK_D + offs_d)[None, :] * stride_pd, acc1)
            tl.store(partial_ptr + b * stride_pb + s * stride_ps + offs_h[:, None] * stride_ph + (2 * BLOCK_D + offs_d)[None, :] * stride_pd, acc2)
            tl.store(partial_ptr + b * stride_pb + s * stride_ps + offs_h[:, None] * stride_ph + (3 * BLOCK_D + offs_d)[None, :] * stride_pd, acc3)
            tl.store(pm_ptr + b * stride_mb + s * stride_ms + offs_h * stride_mh, m_i)
            tl.store(pl_ptr + b * stride_lb + s * stride_ls + offs_h * stride_lh, l_i)
        else:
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


@triton.jit
def _mla_reduce_kernel(
    partial_ptr, pm_ptr, pl_ptr, out_ptr, lse_ptr,
    stride_pb, stride_ps, stride_ph, stride_pd,
    stride_mb, stride_ms, stride_mh,
    stride_lb, stride_ls, stride_lh,
    stride_ob, stride_oh, stride_od,
    stride_lseb, stride_lseh,
    num_splits,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, 512)

    m_max = -1.0e30
    for s in range(0, num_splits):
        m_s = tl.load(pm_ptr + b * stride_mb + s * stride_ms + h * stride_mh)
        m_max = tl.maximum(m_max, m_s)

    denom = 0.0
    acc = tl.zeros((512,), dtype=tl.float32)
    for s in range(0, num_splits):
        m_s = tl.load(pm_ptr + b * stride_mb + s * stride_ms + h * stride_mh)
        l_s = tl.load(pl_ptr + b * stride_lb + s * stride_ls + h * stride_lh)
        w = tl.exp2(m_s - m_max)
        denom += l_s * w
        p = tl.load(partial_ptr + b * stride_pb + s * stride_ps + h * stride_ph + offs_d * stride_pd)
        acc += p * w

    inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    out = (acc * inv_denom).to(tl.bfloat16)
    tl.store(out_ptr + b * stride_ob + h * stride_oh + offs_d * stride_od, out)
    lse_val = tl.where(denom > 0.0, m_max + tl.log(denom) * 1.4426950408889634, -float("inf"))
    tl.store(lse_ptr + b * stride_lseb + h * stride_lseh, lse_val)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    device = q_nope.device

    output = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    total_tokens = kv_indices.shape[0]
    if batch_size <= 4:
        max_splits = 48
        chunk_tokens = 16
    elif batch_size <= 16:
        max_splits = 16
        chunk_tokens = 24
    else:
        max_splits = 8
        chunk_tokens = 32
    need = (total_tokens + batch_size * chunk_tokens - 1) // (batch_size * chunk_tokens)
    num_splits = min(max_splits, max(1, need))

    if num_splits == 1:
        _mla_decode_kernel[(batch_size,)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            output, lse, output, lse, lse,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            0, 0, 0, 0,
            0, 0, 0,
            0, 0, 0,
            num_splits, sm_scale,
            BLOCK_N=16,
            BLOCK_D=128,
            IS_SPLIT=False,
            num_warps=8,
            num_stages=1,
        )
    else:
        partial = torch.empty((batch_size, num_splits, 16, 512), dtype=torch.float32, device=device)
        pm = torch.empty((batch_size, num_splits, 16), dtype=torch.float32, device=device)
        pl = torch.empty((batch_size, num_splits, 16), dtype=torch.float32, device=device)

        _mla_decode_kernel[(batch_size, num_splits)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            output, lse, partial, pm, pl,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            partial.stride(0), partial.stride(1), partial.stride(2), partial.stride(3),
            pm.stride(0), pm.stride(1), pm.stride(2),
            pl.stride(0), pl.stride(1), pl.stride(2),
            num_splits, sm_scale,
            BLOCK_N=16,
            BLOCK_D=128,
            IS_SPLIT=True,
            num_warps=8,
            num_stages=1,
        )
        _mla_reduce_kernel[(batch_size, 16)](
            partial, pm, pl, output, lse,
            partial.stride(0), partial.stride(1), partial.stride(2), partial.stride(3),
            pm.stride(0), pm.stride(1), pm.stride(2),
            pl.stride(0), pl.stride(1), pl.stride(2),
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            num_splits,
            num_warps=4,
            num_stages=1,
        )
    return output, lse
