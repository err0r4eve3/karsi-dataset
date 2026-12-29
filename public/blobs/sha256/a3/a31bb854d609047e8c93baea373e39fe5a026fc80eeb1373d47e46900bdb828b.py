import math
import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _mla_partial_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, indices_ptr,
    acc_ptr, m_ptr, l_ptr, out_ptr, lse_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_t, stride_ckv_d,
    stride_kpe_t, stride_kpe_d,
    stride_indptr, stride_kv_idx,
    stride_acc_s, stride_acc_b, stride_acc_h, stride_acc_d,
    stride_ml_s, stride_ml_b, stride_ml_h,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    sm_scale,
    SPLIT,
    QH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PE_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_O: tl.constexpr,
    DIRECT: tl.constexpr,
):
    split = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_b64 = pid_b.to(tl.int64)
    split64 = split.to(tl.int64)

    page_beg = tl.load(indptr_ptr + pid_b * stride_indptr)
    page_end = tl.load(indptr_ptr + (pid_b + 1) * stride_indptr)
    L = page_end - page_beg

    n_blks = tl.cdiv(L, BLOCK_N)
    bps = tl.cdiv(n_blks, SPLIT)
    blk_start = split * bps
    blk_end = tl.minimum(n_blks, blk_start + bps)

    h_offs = tl.arange(0, QH)
    pe_offs = tl.arange(0, PE_DIM)
    d_k = tl.arange(0, BLOCK_K)
    d_o = tl.arange(0, BLOCK_O)
    n_offs = tl.arange(0, BLOCK_N)

    qn_base = q_nope_ptr + pid_b64 * stride_qn_b + h_offs[:, None] * stride_qn_h
    qp_base = q_pe_ptr + pid_b64 * stride_qp_b + h_offs[:, None] * stride_qp_h

    m_i = tl.full([QH], -float('inf'), dtype=tl.float32)
    l_i = tl.zeros([QH], dtype=tl.float32)
    acc0 = tl.zeros([QH, BLOCK_O], dtype=tl.float32)
    acc1 = tl.zeros([QH, BLOCK_O], dtype=tl.float32)
    acc2 = tl.zeros([QH, BLOCK_O], dtype=tl.float32)
    acc3 = tl.zeros([QH, BLOCK_O], dtype=tl.float32)

    scale = sm_scale * LOG2E
    for blk in range(blk_start, blk_end):
        offs_n = blk * BLOCK_N + n_offs
        mask_n = offs_n < L
        tok = tl.load(
            indices_ptr + (page_beg + offs_n) * stride_kv_idx,
            mask=mask_n, other=0,
        )
        tok64 = tok.to(tl.int64)
        tok_ckv = tok64[:, None] * stride_ckv_t
        tok_kpe = tok64[:, None] * stride_kpe_t

        s = tl.zeros([QH, BLOCK_N], dtype=tl.float32)
        for k_off in range(0, HEAD_DIM, BLOCK_K):
            dk = k_off + d_k
            qk = tl.load(qn_base + dk[None, :] * stride_qn_d)
            kk = tl.load(
                ckv_ptr + tok_ckv + dk[None, :] * stride_ckv_d,
                mask=mask_n[:, None], other=0.0,
            )
            s += tl.dot(qk, tl.trans(kk))
        qpk = tl.load(qp_base + pe_offs[None, :] * stride_qp_d)
        kkp = tl.load(
            kpe_ptr + tok_kpe + pe_offs[None, :] * stride_kpe_d,
            mask=mask_n[:, None], other=0.0,
        )
        s += tl.dot(qpk, tl.trans(kkp))

        s = s * scale
        s = tl.where(mask_n[None, :], s, -float('inf'))
        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf = p.to(tl.bfloat16)
        alpha2 = alpha[:, None]

        v0 = tl.load(
            ckv_ptr + tok_ckv + d_o[None, :] * stride_ckv_d,
            mask=mask_n[:, None], other=0.0,
        )
        acc0 = acc0 * alpha2 + tl.dot(p_bf, v0)
        v1 = tl.load(
            ckv_ptr + tok_ckv + (d_o + BLOCK_O)[None, :] * stride_ckv_d,
            mask=mask_n[:, None], other=0.0,
        )
        acc1 = acc1 * alpha2 + tl.dot(p_bf, v1)
        v2 = tl.load(
            ckv_ptr + tok_ckv + (d_o + 2 * BLOCK_O)[None, :] * stride_ckv_d,
            mask=mask_n[:, None], other=0.0,
        )
        acc2 = acc2 * alpha2 + tl.dot(p_bf, v2)
        v3 = tl.load(
            ckv_ptr + tok_ckv + (d_o + 3 * BLOCK_O)[None, :] * stride_ckv_d,
            mask=mask_n[:, None], other=0.0,
        )
        acc3 = acc3 * alpha2 + tl.dot(p_bf, v3)
        m_i = m_new

    if DIRECT:
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)[:, None]
        out_base = out_ptr + pid_b64 * stride_out_b + h_offs[:, None] * stride_out_h
        tl.store(out_base + d_o[None, :] * stride_out_d, (acc0 * inv_l).to(tl.bfloat16))
        tl.store(out_base + (d_o + BLOCK_O)[None, :] * stride_out_d, (acc1 * inv_l).to(tl.bfloat16))
        tl.store(out_base + (d_o + 2 * BLOCK_O)[None, :] * stride_out_d, (acc2 * inv_l).to(tl.bfloat16))
        tl.store(out_base + (d_o + 3 * BLOCK_O)[None, :] * stride_out_d, (acc3 * inv_l).to(tl.bfloat16))
        lse_val = tl.where(l_i > 0.0, m_i + tl.log2(l_i), -float('inf'))
        tl.store(lse_ptr + pid_b64 * stride_lse_b + h_offs * stride_lse_h, lse_val)
    else:
        acc_base = acc_ptr + split64 * stride_acc_s + pid_b64 * stride_acc_b + h_offs[:, None] * stride_acc_h
        tl.store(acc_base + d_o[None, :] * stride_acc_d, acc0)
        tl.store(acc_base + (d_o + BLOCK_O)[None, :] * stride_acc_d, acc1)
        tl.store(acc_base + (d_o + 2 * BLOCK_O)[None, :] * stride_acc_d, acc2)
        tl.store(acc_base + (d_o + 3 * BLOCK_O)[None, :] * stride_acc_d, acc3)
        ml_base = split64 * stride_ml_s + pid_b64 * stride_ml_b + h_offs * stride_ml_h
        tl.store(m_ptr + ml_base, m_i)
        tl.store(l_ptr + ml_base, l_i)


@triton.jit
def _mla_combine_kernel(
    acc_ptr, m_ptr, l_ptr, out_ptr, lse_ptr,
    stride_acc_s, stride_acc_b, stride_acc_h, stride_acc_d,
    stride_ml_s, stride_ml_b, stride_ml_h,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b, stride_lse_h,
    SPLIT,
    D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    h = tl.program_id(1)

    pid_b64 = pid_b.to(tl.int64)
    h64 = h.to(tl.int64)
    ml_off = pid_b64 * stride_ml_b + h64 * stride_ml_h

    m_max = tl.load(m_ptr + ml_off)
    for s in range(1, SPLIT):
        m_s = tl.load(m_ptr + s * stride_ml_s + ml_off)
        m_max = tl.maximum(m_max, m_s)

    m_0 = tl.load(m_ptr + ml_off)
    l_0 = tl.load(l_ptr + ml_off)
    w0 = tl.where(l_0 > 0.0, tl.exp2(m_0 - m_max), 0.0)
    l_tot = l_0 * w0

    d_offs = tl.arange(0, D)
    acc_base = acc_ptr + pid_b64 * stride_acc_b + h64 * stride_acc_h
    acc = tl.load(acc_base + d_offs * stride_acc_d) * w0
    for s in range(1, SPLIT):
        m_s = tl.load(m_ptr + s * stride_ml_s + ml_off)
        l_s = tl.load(l_ptr + s * stride_ml_s + ml_off)
        w = tl.where(l_s > 0.0, tl.exp2(m_s - m_max), 0.0)
        l_tot = l_tot + l_s * w
        a_s = tl.load(acc_base + s * stride_acc_s + d_offs * stride_acc_d)
        acc = acc + a_s * w

    inv_l = tl.where(l_tot > 0.0, 1.0 / l_tot, 0.0)
    lse_val = tl.where(l_tot > 0.0, m_max + tl.log2(l_tot), -float('inf'))
    out = acc * inv_l
    out_off = pid_b64 * stride_out_b + h64 * stride_out_h
    tl.store(out_ptr + out_off + d_offs * stride_out_d, out.to(tl.bfloat16))
    tl.store(lse_ptr + pid_b64 * stride_lse_b + h64 * stride_lse_h, lse_val)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    num_kv_indices = kv_indices.shape[0]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1
    assert kv_indptr.shape[0] == batch_size + 1

    device = q_nope.device
    BLOCK_N = 16 if num_kv_indices <= 16 else 64
    BLOCK_K = 64
    BLOCK_O = 128

    total_tokens = num_kv_indices
    avg_blocks = total_tokens / float(batch_size * BLOCK_N)
    blocks_ub = total_tokens // BLOCK_N + batch_size
    num_splits = int(math.ceil(avg_blocks * 0.75))
    num_splits = max(num_splits, int(math.ceil(192.0 / batch_size)))
    num_splits = max(1, min(num_splits, 32, blocks_ub))
    direct = num_splits == 1

    output = torch.empty((batch_size, 16, 512), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, 16), dtype=torch.float32, device=device)
    if direct:
        _mla_partial_kernel[(1, batch_size)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            lse, lse, lse, output, lse,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            0, 0, 0, 0,
            0, 0, 0,
            output.stride(0), output.stride(1), output.stride(2),
            lse.stride(0), lse.stride(1),
            float(sm_scale), 1,
            QH=16, HEAD_DIM=512, PE_DIM=64,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_O=BLOCK_O,
            DIRECT=True,
            num_warps=8, num_stages=1,
        )
        return output, lse

    acc = torch.empty((num_splits, batch_size, 16, 512), dtype=torch.float32, device=device)
    m_buf = torch.empty((num_splits, batch_size, 16), dtype=torch.float32, device=device)
    l_buf = torch.empty((num_splits, batch_size, 16), dtype=torch.float32, device=device)

    _mla_partial_kernel[(num_splits, batch_size)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        acc, m_buf, l_buf, output, lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        kv_indptr.stride(0), kv_indices.stride(0),
        acc.stride(0), acc.stride(1), acc.stride(2), acc.stride(3),
        m_buf.stride(0), m_buf.stride(1), m_buf.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        float(sm_scale), num_splits,
        QH=16, HEAD_DIM=512, PE_DIM=64,
        BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_O=BLOCK_O,
        DIRECT=False,
        num_warps=8, num_stages=1,
    )
    _mla_combine_kernel[(batch_size, 16)](
        acc, m_buf, l_buf, output, lse,
        acc.stride(0), acc.stride(1), acc.stride(2), acc.stride(3),
        m_buf.stride(0), m_buf.stride(1), m_buf.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        num_splits,
        D=512,
        num_warps=8,
    )
    return output, lse
