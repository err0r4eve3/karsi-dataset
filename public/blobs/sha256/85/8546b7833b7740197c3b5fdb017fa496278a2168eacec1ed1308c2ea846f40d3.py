import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_split_kernel(
    Qn_ptr, Qp_ptr, CKV_ptr, KPE_ptr, Indptr_ptr, Indices_ptr,
    Out_ptr, Lse_ptr, Opart_ptr, Mpart_ptr, Lpart_ptr,
    stride_qn_b, stride_qn_h,
    stride_qp_b, stride_qp_h,
    stride_ckv, stride_kpe,
    sm_scale,
    d_nope_rt,
    split_rt,
    num_heads: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_PE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BK: tl.constexpr,
    D_CHUNK: tl.constexpr,
    SINGLE: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    start = tl.load(Indptr_ptr + b)
    end = tl.load(Indptr_ptr + b + 1)
    L = end - start
    total_blks = tl.cdiv(L, BLOCK_N)
    blk_start = s * total_blks // split_rt
    blk_end = (s + 1) * total_blks // split_rt

    h = tl.arange(0, num_heads)
    dp = tl.arange(0, D_PE)
    d0 = tl.arange(0, D_CHUNK)
    d1 = d0 + D_CHUNK
    d2 = d0 + 2 * D_CHUNK
    d3 = d0 + 3 * D_CHUNK

    qp = tl.load(Qp_ptr + b * stride_qp_b + h[:, None] * stride_qp_h + dp[None, :])

    acc0 = tl.zeros([num_heads, D_CHUNK], dtype=tl.float32)
    acc1 = tl.zeros([num_heads, D_CHUNK], dtype=tl.float32)
    acc2 = tl.zeros([num_heads, D_CHUNK], dtype=tl.float32)
    acc3 = tl.zeros([num_heads, D_CHUNK], dtype=tl.float32)
    m_i = tl.full([num_heads], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([num_heads], dtype=tl.float32)

    scale2 = sm_scale * 1.4426950408889634

    for blk in range(blk_start, blk_end):
        offs = start + blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < end
        idx = tl.load(Indices_ptr + offs, mask=mask, other=0).to(tl.int64)
        kbase = idx[:, None] * stride_ckv
        qk = tl.zeros([num_heads, BLOCK_N], dtype=tl.float32)
        for k0 in range(0, d_nope_rt, BK):
            dk = k0 + tl.arange(0, BK)
            qchunk = tl.load(
                Qn_ptr + b * stride_qn_b + h[:, None] * stride_qn_h + dk[None, :]
            )
            kchunk = tl.load(
                CKV_ptr + kbase + dk[None, :], mask=mask[:, None], other=0.0
            )
            qk += tl.dot(qchunk, tl.trans(kchunk))
        k_pe = tl.load(
            KPE_ptr + idx[:, None] * stride_kpe + dp[None, :],
            mask=mask[:, None],
            other=0.0,
        )
        qk += tl.dot(qp, tl.trans(k_pe))
        qk = qk * scale2
        qk = tl.where(mask[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf = p.to(tl.bfloat16)
        kc0 = tl.load(
            CKV_ptr + kbase + d0[None, :], mask=mask[:, None], other=0.0
        )
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, kc0)
        kc1 = tl.load(
            CKV_ptr + kbase + d1[None, :], mask=mask[:, None], other=0.0
        )
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, kc1)
        kc2 = tl.load(
            CKV_ptr + kbase + d2[None, :], mask=mask[:, None], other=0.0
        )
        acc2 = acc2 * alpha[:, None] + tl.dot(p_bf, kc2)
        kc3 = tl.load(
            CKV_ptr + kbase + d3[None, :], mask=mask[:, None], other=0.0
        )
        acc3 = acc3 * alpha[:, None] + tl.dot(p_bf, kc3)
        m_i = m_new

    has_tok = l_i > 0.0
    lse = tl.where(has_tok, m_i + tl.log2(l_i), -float("inf"))
    if SINGLE:
        inv_l = tl.where(has_tok, 1.0 / l_i, 0.0)
        obase = Out_ptr + b * num_heads * D_NOPE + h[:, None] * D_NOPE
        tl.store(obase + d0[None, :], (acc0 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(obase + d1[None, :], (acc1 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(obase + d2[None, :], (acc2 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(obase + d3[None, :], (acc3 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(Lse_ptr + b * num_heads + h, lse)
    else:
        pbase = (b * split_rt + s) * num_heads * D_NOPE + h[:, None] * D_NOPE
        tl.store(Opart_ptr + pbase + d0[None, :], acc0)
        tl.store(Opart_ptr + pbase + d1[None, :], acc1)
        tl.store(Opart_ptr + pbase + d2[None, :], acc2)
        tl.store(Opart_ptr + pbase + d3[None, :], acc3)
        ml_off = (b * split_rt + s) * num_heads + h
        tl.store(Mpart_ptr + ml_off, m_i)
        tl.store(Lpart_ptr + ml_off, l_i)


@triton.jit
def _mla_combine_kernel(
    Opart_ptr, Mpart_ptr, Lpart_ptr,
    Out_ptr, Lse_ptr,
    split_rt,
    num_heads: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_CHUNK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.arange(0, num_heads)
    d = c * D_CHUNK + tl.arange(0, D_CHUNK)

    m_max = tl.full([num_heads], -float("inf"), dtype=tl.float32)
    for s in range(0, split_rt):
        ms = tl.load(Mpart_ptr + (b * split_rt + s) * num_heads + h)
        m_max = tl.maximum(m_max, ms)

    l_tot = tl.zeros([num_heads], dtype=tl.float32)
    for s in range(0, split_rt):
        off = (b * split_rt + s) * num_heads + h
        ms = tl.load(Mpart_ptr + off)
        ls = tl.load(Lpart_ptr + off)
        w = tl.where(ms > -float("inf"), tl.exp2(ms - m_max), 0.0)
        l_tot += ls * w

    has_tok = l_tot > 0.0
    inv_l = tl.where(has_tok, 1.0 / l_tot, 0.0)
    lse = tl.where(has_tok, m_max + tl.log2(l_tot), -float("inf"))

    acc = tl.zeros([num_heads, D_CHUNK], dtype=tl.float32)
    for s in range(0, split_rt):
        off = (b * split_rt + s) * num_heads + h
        ms = tl.load(Mpart_ptr + off)
        w = tl.where(ms > -float("inf"), tl.exp2(ms - m_max), 0.0)
        op = tl.load(
            Opart_ptr
            + (b * split_rt + s) * num_heads * D_NOPE
            + h[:, None] * D_NOPE
            + d[None, :]
        )
        acc += op * w[:, None]

    out = acc * inv_l[:, None]
    tl.store(
        Out_ptr + b * num_heads * D_NOPE + h[:, None] * D_NOPE + d[None, :],
        out.to(tl.bfloat16),
    )
    lse_mask = (h < num_heads) & (c == 0)
    tl.store(Lse_ptr + b * num_heads + h, lse, mask=lse_mask)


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

    BLOCK_N = 32
    BK = 64
    D_CHUNK = head_dim_ckv // 4
    avg_tokens = kv_indices.shape[0] // max(batch_size, 1)
    max_blks = max(1, avg_tokens // BLOCK_N)
    split = min(max(1, 384 // max(batch_size, 1)), max_blks)
    single = split == 1

    opart = torch.empty(
        (batch_size, split, num_qo_heads, head_dim_ckv),
        dtype=torch.float32,
        device=device,
    )
    mpart = torch.empty(
        (batch_size, split, num_qo_heads), dtype=torch.float32, device=device
    )
    lpart = torch.empty(
        (batch_size, split, num_qo_heads), dtype=torch.float32, device=device
    )

    _mla_decode_split_kernel[(batch_size, split)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse, opart, mpart, lpart,
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv_cache.stride(0), kpe_cache.stride(0),
        sm_scale,
        head_dim_ckv,
        split,
        num_heads=num_qo_heads,
        D_NOPE=head_dim_ckv,
        D_PE=head_dim_kpe,
        BLOCK_N=BLOCK_N,
        BK=BK,
        D_CHUNK=D_CHUNK,
        SINGLE=single,
        num_warps=4,
        num_stages=1,
    )
    if not single:
        _mla_combine_kernel[(batch_size, 2)](
            opart, mpart, lpart, output, lse,
            split,
            num_heads=num_qo_heads,
            D_NOPE=head_dim_ckv,
            D_CHUNK=head_dim_ckv // 2,
            num_warps=4,
            num_stages=1,
        )
    return output, lse
