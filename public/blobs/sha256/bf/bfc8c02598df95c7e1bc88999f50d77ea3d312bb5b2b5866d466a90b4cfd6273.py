import math
import torch
import triton
import triton.language as tl


@triton.jit
def _compact_kernel(idx_ptr, cidx_ptr, cnt_ptr, si_t, si_d, TOPK: tl.constexpr):
    t = tl.program_id(0)
    offs = tl.arange(0, TOPK)
    idx = tl.load(idx_ptr + t * si_t + offs * si_d).to(tl.int32)
    valid = idx >= 0
    v = valid.to(tl.int32)
    pos = tl.cumsum(v, axis=0) - 1
    tl.store(cidx_ptr + t * TOPK + pos, idx, mask=valid)
    tl.store(cnt_ptr + t, tl.sum(v, axis=0))


@triton.jit
def _dsa_fwd(q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, cidx_ptr, cnt_ptr,
             lgt_ptr, out_ptr, lse_ptr, sm_scale,
             sq_t, sq_h, sq_d, sp_t, sp_h, sp_d,
             sc_p, sc_r, sc_d, sk_p, sk_r, sk_d,
             so_t, so_h, so_d,
             HEADS: tl.constexpr, DKPE: tl.constexpr,
             PAGE: tl.constexpr, TOPK: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr):
    LOG2E: tl.constexpr = 1.4426950408889634
    t = tl.program_id(0)
    cnt = tl.load(cnt_ptr + t)
    h = tl.arange(0, HEADS)
    d = tl.arange(0, 128)
    qn0 = tl.load(q_nope_ptr + t * sq_t + h[:, None] * sq_h + d[None, :] * sq_d)
    qn1 = tl.load(q_nope_ptr + t * sq_t + h[:, None] * sq_h + (128 + d)[None, :] * sq_d)
    qn2 = tl.load(q_nope_ptr + t * sq_t + h[:, None] * sq_h + (256 + d)[None, :] * sq_d)
    qn3 = tl.load(q_nope_ptr + t * sq_t + h[:, None] * sq_h + (384 + d)[None, :] * sq_d)
    dkp = tl.arange(0, DKPE)
    qp = tl.load(q_pe_ptr + t * sp_t + h[:, None] * sp_h + dkp[None, :] * sp_d)

    m_i = tl.full([HEADS], -1e38, dtype=tl.float32)

    num_m = (cnt + BM - 1) // BM
    for nb in range(num_m):
        offs = nb * BM + tl.arange(0, BM)
        cmask = offs < cnt
        rows = tl.load(cidx_ptr + t * TOPK + offs, mask=cmask, other=0)
        page = rows // PAGE
        lane = rows % PAGE
        kc_row = page * sc_p + lane * sc_r
        kp_row = page * sk_p + lane * sk_r
        rmask = cmask[:, None]

        kct0 = tl.load(ckv_ptr + kc_row[None, :] + d[:, None] * sc_d, mask=cmask[None, :], other=0.0)
        acc_l = tl.dot(qn0, kct0)
        tl.debug_barrier()
        kct1 = tl.load(ckv_ptr + kc_row[None, :] + (128 + d)[:, None] * sc_d, mask=cmask[None, :], other=0.0)
        acc_l = tl.dot(qn1, kct1, acc_l)
        tl.debug_barrier()
        kct2 = tl.load(ckv_ptr + kc_row[None, :] + (256 + d)[:, None] * sc_d, mask=cmask[None, :], other=0.0)
        acc_l = tl.dot(qn2, kct2, acc_l)
        tl.debug_barrier()
        kct3 = tl.load(ckv_ptr + kc_row[None, :] + (384 + d)[:, None] * sc_d, mask=cmask[None, :], other=0.0)
        acc_l = tl.dot(qn3, kct3, acc_l)
        tl.debug_barrier()
        kpt = tl.load(kpe_ptr + kp_row[None, :] + dkp[:, None] * sk_d, mask=cmask[None, :], other=0.0)
        acc_l = tl.dot(qp, kpt, acc_l)

        acc_l = acc_l * (sm_scale * LOG2E)
        tl.store(lgt_ptr + t * (HEADS * TOPK) + h[:, None] * TOPK + offs[None, :],
                 acc_l, mask=cmask[None, :])
        m_i = tl.maximum(m_i, tl.max(tl.where(cmask[None, :], acc_l, float("-inf")), axis=1))

    acc0 = tl.zeros([HEADS, 128], dtype=tl.float32)
    acc1 = tl.zeros([HEADS, 128], dtype=tl.float32)
    acc2 = tl.zeros([HEADS, 128], dtype=tl.float32)
    acc3 = tl.zeros([HEADS, 128], dtype=tl.float32)
    l_i = tl.zeros([HEADS], dtype=tl.float32)

    num_n = (cnt + BN - 1) // BN
    for nb in range(num_n):
        offs = nb * BN + tl.arange(0, BN)
        cmask = offs < cnt
        rows = tl.load(cidx_ptr + t * TOPK + offs, mask=cmask, other=0)
        kc_row = (rows // PAGE) * sc_p + (rows % PAGE) * sc_r
        rmask = cmask[:, None]
        lgt = tl.load(lgt_ptr + t * (HEADS * TOPK) + h[:, None] * TOPK + offs[None, :],
                      mask=cmask[None, :], other=float("-inf"))
        p = tl.exp2(lgt - m_i[:, None])
        l_i = l_i + tl.sum(p, axis=1)
        p_bf = p.to(tl.bfloat16)
        kc0 = tl.load(ckv_ptr + kc_row[:, None] + d[None, :] * sc_d, mask=rmask, other=0.0)
        acc0 = tl.dot(p_bf, kc0, acc0)
        tl.debug_barrier()
        kc1 = tl.load(ckv_ptr + kc_row[:, None] + (128 + d)[None, :] * sc_d, mask=rmask, other=0.0)
        acc1 = tl.dot(p_bf, kc1, acc1)
        tl.debug_barrier()
        kc2 = tl.load(ckv_ptr + kc_row[:, None] + (256 + d)[None, :] * sc_d, mask=rmask, other=0.0)
        acc2 = tl.dot(p_bf, kc2, acc2)
        tl.debug_barrier()
        kc3 = tl.load(ckv_ptr + kc_row[:, None] + (384 + d)[None, :] * sc_d, mask=rmask, other=0.0)
        acc3 = tl.dot(p_bf, kc3, acc3)

    lse = m_i + tl.log2(l_i)
    tl.store(lse_ptr + t * HEADS + h, lse)
    tl.store(out_ptr + t * so_t + h[:, None] * so_h + d[None, :] * so_d,
             (acc0 / l_i[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + t * so_t + h[:, None] * so_h + (128 + d)[None, :] * so_d,
             (acc1 / l_i[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + t * so_t + h[:, None] * so_h + (256 + d)[None, :] * so_d,
             (acc2 / l_i[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + t * so_t + h[:, None] * so_h + (384 + d)[None, :] * so_d,
             (acc3 / l_i[:, None]).to(tl.bfloat16))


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

    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), device=device, dtype=torch.bfloat16)
    lse = torch.empty((num_tokens, num_qo_heads), device=device, dtype=torch.float32)
    cidx = torch.empty((num_tokens, topk), device=device, dtype=torch.int32)
    counts = torch.empty((num_tokens,), device=device, dtype=torch.int32)
    lgt = torch.empty((num_tokens, num_qo_heads, topk), device=device, dtype=torch.float32)

    _compact_kernel[(num_tokens,)](
        sparse_indices, cidx, counts,
        sparse_indices.stride(0), sparse_indices.stride(1),
        TOPK=topk, num_warps=8,
    )
    _dsa_fwd[(num_tokens,)](
        q_nope, q_pe, ckv_cache, kpe_cache, cidx, counts, lgt, out, lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        HEADS=num_qo_heads, DKPE=head_dim_kpe,
        PAGE=page_size, TOPK=topk, BM=64, BN=64,
        num_warps=8, num_stages=1,
    )
    return out, lse
