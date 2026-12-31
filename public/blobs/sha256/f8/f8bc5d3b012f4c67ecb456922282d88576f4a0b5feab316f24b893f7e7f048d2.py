import math
import torch
import triton
import triton.language as tl


LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _dsa_attn_fwd(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, idx_ptr, out_ptr, lse_ptr,
    sm_scale,
    sqt, sqh, sqd,
    spt, sph, spd,
    sot, soh, sod,
    slt, slh,
    sct, scr, scd,
    skt, skr, skd,
    sit, sik,
    TOPK: tl.constexpr, PAGE: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr, KPE: tl.constexpr,
):
    t = tl.program_id(0)
    offs_h = tl.arange(0, 16)
    dd = tl.arange(0, BLOCK_D)
    qrow = q_nope_ptr + t * sqt + offs_h[:, None] * sqh
    qc0 = tl.load(qrow + dd[None, :] * sqd)
    qc1 = tl.load(qrow + (BLOCK_D + dd)[None, :] * sqd)
    qc2 = tl.load(qrow + (2 * BLOCK_D + dd)[None, :] * sqd)
    qc3 = tl.load(qrow + (3 * BLOCK_D + dd)[None, :] * sqd)
    qp = tl.load(q_pe_ptr + t * spt + offs_h[:, None] * sph + tl.arange(0, KPE)[None, :] * spd)

    m_i = tl.full([16], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([16], tl.float32)
    a0 = tl.zeros([16, BLOCK_D], tl.float32)
    a1 = tl.zeros([16, BLOCK_D], tl.float32)
    a2 = tl.zeros([16, BLOCK_D], tl.float32)
    a3 = tl.zeros([16, BLOCK_D], tl.float32)

    S = sm_scale * LOG2E
    irow = idx_ptr + t * sit
    for kb in range(0, TOPK, BLOCK_K):
        offs_k = kb + tl.arange(0, BLOCK_K)
        idx = tl.load(irow + offs_k * sik)
        valid = idx >= 0
        idxl = idx.to(tl.int64)
        page = idxl // PAGE
        jrow = idxl % PAGE
        krow = ckv_ptr + page[:, None] * sct + jrow[:, None] * scr
        kc0 = tl.load(krow + dd[None, :] * scd, mask=valid[:, None], other=0.0)
        kc1 = tl.load(krow + (BLOCK_D + dd)[None, :] * scd, mask=valid[:, None], other=0.0)
        kc2 = tl.load(krow + (2 * BLOCK_D + dd)[None, :] * scd, mask=valid[:, None], other=0.0)
        kc3 = tl.load(krow + (3 * BLOCK_D + dd)[None, :] * scd, mask=valid[:, None], other=0.0)
        kp = tl.load(
            kpe_ptr + page[:, None] * skt + jrow[:, None] * skr + tl.arange(0, KPE)[None, :] * skd,
            mask=valid[:, None], other=0.0,
        )

        z = tl.dot(qc0, tl.trans(kc0))
        z = z + tl.dot(qc1, tl.trans(kc1))
        z = z + tl.dot(qc2, tl.trans(kc2))
        z = z + tl.dot(qc3, tl.trans(kc3))
        z = z + tl.dot(qp, tl.trans(kp))
        zs = tl.where(valid[None, :], z * S, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(zs, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(zs - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        pb_hi = p.to(tl.bfloat16)
        pb_lo = (p - pb_hi.to(tl.float32)).to(tl.bfloat16)
        a0 = a0 * alpha[:, None] + tl.dot(pb_hi, kc0) + tl.dot(pb_lo, kc0)
        a1 = a1 * alpha[:, None] + tl.dot(pb_hi, kc1) + tl.dot(pb_lo, kc1)
        a2 = a2 * alpha[:, None] + tl.dot(pb_hi, kc2) + tl.dot(pb_lo, kc2)
        a3 = a3 * alpha[:, None] + tl.dot(pb_hi, kc3) + tl.dot(pb_lo, kc3)

    lse = m_i + tl.log2(l_i)
    tl.store(lse_ptr + t * slt + offs_h * slh, lse)
    inv_l = 1.0 / l_i
    orow = out_ptr + t * sot + offs_h[:, None] * soh
    tl.store(orow + dd[None, :] * sod, (a0 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(orow + (BLOCK_D + dd)[None, :] * sod, (a1 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(orow + (2 * BLOCK_D + dd)[None, :] * sod, (a2 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(orow + (3 * BLOCK_D + dd)[None, :] * sod, (a3 * inv_l[:, None]).to(tl.bfloat16))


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

    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=device)

    if num_tokens > 0:
        _dsa_attn_fwd[(num_tokens,)](
            q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse,
            sm_scale,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1),
            ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
            sparse_indices.stride(0), sparse_indices.stride(1),
            TOPK=topk, PAGE=page_size, BLOCK_K=16, BLOCK_D=128, KPE=head_dim_kpe,
            num_warps=4, num_stages=2,
        )

    return out, lse
