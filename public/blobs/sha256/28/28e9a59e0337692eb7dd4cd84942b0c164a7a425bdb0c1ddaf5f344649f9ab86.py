import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _mla_split_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, idx_ptr,
    acc_ptr, m_ptr, l_ptr,
    sm_scale_log2,
    SPLIT,
    s_qn0, s_qn1, s_qn2,
    s_qp0, s_qp1, s_qp2,
    s_ckv0, s_ckv2,
    s_kpe0, s_kpe2,
    s_ind, s_idx,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // SPLIT
    s = pid % SPLIT
    beg = tl.load(indptr_ptr + b * s_ind).to(tl.int64)
    end = tl.load(indptr_ptr + (b + 1) * s_ind).to(tl.int64)
    seq_len = end - beg

    offs_h = tl.arange(0, 16)
    offs_d = tl.arange(0, BLOCK_D)
    offs_p = tl.arange(0, 64)

    mbase = m_ptr + (b * SPLIT + s) * 16 + offs_h
    lbase = l_ptr + (b * SPLIT + s) * 16 + offs_h

    chunk = (seq_len + SPLIT - 1) // SPLIT
    start = s * chunk
    if start < seq_len:
        qbase = q_nope_ptr + b * s_qn0 + offs_h[:, None] * s_qn1
        qn0 = tl.load(qbase + (0 * BLOCK_D + offs_d)[None, :] * s_qn2)
        qn1 = tl.load(qbase + (1 * BLOCK_D + offs_d)[None, :] * s_qn2)
        qn2 = tl.load(qbase + (2 * BLOCK_D + offs_d)[None, :] * s_qn2)
        qn3 = tl.load(qbase + (3 * BLOCK_D + offs_d)[None, :] * s_qn2)
        qp = tl.load(
            q_pe_ptr + b * s_qp0 + offs_h[:, None] * s_qp1 + offs_p[None, :] * s_qp2
        )

        m = tl.full([16], float("-inf"), dtype=tl.float32)
        l = tl.zeros([16], dtype=tl.float32)
        acc0 = tl.zeros([16, BLOCK_D], dtype=tl.float32)
        acc1 = tl.zeros([16, BLOCK_D], dtype=tl.float32)
        acc2 = tl.zeros([16, BLOCK_D], dtype=tl.float32)
        acc3 = tl.zeros([16, BLOCK_D], dtype=tl.float32)

        hi = tl.minimum(seq_len - start, chunk)
        for n0 in range(0, hi, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < hi
            tok = tl.load(idx_ptr + (beg + start + offs_n) * s_idx, mask=mask_n, other=0).to(tl.int64)
            kbase = ckv_ptr + tok[:, None] * s_ckv0
            k0 = tl.load(kbase + (0 * BLOCK_D + offs_d)[None, :] * s_ckv2, mask=mask_n[:, None], other=0.0)
            k1 = tl.load(kbase + (1 * BLOCK_D + offs_d)[None, :] * s_ckv2, mask=mask_n[:, None], other=0.0)
            k2 = tl.load(kbase + (2 * BLOCK_D + offs_d)[None, :] * s_ckv2, mask=mask_n[:, None], other=0.0)
            k3 = tl.load(kbase + (3 * BLOCK_D + offs_d)[None, :] * s_ckv2, mask=mask_n[:, None], other=0.0)
            kp = tl.load(
                kpe_ptr + tok[:, None] * s_kpe0 + offs_p[None, :] * s_kpe2,
                mask=mask_n[:, None], other=0.0,
            )

            sc = tl.dot(qn0, tl.trans(k0)) + tl.dot(qn1, tl.trans(k1)) \
                + tl.dot(qn2, tl.trans(k2)) + tl.dot(qn3, tl.trans(k3)) \
                + tl.dot(qp, tl.trans(kp))
            sc = sc * sm_scale_log2
            sc = tl.where(mask_n[None, :], sc, float("-inf"))

            m_new = tl.maximum(m, tl.max(sc, 1))
            alpha = tl.math.exp2(m - m_new)
            p = tl.math.exp2(sc - m_new[:, None])
            l = l * alpha + tl.sum(p, 1)
            kf0 = k0.to(tl.float32)
            kf1 = k1.to(tl.float32)
            kf2 = k2.to(tl.float32)
            kf3 = k3.to(tl.float32)
            acc0 = acc0 * alpha[:, None] + tl.dot(p, kf0)
            acc1 = acc1 * alpha[:, None] + tl.dot(p, kf1)
            acc2 = acc2 * alpha[:, None] + tl.dot(p, kf2)
            acc3 = acc3 * alpha[:, None] + tl.dot(p, kf3)
            m = m_new

        tl.store(mbase, m)
        tl.store(lbase, l)
        abase = acc_ptr + ((b * SPLIT + s) * 16 + offs_h)[:, None] * 512
        tl.store(abase + (0 * BLOCK_D + offs_d)[None, :], acc0)
        tl.store(abase + (1 * BLOCK_D + offs_d)[None, :], acc1)
        tl.store(abase + (2 * BLOCK_D + offs_d)[None, :], acc2)
        tl.store(abase + (3 * BLOCK_D + offs_d)[None, :], acc3)
    else:
        tl.store(mbase, tl.full([16], -1.0e30, dtype=tl.float32))
        tl.store(lbase, tl.zeros([16], dtype=tl.float32))


@triton.jit
def _mla_merge_kernel(
    acc_ptr, m_ptr, l_ptr, out_ptr, lse_ptr,
    SPLIT,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // 16
    h = pid % 16
    offs_s = tl.arange(0, BLOCK_S)
    smask = offs_s < SPLIT
    base = (b * SPLIT + offs_s) * 16 + h
    m_s = tl.load(m_ptr + base, mask=smask, other=-1.0e30)
    l_s = tl.load(l_ptr + base, mask=smask, other=0.0)
    M = tl.max(m_s)
    w = l_s * tl.math.exp2(m_s - M)
    L = tl.sum(w)
    has = L > 0.0
    wmask = smask & (w > 0.0)
    offs_d = tl.arange(0, 128)
    for d0 in range(0, 512, 128):
        tile = tl.load(
            acc_ptr + ((b * SPLIT + offs_s) * 16 + h)[:, None] * 512 + (d0 + offs_d)[None, :],
            mask=wmask[:, None],
            other=0.0,
        )
        acc_c = tl.sum(tile * w[:, None], 0)
        outv = tl.where(has, acc_c / L, 0.0)
        tl.store(out_ptr + pid * 512 + d0 + offs_d, outv.to(tl.bfloat16))
    lse_v = tl.where(has, M + tl.math.log(L) * 1.4426950408889634, float("-inf"))
    tl.store(lse_ptr + pid, lse_v)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]
    num_kv_indices = kv_indices.shape[0]

    # Check constants
    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1

    # Check constraints
    assert len_indptr == batch_size + 1
    assert num_kv_indices == kv_indptr[-1].item()

    device = q_nope.device

    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    # Device-side ragged slicing: every batch element is divided into `split`
    # chunks whose width is computed on-device from kv_indptr (no host sync,
    # never capped by average blocks). `split` is derived from static shapes
    # only so the total program count stays ~2-4 per CU.
    split = 1  # ISOLATION TEST: single split per batch, trivial merge
    block_s = triton.next_power_of_2(split)

    acc_part = torch.empty(
        (batch_size * split, num_qo_heads, head_dim_ckv), dtype=torch.float32, device=device
    )
    m_part = torch.empty(
        (batch_size * split, num_qo_heads), dtype=torch.float32, device=device
    )
    l_part = torch.empty(
        (batch_size * split, num_qo_heads), dtype=torch.float32, device=device
    )

    _mla_split_kernel[(batch_size * split,)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        acc_part, m_part, l_part,
        float(sm_scale) * LOG2E,
        split,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        kv_indptr.stride(0), kv_indices.stride(0),
        BLOCK_N=32, BLOCK_D=128,
        num_warps=8, num_stages=1,
    )

    merge_warps = 4 if block_s <= 16 else 8
    _mla_merge_kernel[(batch_size * num_qo_heads,)](
        acc_part, m_part, l_part, output, lse,
        split,
        BLOCK_S=block_s,
        num_warps=merge_warps,
    )

    return output, lse
