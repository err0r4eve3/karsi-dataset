import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
NEG_INF = tl.constexpr(float("-inf"))


@triton.jit
def _mla_decode_split_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, indices_ptr,
    out_ptr, lse_ptr, part_acc_ptr, part_m_ptr, part_l_ptr,
    sm_scale2,
    stride_qnb, stride_qnh, stride_qnd,
    stride_qpb, stride_qph, stride_qpd,
    stride_ckvp, stride_ckvd,
    stride_kpep, stride_kped,
    stride_inptr, stride_idx,
    stride_ob, stride_oh, stride_od,
    stride_lseb, stride_lseh,
    stride_pas, stride_pab, stride_pah, stride_pad,
    stride_pms, stride_pmb, stride_pmh,
    S,
    BLOCK_N: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    pid_s = tl.program_id(0)
    b = tl.program_id(1)

    start = tl.load(indptr_ptr + b * stride_inptr)
    end = tl.load(indptr_ptr + (b + 1) * stride_inptr)
    L = end - start

    if IS_SPLIT:
        chunk = (L + S - 1) // S
        s_start = pid_s * chunk
        s_end = tl.minimum(L, s_start + chunk)
    else:
        s_start = 0
        s_end = L

    offs_h = tl.arange(0, 16)
    offs_d = tl.arange(0, 128)
    offs_64 = tl.arange(0, 64)

    qn_base = q_nope_ptr + b * stride_qnb + offs_h[:, None] * stride_qnh
    qn0 = tl.load(qn_base + offs_d[None, :] * stride_qnd)
    qn1 = tl.load(qn_base + (offs_d[None, :] + 128) * stride_qnd)
    qn2 = tl.load(qn_base + (offs_d[None, :] + 256) * stride_qnd)
    qn3 = tl.load(qn_base + (offs_d[None, :] + 384) * stride_qnd)
    qp = tl.load(q_pe_ptr + b * stride_qpb + offs_h[:, None] * stride_qph + offs_64[None, :] * stride_qpd)

    m_i = tl.full([16], NEG_INF, tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc0 = tl.zeros([16, 128], dtype=tl.float32)
    acc1 = tl.zeros([16, 128], dtype=tl.float32)
    acc2 = tl.zeros([16, 128], dtype=tl.float32)
    acc3 = tl.zeros([16, 128], dtype=tl.float32)

    span = tl.maximum(s_end - s_start, 0)
    num_tiles = (span + BLOCK_N - 1) // BLOCK_N
    offs_n = tl.arange(0, BLOCK_N)

    for it in range(0, num_tiles):
        tok_pos = s_start + it * BLOCK_N + offs_n
        mask_n = tok_pos < s_end
        idx = tl.load(indices_ptr + (start + tok_pos) * stride_idx, mask=mask_n, other=0)
        idx64 = idx.to(tl.int64)
        row_off = idx64 * stride_ckvp
        kc0 = tl.load(ckv_ptr + row_off[:, None] + offs_d[None, :] * stride_ckvd, mask=mask_n[:, None], other=0.0)
        kc1 = tl.load(ckv_ptr + row_off[:, None] + (offs_d[None, :] + 128) * stride_ckvd, mask=mask_n[:, None], other=0.0)
        kc2 = tl.load(ckv_ptr + row_off[:, None] + (offs_d[None, :] + 256) * stride_ckvd, mask=mask_n[:, None], other=0.0)
        kc3 = tl.load(ckv_ptr + row_off[:, None] + (offs_d[None, :] + 384) * stride_ckvd, mask=mask_n[:, None], other=0.0)
        kp = tl.load(kpe_ptr + idx64[:, None] * stride_kpep + offs_64[None, :] * stride_kped, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(qn0, tl.trans(kc0))
        qk = tl.dot(qn1, tl.trans(kc1), qk)
        qk = tl.dot(qn2, tl.trans(kc2), qk)
        qk = tl.dot(qn3, tl.trans(kc3), qk)
        qk = tl.dot(qp, tl.trans(kp), qk)
        qk = qk * sm_scale2
        qk = tl.where(mask_n[None, :], qk, NEG_INF)

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf = p.to(tl.bfloat16)
        acc0 = tl.dot(p_bf, kc0, acc0 * alpha[:, None])
        acc1 = tl.dot(p_bf, kc1, acc1 * alpha[:, None])
        acc2 = tl.dot(p_bf, kc2, acc2 * alpha[:, None])
        acc3 = tl.dot(p_bf, kc3, acc3 * alpha[:, None])
        m_i = m_new

    if IS_SPLIT:
        pbase = part_acc_ptr + pid_s * stride_pas + b * stride_pab + offs_h[:, None] * stride_pah
        tl.store(pbase + offs_d[None, :] * stride_pad, acc0)
        tl.store(pbase + (offs_d[None, :] + 128) * stride_pad, acc1)
        tl.store(pbase + (offs_d[None, :] + 256) * stride_pad, acc2)
        tl.store(pbase + (offs_d[None, :] + 384) * stride_pad, acc3)
        mbase = pid_s * stride_pms + b * stride_pmb + offs_h * stride_pmh
        tl.store(part_m_ptr + mbase, m_i)
        tl.store(part_l_ptr + mbase, l_i)
    else:
        obase = out_ptr + b * stride_ob + offs_h[:, None] * stride_oh
        tl.store(obase + offs_d[None, :] * stride_od, acc0.to(tl.bfloat16))
        tl.store(obase + (offs_d[None, :] + 128) * stride_od, acc1.to(tl.bfloat16))
        tl.store(obase + (offs_d[None, :] + 256) * stride_od, acc2.to(tl.bfloat16))
        tl.store(obase + (offs_d[None, :] + 384) * stride_od, acc3.to(tl.bfloat16))
        lse_val = tl.where(l_i > 0.0, m_i + tl.log2(l_i), m_i)
        tl.store(lse_ptr + b * stride_lseb + offs_h * stride_lseh, lse_val)


@triton.jit
def _mla_decode_combine_kernel(
    part_acc_ptr, part_m_ptr, part_l_ptr,
    out_ptr, lse_ptr,
    stride_pas, stride_pab, stride_pah, stride_pad,
    stride_pms, stride_pmb, stride_pmh,
    stride_ob, stride_oh, stride_od,
    stride_lseb, stride_lseh,
    S,
    BLOCK_S: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    ml_off = offs_s * stride_pms + b * stride_pmb + h * stride_pmh
    m_s = tl.load(part_m_ptr + ml_off, mask=mask_s, other=NEG_INF)
    l_s = tl.load(part_l_ptr + ml_off, mask=mask_s, other=0.0)
    M = tl.max(m_s, axis=0)
    finite = M > NEG_INF
    safe_M = tl.where(finite, M, 0.0)
    w = tl.exp2(m_s - safe_M)
    Lsum = tl.sum(l_s * w, axis=0)
    valid = Lsum > 0.0
    inv_L = tl.where(valid, 1.0 / tl.where(valid, Lsum, 1.0), 0.0)
    for dc in tl.static_range(0, 4):
        offs_d = dc * 128 + tl.arange(0, 128)
        abase = (part_acc_ptr
                 + offs_s[:, None] * stride_pas
                 + b * stride_pab
                 + h * stride_pah
                 + offs_d[None, :] * stride_pad)
        acc2d = tl.load(abase, mask=mask_s[:, None], other=0.0)
        acc = tl.sum(acc2d * w[:, None], axis=0)
        tl.store(out_ptr + b * stride_ob + h * stride_oh + offs_d * stride_od,
                 (acc * inv_L).to(tl.bfloat16))
    lse_val = tl.where(valid, M + tl.log2(tl.where(valid, Lsum, 1.0)), NEG_INF)
    tl.store(lse_ptr + b * stride_lseb + h * stride_lseh, lse_val)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1
    assert kv_indptr.shape[0] == batch_size + 1

    if torch.is_tensor(sm_scale):
        sm_scale2 = float(sm_scale.item()) * _LOG2E
    else:
        sm_scale2 = float(sm_scale) * _LOG2E

    device = q_nope.device
    B = int(batch_size)
    total_kv = int(kv_indices.shape[0])

    # Split-KV selection: enough programs to fill 96 CUs, no pointless splits of tiny rows
    s_par = (384 + B - 1) // B
    s_data = max(1, (total_kv + B * 8 - 1) // (B * 8))
    s_mem = max(1, (32 * 1024 * 1024) // (B * 16 * 512 * 4))
    S = max(1, min(32, s_par, s_data, s_mem))

    out = torch.empty((B, 16, 512), dtype=torch.bfloat16, device=device)
    lse = torch.empty((B, 16), dtype=torch.float32, device=device)

    if S == 1:
        _mla_decode_split_kernel[(1, B)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            out, lse, out, lse, lse,
            sm_scale2,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1),
            0, 0, 0, 0, 0, 0, 0,
            1,
            BLOCK_N=32, IS_SPLIT=False,
            num_warps=4, num_stages=1,
        )
    else:
        part_acc = torch.empty((S, B, 16, 512), dtype=torch.float32, device=device)
        part_m = torch.empty((S, B, 16), dtype=torch.float32, device=device)
        part_l = torch.empty((S, B, 16), dtype=torch.float32, device=device)
        _mla_decode_split_kernel[(S, B)](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            out, lse, part_acc, part_m, part_l,
            sm_scale2,
            q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
            q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
            ckv_cache.stride(0), ckv_cache.stride(2),
            kpe_cache.stride(0), kpe_cache.stride(2),
            kv_indptr.stride(0), kv_indices.stride(0),
            out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1),
            part_acc.stride(0), part_acc.stride(1), part_acc.stride(2), part_acc.stride(3),
            part_m.stride(0), part_m.stride(1), part_m.stride(2),
            S,
            BLOCK_N=32, IS_SPLIT=True,
            num_warps=4, num_stages=1,
        )
        _mla_decode_combine_kernel[(B, 16)](
            part_acc, part_m, part_l, out, lse,
            part_acc.stride(0), part_acc.stride(1), part_acc.stride(2), part_acc.stride(3),
            part_m.stride(0), part_m.stride(1), part_m.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1),
            S,
            BLOCK_S=32,
            num_warps=4, num_stages=1,
        )

    return out, lse
