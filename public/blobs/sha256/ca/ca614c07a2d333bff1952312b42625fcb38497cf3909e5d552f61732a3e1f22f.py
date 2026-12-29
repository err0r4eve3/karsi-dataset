import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    QN, QP, CKV, KPE, INDPTR, INDICES,
    PART_OUT, PART_LSE, OUT, LSE,
    sm_scale_log2,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_kv_t, stride_kv_d,
    stride_kp_t, stride_kp_d,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b,
    stride_pob, stride_pos, stride_poh, stride_pod,
    stride_pl_b, stride_pl_s,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // NUM_SPLITS
    s = pid % NUM_SPLITS

    offs_h = tl.arange(0, 16)
    offs_c = tl.arange(0, 128)
    offs_p = tl.arange(0, 64)
    offs_n = tl.arange(0, BLOCK_N)

    start = tl.load(INDPTR + b)
    end = tl.load(INDPTR + b + 1)
    n = end - start
    total_blks = (n + BLOCK_N - 1) // BLOCK_N
    blk_start = (s * total_blks) // NUM_SPLITS
    blk_end = ((s + 1) * total_blks) // NUM_SPLITS

    qn_base = QN + b * stride_qn_b
    qp_base = QP + b * stride_qp_b

    m_i = tl.full([16], -float("inf"), tl.float32)
    l_i = tl.zeros([16], tl.float32)
    acc0 = tl.zeros([16, 128], tl.float32)
    acc1 = tl.zeros([16, 128], tl.float32)
    acc2 = tl.zeros([16, 128], tl.float32)
    acc3 = tl.zeros([16, 128], tl.float32)

    for blk in range(blk_start, blk_end):
        tok = start + blk * BLOCK_N + offs_n
        mask_n = tok < end
        idx = tl.load(INDICES + tok, mask=mask_n, other=0)
        kv_base = idx[:, None] * stride_kv_t

        z = tl.zeros([16, BLOCK_N], tl.float32)
        for dk in range(0, 512 // BLOCK_K):
            offs_k = dk * BLOCK_K + tl.arange(0, BLOCK_K)
            qc = tl.load(qn_base + offs_h[:, None] * stride_qn_h + offs_k[None, :] * stride_qn_d)
            kc = tl.load(CKV + kv_base + offs_k[None, :] * stride_kv_d, mask=mask_n[:, None], other=0.0)
            z = tl.dot(qc, tl.trans(kc), z)
        qp = tl.load(qp_base + offs_h[:, None] * stride_qp_h + offs_p[None, :] * stride_qp_d)
        kp = tl.load(KPE + idx[:, None] * stride_kp_t + offs_p[None, :] * stride_kp_d, mask=mask_n[:, None], other=0.0)
        z = tl.dot(qp, tl.trans(kp), z)

        z = z * sm_scale_log2
        z = tl.where(mask_n[None, :], z, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(z, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(z - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf = p.to(tl.bfloat16)
        v0 = tl.load(CKV + kv_base + offs_c[None, :] * stride_kv_d, mask=mask_n[:, None], other=0.0)
        acc0 = tl.dot(p_bf, v0, acc0 * alpha[:, None])
        v1 = tl.load(CKV + kv_base + (offs_c[None, :] + 128) * stride_kv_d, mask=mask_n[:, None], other=0.0)
        acc1 = tl.dot(p_bf, v1, acc1 * alpha[:, None])
        v2 = tl.load(CKV + kv_base + (offs_c[None, :] + 256) * stride_kv_d, mask=mask_n[:, None], other=0.0)
        acc2 = tl.dot(p_bf, v2, acc2 * alpha[:, None])
        v3 = tl.load(CKV + kv_base + (offs_c[None, :] + 384) * stride_kv_d, mask=mask_n[:, None], other=0.0)
        acc3 = tl.dot(p_bf, v3, acc3 * alpha[:, None])
        m_i = m_new

    lse_h = m_i + tl.log2(tl.maximum(l_i, 1e-30))
    if IS_SPLIT:
        if blk_start < blk_end:
            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            po = PART_OUT + b * stride_pob + s * stride_pos
            tl.store(po + offs_h[:, None] * stride_poh + offs_c[None, :] * stride_pod, acc0 * inv_l[:, None])
            tl.store(po + offs_h[:, None] * stride_poh + (offs_c[None, :] + 128) * stride_pod, acc1 * inv_l[:, None])
            tl.store(po + offs_h[:, None] * stride_poh + (offs_c[None, :] + 256) * stride_pod, acc2 * inv_l[:, None])
            tl.store(po + offs_h[:, None] * stride_poh + (offs_c[None, :] + 384) * stride_pod, acc3 * inv_l[:, None])
        tl.store(PART_LSE + b * stride_pl_b + s * stride_pl_s + offs_h, lse_h)
    else:
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        ob = OUT + b * stride_out_b
        tl.store(ob + offs_h[:, None] * stride_out_h + offs_c[None, :] * stride_out_d,
                 (acc0 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(ob + offs_h[:, None] * stride_out_h + (offs_c[None, :] + 128) * stride_out_d,
                 (acc1 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(ob + offs_h[:, None] * stride_out_h + (offs_c[None, :] + 256) * stride_out_d,
                 (acc2 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(ob + offs_h[:, None] * stride_out_h + (offs_c[None, :] + 384) * stride_out_d,
                 (acc3 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(LSE + b * stride_lse_b + offs_h, lse_h)


@triton.jit
def _combine_kernel(
    PART_OUT, PART_LSE, OUT, LSE,
    stride_pob, stride_pos, stride_poh, stride_pod,
    stride_out_b, stride_out_h, stride_out_d,
    stride_lse_b,
    stride_pl_b, stride_pl_s,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    dblk = pid & 1
    bh = pid >> 1
    b = bh // 16
    h = bh % 16
    offs_d = tl.arange(0, 256) + dblk * 256

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < NUM_SPLITS
    ls = tl.load(PART_LSE + b * stride_pl_b + offs_s * stride_pl_s + h,
                 mask=mask_s, other=-float("inf"))
    m = tl.max(ls, axis=0)
    safe_m = tl.where(m == -float("inf"), 0.0, m)
    w = tl.where(mask_s, tl.exp2(ls - safe_m), 0.0)
    sumw = tl.sum(w, axis=0)
    inv = tl.where(sumw > 0.0, 1.0 / sumw, 0.0)

    out_acc = tl.zeros([256], tl.float32)
    for si in tl.static_range(NUM_SPLITS):
        ws = tl.sum(tl.where(offs_s == si, w, 0.0), axis=0) * inv
        ld_mask = (offs_d >= 0) & (ws > 0.0)
        a = tl.load(PART_OUT + b * stride_pob + si * stride_pos + h * stride_poh + offs_d * stride_pod,
                    mask=ld_mask, other=0.0)
        out_acc += ws * a

    tl.store(OUT + b * stride_out_b + h * stride_out_h + offs_d * stride_out_d,
             out_acc.to(tl.bfloat16))
    if dblk == 0:
        lse_val = tl.where(sumw > 0.0, m + tl.log2(tl.maximum(sumw, 1e-30)), -float("inf"))
        tl.store(LSE + b * stride_lse_b + h, lse_val)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]
    num_kv_indices = kv_indices.shape[0]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1
    assert len_indptr == batch_size + 1

    device = q_nope.device
    output = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    BLOCK_N = 128
    BLOCK_K = 64
    target_ctas = 192
    total_blocks_est = (num_kv_indices + BLOCK_N - 1) // BLOCK_N
    want = (target_ctas + batch_size - 1) // batch_size
    num_splits = max(1, min(want, max(1, total_blocks_est), 16))
    scale_log2 = float(sm_scale) * 1.4426950408889634

    stride_qnb, stride_qnh, stride_qnd = q_nope.stride()
    stride_qpb, stride_qph, stride_qpd = q_pe.stride()
    stride_kvt, stride_kvp, stride_kvd = ckv_cache.stride()
    stride_kpt, stride_kpp, stride_kpd = kpe_cache.stride()
    stride_out_b, stride_out_h, stride_out_d = output.stride()
    stride_lse_b = lse.stride(0)

    grid = (batch_size * num_splits,)
    if num_splits == 1:
        _mla_decode_kernel[grid](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            lse, lse, output, lse,
            scale_log2,
            stride_qnb, stride_qnh, stride_qnd,
            stride_qpb, stride_qph, stride_qpd,
            stride_kvt, stride_kvd, stride_kpt, stride_kpd,
            stride_out_b, stride_out_h, stride_out_d, stride_lse_b,
            0, 0, 0, 0, 0, 0,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, NUM_SPLITS=1, IS_SPLIT=False,
            num_warps=8, num_stages=1,
        )
    else:
        part_out = torch.empty((batch_size, num_splits, num_qo_heads, head_dim_ckv),
                               dtype=torch.float32, device=device)
        part_lse = torch.empty((batch_size, num_splits, num_qo_heads),
                               dtype=torch.float32, device=device)
        pob, pos_, poh, pod = part_out.stride()
        plb, pls, plh = part_lse.stride()
        _mla_decode_kernel[grid](
            q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
            part_out, part_lse, output, lse,
            scale_log2,
            stride_qnb, stride_qnh, stride_qnd,
            stride_qpb, stride_qph, stride_qpd,
            stride_kvt, stride_kvd, stride_kpt, stride_kpd,
            stride_out_b, stride_out_h, stride_out_d, stride_lse_b,
            pob, pos_, poh, pod,
            plb, pls,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, NUM_SPLITS=num_splits, IS_SPLIT=True,
            num_warps=8, num_stages=1,
        )
        block_s = triton.next_power_of_2(num_splits)
        _combine_kernel[(batch_size * num_qo_heads * 2,)](
            part_out, part_lse, output, lse,
            pob, pos_, poh, pod,
            stride_out_b, stride_out_h, stride_out_d, stride_lse_b,
            plb, pls,
            NUM_SPLITS=num_splits, BLOCK_S=block_s,
            num_warps=4, num_stages=1,
        )
    return output, lse
