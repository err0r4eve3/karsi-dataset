import torch
import triton
import triton.language as tl


@triton.jit
def _stage1(
    qn_ptr, qp_ptr, ckv_ptr, kpe_ptr, indptr_ptr, idx_ptr,
    out_ptr, lse_ptr, part_out_ptr, part_m_ptr, part_l_ptr,
    sm_scale,
    s_qn0, s_qn1, s_qn2,
    s_qp0, s_qp1, s_qp2,
    s_ckv0, s_ckv2,
    s_kpe0, s_kpe2,
    s_out0, s_out1, s_out2,
    s_lse0, s_lse1,
    s_indptr, s_idx,
    B, split,
    FINAL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    H: tl.constexpr = 16
    D: tl.constexpr = 512
    DPE: tl.constexpr = 64
    LOG2E: tl.constexpr = 1.4426950408889634

    pid = tl.program_id(0)
    b = pid // split
    sp = pid - b * split

    kv_start = tl.load(indptr_ptr + b * s_indptr)
    kv_end = tl.load(indptr_ptr + (b + 1) * s_indptr)
    L = kv_end - kv_start

    h = tl.arange(0, H)
    d = tl.arange(0, D)
    dp = tl.arange(0, DPE)

    chunk = (L + split - 1) // split
    t0 = kv_start + sp * chunk
    t1 = tl.minimum(kv_end, t0 + chunk)

    if t0 >= t1:
        if FINAL:
            z = tl.zeros((H, D), dtype=tl.float32).to(tl.bfloat16)
            tl.store(out_ptr + b * s_out0 + h[:, None] * s_out1 + d[None, :] * s_out2, z)
            ninf = tl.full((H,), -float("inf"), tl.float32)
            tl.store(lse_ptr + b * s_lse0 + h * s_lse1, ninf)
        else:
            zacc = tl.zeros((H, D), dtype=tl.float32)
            tl.store(part_out_ptr + pid * H * D + h[:, None] * D + d[None, :], zacc)
            ninf = tl.full((H,), -float("inf"), tl.float32)
            zl = tl.zeros((H,), dtype=tl.float32)
            tl.store(part_m_ptr + pid * H + h, ninf)
            tl.store(part_l_ptr + pid * H + h, zl)
    else:
        DC: tl.constexpr = 128
        dc = tl.arange(0, DC)
        qbase = qn_ptr + b * s_qn0 + h[:, None] * s_qn1
        q0 = tl.load(qbase + dc[None, :] * s_qn2)
        q1 = tl.load(qbase + (DC + dc)[None, :] * s_qn2)
        q2 = tl.load(qbase + (2 * DC + dc)[None, :] * s_qn2)
        q3 = tl.load(qbase + (3 * DC + dc)[None, :] * s_qn2)
        qp = tl.load(qp_ptr + b * s_qp0 + h[:, None] * s_qp1 + dp[None, :] * s_qp2)

        m = tl.full((H,), -float("inf"), tl.float32)
        l = tl.zeros((H,), tl.float32)
        acc0 = tl.zeros((H, DC), tl.float32)
        acc1 = tl.zeros((H, DC), tl.float32)
        acc2 = tl.zeros((H, DC), tl.float32)
        acc3 = tl.zeros((H, DC), tl.float32)
        scale2 = sm_scale * LOG2E

        for start in range(t0, t1, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < t1
            pages = tl.load(idx_ptr + offs * s_idx, mask=mask, other=0).to(tl.int64)
            kbase = ckv_ptr + pages[:, None] * s_ckv0
            m2d = mask[:, None]
            k0 = tl.load(kbase + dc[None, :] * s_ckv2, mask=m2d, other=0.0)
            k1 = tl.load(kbase + (DC + dc)[None, :] * s_ckv2, mask=m2d, other=0.0)
            k2 = tl.load(kbase + (2 * DC + dc)[None, :] * s_ckv2, mask=m2d, other=0.0)
            k3 = tl.load(kbase + (3 * DC + dc)[None, :] * s_ckv2, mask=m2d, other=0.0)
            kp = tl.load(
                kpe_ptr + pages[:, None] * s_kpe0 + dp[None, :] * s_kpe2,
                mask=m2d, other=0.0,
            )
            logits = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
            logits = logits + tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)
            logits = logits + tl.dot(q2, tl.trans(k2), out_dtype=tl.float32)
            logits = logits + tl.dot(q3, tl.trans(k3), out_dtype=tl.float32)
            logits = logits + tl.dot(qp, tl.trans(kp), out_dtype=tl.float32)
            logits = logits * scale2
            logits = tl.where(mask[None, :], logits, -float("inf"))
            m_new = tl.maximum(m, tl.max(logits, axis=1))
            alpha = tl.exp2(m - m_new)
            p = tl.exp2(logits - m_new[:, None])
            p = tl.where(mask[None, :], p, 0.0)
            l = l * alpha + tl.sum(p, axis=1)
            pb = p.to(tl.bfloat16)
            acc0 = acc0 * alpha[:, None] + tl.dot(pb, k0, out_dtype=tl.float32)
            acc1 = acc1 * alpha[:, None] + tl.dot(pb, k1, out_dtype=tl.float32)
            acc2 = acc2 * alpha[:, None] + tl.dot(pb, k2, out_dtype=tl.float32)
            acc3 = acc3 * alpha[:, None] + tl.dot(pb, k3, out_dtype=tl.float32)
            m = m_new

        if FINAL:
            obase = out_ptr + b * s_out0 + h[:, None] * s_out1
            inv = 1.0 / l[:, None]
            tl.store(obase + dc[None, :] * s_out2, (acc0 * inv).to(tl.bfloat16))
            tl.store(obase + (DC + dc)[None, :] * s_out2, (acc1 * inv).to(tl.bfloat16))
            tl.store(obase + (2 * DC + dc)[None, :] * s_out2, (acc2 * inv).to(tl.bfloat16))
            tl.store(obase + (3 * DC + dc)[None, :] * s_out2, (acc3 * inv).to(tl.bfloat16))
            lse = m + tl.log(l) * LOG2E
            tl.store(lse_ptr + b * s_lse0 + h * s_lse1, lse)
        else:
            pbase = part_out_ptr + pid * H * D + h[:, None] * D
            tl.store(pbase + dc[None, :], acc0)
            tl.store(pbase + (DC + dc)[None, :], acc1)
            tl.store(pbase + (2 * DC + dc)[None, :], acc2)
            tl.store(pbase + (3 * DC + dc)[None, :], acc3)
            tl.store(part_m_ptr + pid * H + h, m)
            tl.store(part_l_ptr + pid * H + h, l)


@triton.jit
def _stage2(
    part_out_ptr, part_m_ptr, part_l_ptr,
    out_ptr, lse_ptr,
    s_out0, s_out1, s_out2,
    s_lse0, s_lse1,
    split,
    H: tl.constexpr,
    D: tl.constexpr,
    DC: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    NDC: tl.constexpr = D // DC

    pid = tl.program_id(0)
    b = pid // (H * NDC)
    rem = pid - b * (H * NDC)
    h = rem // NDC
    dc = rem - h * NDC
    d = dc * DC + tl.arange(0, DC)
    base = b * split

    idx0 = base * H + h
    mmax = tl.load(part_m_ptr + idx0)
    for s in range(1, split):
        mi = tl.load(part_m_ptr + (base + s) * H + h)
        mmax = tl.maximum(mmax, mi)

    if mmax < -3.0e38:
        z = tl.zeros((DC,), dtype=tl.float32).to(tl.bfloat16)
        tl.store(out_ptr + b * s_out0 + h * s_out1 + d * s_out2, z)
        if dc == 0:
            tl.store(lse_ptr + b * s_lse0 + h * s_lse1, -float("inf"))
    else:
        m0 = tl.load(part_m_ptr + idx0)
        l0 = tl.load(part_l_ptr + idx0)
        w0 = tl.exp2(m0 - mmax)
        lsum = l0 * w0
        acc = tl.load(part_out_ptr + base * H * D + h * D + d) * w0
        for s in range(1, split):
            idx = (base + s) * H + h
            mi = tl.load(part_m_ptr + idx)
            li = tl.load(part_l_ptr + idx)
            w = tl.exp2(mi - mmax)
            lsum = lsum + li * w
            acc = acc + tl.load(part_out_ptr + (base + s) * H * D + h * D + d) * w
        out = acc / lsum
        tl.store(out_ptr + b * s_out0 + h * s_out1 + d * s_out2, out.to(tl.bfloat16))
        if dc == 0:
            lse = mmax + tl.log(lsum) * LOG2E
            tl.store(lse_ptr + b * s_lse0 + h * s_lse1, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    B, H, D = q_nope.shape
    DPE = q_pe.shape[-1]
    num_kv = kv_indices.shape[0]
    assert H == 16 and D == 512 and DPE == 64
    assert ckv_cache.shape[1] == 1
    assert kpe_cache.shape[1] == 1
    assert ckv_cache.shape[0] == kpe_cache.shape[0]
    assert kv_indptr.shape[0] == B + 1

    device = q_nope.device

    output = torch.empty((B, H, D), dtype=torch.bfloat16, device=device)
    lse = torch.empty((B, H), dtype=torch.float32, device=device)

    BLOCK_N = 16
    blocks_est = (num_kv + BLOCK_N - 1) // BLOCK_N
    split = 1
    if blocks_est > B:
        desired = min(blocks_est, 192)
        split = (desired + B - 1) // B
    final = split == 1
    P = B * split
    if final:
        part_out = lse
        part_m = lse
        part_l = lse
    else:
        part_out = torch.empty((P, H, D), dtype=torch.float32, device=device)
        part_m = torch.empty((P, H), dtype=torch.float32, device=device)
        part_l = torch.empty((P, H), dtype=torch.float32, device=device)

    s_qn = q_nope.stride()
    s_qp = q_pe.stride()
    s_ckv = ckv_cache.stride()
    s_kpe = kpe_cache.stride()
    s_out = output.stride()
    s_lse = lse.stride()

    _stage1[(P,)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        output, lse, part_out, part_m, part_l, sm_scale,
        s_qn[0], s_qn[1], s_qn[2],
        s_qp[0], s_qp[1], s_qp[2],
        s_ckv[0], s_ckv[2],
        s_kpe[0], s_kpe[2],
        s_out[0], s_out[1], s_out[2],
        s_lse[0], s_lse[1],
        kv_indptr.stride(0), kv_indices.stride(0),
        B, split,
        FINAL=final, BLOCK_N=BLOCK_N,
        num_warps=8, num_stages=1,
    )
    if not final:
        DC = 128
        _stage2[(B * H * (D // DC),)](
            part_out, part_m, part_l, output, lse,
            s_out[0], s_out[1], s_out[2],
            s_lse[0], s_lse[1],
            split,
            H=H, D=D, DC=DC,
            num_warps=2, num_stages=1,
        )
    return output, lse
