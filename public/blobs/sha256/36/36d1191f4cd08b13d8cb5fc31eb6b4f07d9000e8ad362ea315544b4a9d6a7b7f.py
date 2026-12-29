import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _mla_decode_split(
    qn_ptr,
    qp_ptr,
    ckv_ptr,
    kpe_ptr,
    indptr_ptr,
    indices_ptr,
    out_ptr,
    lse_ptr,
    pacc_ptr,
    pm_ptr,
    pl_ptr,
    scale2,
    qn_sb,
    qp_sb,
    H: tl.constexpr,
    D: tl.constexpr,
    DPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT: tl.constexpr,
    DIRECT: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // SPLIT
    s = pid % SPLIT
    ip = indptr_ptr + b
    beg = tl.load(ip)
    end = tl.load(ip + 1)
    L = end - beg
    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    if L <= 0:
        if DIRECT:
            tl.store(
                out_ptr + b * (H * D) + offs_h[:, None] * D + offs_d[None, :],
                tl.zeros((H, D), dtype=tl.bfloat16),
            )
            tl.store(
                lse_ptr + b * H + offs_h,
                tl.full((H,), -float("inf"), tl.float32),
            )
        return
    chunk = tl.cdiv(L, SPLIT)
    t0 = s * chunk
    t1 = tl.minimum(L, t0 + chunk)
    if t0 >= t1:
        if not DIRECT:
            poff = (b * SPLIT + s) * H
            tl.store(pm_ptr + poff + offs_h, tl.full((H,), -float("inf"), tl.float32))
            tl.store(pl_ptr + poff + offs_h, tl.zeros((H,), tl.float32))
            tl.store(
                pacc_ptr + (poff + offs_h[:, None]) * D + offs_d[None, :],
                tl.zeros((H, D), tl.float32),
            )
        return

    offs_dp = tl.arange(0, DPE)
    qn = tl.load(qn_ptr + b * qn_sb + offs_h[:, None] * D + offs_d[None, :])
    qp = tl.load(qp_ptr + b * qp_sb + offs_h[:, None] * DPE + offs_dp[None, :])

    m = tl.full((H,), -float("inf"), tl.float32)
    l = tl.zeros((H,), tl.float32)
    acc = tl.zeros((H, D), tl.float32)

    for t in range(t0, t1, BLOCK_N):
        offs_n = t + tl.arange(0, BLOCK_N)
        mask_n = offs_n < t1
        pg = tl.load(indices_ptr + beg + offs_n, mask=mask_n, other=0)
        kc = tl.load(
            ckv_ptr + pg[:, None] * D + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        kp = tl.load(
            kpe_ptr + pg[:, None] * DPE + offs_dp[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        sc = (
            tl.dot(kc, tl.trans(qn), out_dtype=tl.float32)
            + tl.dot(kp, tl.trans(qp), out_dtype=tl.float32)
        ) * scale2
        sc = tl.where(mask_n[:, None], sc, -float("inf"))
        m_new = tl.maximum(m, tl.max(sc, axis=0))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(sc - m_new[None, :])
        l = l * alpha + tl.sum(p, axis=0)
        acc = acc * alpha[:, None] + tl.dot(
            tl.trans(p.to(tl.bfloat16)), kc, out_dtype=tl.float32
        )
        m = m_new

    if DIRECT:
        out = acc / l[:, None]
        tl.store(
            out_ptr + b * (H * D) + offs_h[:, None] * D + offs_d[None, :],
            out.to(tl.bfloat16),
        )
        tl.store(lse_ptr + b * H + offs_h, m + tl.log(l) * 1.4426950408889634)
    else:
        poff = (b * SPLIT + s) * H
        tl.store(pm_ptr + poff + offs_h, m)
        tl.store(pl_ptr + poff + offs_h, l)
        tl.store(pacc_ptr + (poff + offs_h[:, None]) * D + offs_d[None, :], acc)


@triton.jit
def _mla_decode_combine(
    pacc_ptr,
    pm_ptr,
    pl_ptr,
    indptr_ptr,
    out_ptr,
    lse_ptr,
    H: tl.constexpr,
    D: tl.constexpr,
    SPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    beg = tl.load(indptr_ptr + b)
    end = tl.load(indptr_ptr + b + 1)
    offs_d = tl.arange(0, D)
    if end <= beg:
        tl.store(
            out_ptr + b * H * D + h * D + offs_d,
            tl.zeros((D,), dtype=tl.bfloat16),
        )
        tl.store(lse_ptr + b * H + h, -float("inf"))
        return
    idx0 = (b * SPLIT) * H + h
    m = tl.load(pm_ptr + idx0)
    l = tl.load(pl_ptr + idx0)
    acc = tl.load(pacc_ptr + idx0 * D + offs_d)
    for s in tl.static_range(1, SPLIT):
        idx = (b * SPLIT + s) * H + h
        ms = tl.load(pm_ptr + idx)
        ls = tl.load(pl_ptr + idx)
        as_ = tl.load(pacc_ptr + idx * D + offs_d)
        m_new = tl.maximum(m, ms)
        alpha = tl.exp2(m - m_new)
        beta = tl.exp2(ms - m_new)
        l = l * alpha + ls * beta
        acc = acc * alpha + as_ * beta
        m = m_new
    out = acc / l
    tl.store(out_ptr + b * H * D + h * D + offs_d, out.to(tl.bfloat16))
    tl.store(lse_ptr + b * H + h, m + tl.log(l) * 1.4426950408889634)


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
    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)
    if batch_size == 0:
        return output, lse

    if num_kv_indices <= 128 or batch_size >= 32:
        split = 1
    else:
        split = (128 + batch_size - 1) // batch_size
        split = min(max(split, 2), 32)

    scale2 = float(sm_scale) * LOG2E
    qn_sb = q_nope.stride(0)
    qp_sb = q_pe.stride(0)

    if split == 1:
        _mla_decode_split[(batch_size,)](
            q_nope,
            q_pe,
            ckv_cache,
            kpe_cache,
            kv_indptr,
            kv_indices,
            output,
            lse,
            output,
            lse,
            lse,
            scale2,
            qn_sb,
            qp_sb,
            H=16,
            D=512,
            DPE=64,
            BLOCK_N=128,
            SPLIT=1,
            DIRECT=True,
            num_warps=8,
            num_stages=1,
        )
    else:
        pacc = torch.empty(
            (batch_size, split, 16, 512), dtype=torch.float32, device=device
        )
        pm = torch.empty((batch_size, split, 16), dtype=torch.float32, device=device)
        pl = torch.empty((batch_size, split, 16), dtype=torch.float32, device=device)
        _mla_decode_split[(batch_size * split,)](
            q_nope,
            q_pe,
            ckv_cache,
            kpe_cache,
            kv_indptr,
            kv_indices,
            output,
            lse,
            pacc,
            pm,
            pl,
            scale2,
            qn_sb,
            qp_sb,
            H=16,
            D=512,
            DPE=64,
            BLOCK_N=128,
            SPLIT=split,
            DIRECT=False,
            num_warps=8,
            num_stages=1,
        )
        _mla_decode_combine[(batch_size * 16,)](
            pacc,
            pm,
            pl,
            kv_indptr,
            output,
            lse,
            H=16,
            D=512,
            SPLIT=split,
            num_warps=4,
        )

    return output, lse
