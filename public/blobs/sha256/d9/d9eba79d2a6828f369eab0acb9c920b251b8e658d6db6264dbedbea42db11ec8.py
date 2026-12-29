import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_stage1(
    QN, QP, KC, KP, IND, IDX, ACC, M_WS, L_WS,
    stride_qn_b, stride_qn_h,
    stride_qp_b, stride_qp_h,
    stride_kc_p, stride_kp_p,
    stride_acc_b, stride_acc_s, stride_acc_h,
    stride_ml_b, stride_ml_s,
    scale2, SPLIT,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_PE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // SPLIT
    split = pid % SPLIT

    start = tl.load(IND + b)
    end = tl.load(IND + b + 1)
    L = end - start

    total_blks = tl.cdiv(L, BLOCK_N)
    blks_per_split = tl.cdiv(total_blks, SPLIT)
    blk_start = split * blks_per_split
    blk_end = tl.minimum(total_blks, blk_start + blks_per_split)

    offs_h = tl.arange(0, NUM_HEADS)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_dp = tl.arange(0, HEAD_DIM_PE)
    ml_off = b * stride_ml_b + split * stride_ml_s + offs_h

    if blk_start < blk_end:
        m_i = tl.full([NUM_HEADS], float("-inf"), tl.float32)
        l_i = tl.zeros([NUM_HEADS], tl.float32)
        acc = tl.zeros([NUM_HEADS, HEAD_DIM], tl.float32)
        offs_k = tl.arange(0, BLOCK_K)

        for blk in range(blk_start, blk_end):
            offs_n = blk * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L
            tok = tl.load(IDX + start + offs_n, mask=mask_n, other=0).to(tl.int64)
            qk = tl.zeros([NUM_HEADS, BLOCK_N], tl.float32)
            for d0 in range(0, HEAD_DIM, BLOCK_K):
                offs_kd = d0 + offs_k
                qn_c = tl.load(
                    QN + b * stride_qn_b + offs_h[:, None] * stride_qn_h
                    + offs_kd[None, :]
                )
                kc_c = tl.load(
                    KC + tok[:, None] * stride_kc_p + offs_kd[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                )
                qk += tl.dot(qn_c, tl.trans(kc_c), out_dtype=tl.float32)
            qp = tl.load(
                QP + b * stride_qp_b + offs_h[:, None] * stride_qp_h + offs_dp[None, :]
            )
            kp = tl.load(
                KP + tok[:, None] * stride_kp_p + offs_dp[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            qk += tl.dot(qp, tl.trans(kp), out_dtype=tl.float32)
            qk = qk * scale2
            qk = tl.where(mask_n[None, :], qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            kc = tl.load(
                KC + tok[:, None] * stride_kc_p + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(
                p.to(tl.bfloat16), kc, out_dtype=tl.float32
            )
            m_i = m_new

        acc_off = (
            b * stride_acc_b
            + split * stride_acc_s
            + offs_h[:, None] * stride_acc_h
            + offs_d[None, :]
        )
        tl.store(ACC + acc_off, acc)
        tl.store(M_WS + ml_off, m_i)
        tl.store(L_WS + ml_off, l_i)
    else:
        tl.store(M_WS + ml_off, tl.full([NUM_HEADS], float("-inf"), tl.float32))
        tl.store(L_WS + ml_off, tl.zeros([NUM_HEADS], tl.float32))


@triton.jit
def _mla_decode_stage2(
    ACC, M_WS, L_WS, OUT, LSE,
    stride_acc_b, stride_acc_s, stride_acc_h,
    stride_ml_b, stride_ml_s,
    stride_out_b, stride_out_h,
    SPLIT,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // NUM_HEADS
    h = pid % NUM_HEADS
    offs_d = tl.arange(0, HEAD_DIM)

    m_g = -1.0e30
    for s in range(SPLIT):
        ls = tl.load(L_WS + b * stride_ml_b + s * stride_ml_s + h)
        ms = tl.load(M_WS + b * stride_ml_b + s * stride_ml_s + h)
        m_g = tl.maximum(m_g, tl.where(ls > 0.0, ms, -1.0e30))

    l_tot = 0.0
    acc = tl.zeros([HEAD_DIM], tl.float32)
    for s in range(SPLIT):
        ls = tl.load(L_WS + b * stride_ml_b + s * stride_ml_s + h)
        ms = tl.load(M_WS + b * stride_ml_b + s * stride_ml_s + h)
        active = ls > 0.0
        w = tl.where(active, tl.exp2(ms - m_g), 0.0)
        l_tot += w * ls
        a = tl.load(
            ACC + b * stride_acc_b + s * stride_acc_s + h * stride_acc_h + offs_d,
            mask=(offs_d < HEAD_DIM) & active,
            other=0.0,
        )
        acc += w * a

    valid = l_tot > 0.0
    l_safe = tl.where(valid, l_tot, 1.0)
    out = acc * tl.where(valid, 1.0 / l_safe, 0.0)
    lse = tl.where(
        valid,
        m_g + tl.log(l_safe) * 1.4426950408889634,
        float("-inf"),
    )
    tl.store(OUT + b * stride_out_b + h * stride_out_h + offs_d, out.to(tl.bfloat16))
    tl.store(LSE + b * NUM_HEADS + h, lse)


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
    scale2 = float(sm_scale) * 1.4426950408889634

    if batch_size <= 2:
        SPLIT = 32
    elif batch_size <= 16:
        SPLIT = 16
    else:
        SPLIT = 8

    output = torch.empty(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty(
        (batch_size, num_qo_heads), dtype=torch.float32, device=device
    )
    acc = torch.empty(
        (batch_size, SPLIT, num_qo_heads, head_dim_ckv),
        dtype=torch.float32,
        device=device,
    )
    m_ws = torch.empty(
        (batch_size, SPLIT, num_qo_heads), dtype=torch.float32, device=device
    )
    l_ws = torch.empty_like(m_ws)

    _mla_decode_stage1[(batch_size * SPLIT,)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, acc, m_ws, l_ws,
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv_cache.stride(0), kpe_cache.stride(0),
        acc.stride(0), acc.stride(1), acc.stride(2),
        m_ws.stride(0), m_ws.stride(1),
        scale2, SPLIT,
        BLOCK_N=32,
        BLOCK_K=128,
        NUM_HEADS=num_qo_heads,
        HEAD_DIM=head_dim_ckv,
        HEAD_DIM_PE=head_dim_kpe,
        num_warps=4,
        num_stages=1,
    )
    _mla_decode_stage2[(batch_size * num_qo_heads,)](
        acc, m_ws, l_ws, output, lse,
        acc.stride(0), acc.stride(1), acc.stride(2),
        m_ws.stride(0), m_ws.stride(1),
        output.stride(0), output.stride(1),
        SPLIT,
        NUM_HEADS=num_qo_heads,
        HEAD_DIM=head_dim_ckv,
        num_warps=1,
    )
    return output, lse
