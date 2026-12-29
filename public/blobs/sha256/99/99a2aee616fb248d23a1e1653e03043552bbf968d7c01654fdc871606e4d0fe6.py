import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK_D_L1_S = 32
NW_L1_S = 2
BLOCK_D_L1_L = 128
NW_L1_L = 2

BLOCK_D_128 = 8
NW_128 = 4
BLOCK_D_256 = 4
NW_256 = 4
BLOCK_D_1024 = 1
NW_1024 = 4

BLOCK_Q_FLAT_MED = 256
NW_FLAT_MED = 4

BLOCK_Q_FLAT_LARGE = 256
NW_FLAT_LARGE = 4


@triton.jit
def _causal_conv1d_l1_w4_u64w_kernel(
    x_ptr,
    w_u64_ptr,
    b_ptr,
    s_ptr,
    out_ptr,
    fs_ptr,
    D,
    stride_xd,
    stride_bd,
    stride_sd,
    stride_sk,
    stride_od,
    stride_fsd,
    stride_fsk,
    HAS_BIAS: tl.constexpr,
    HAS_STATE: tl.constexpr,
    HAS_SILU: tl.constexpr,
    RETURN_FINAL_STATE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    d = pid * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask = d < D

    x0 = tl.load(x_ptr + d * stride_xd, mask=mask, other=0.0).to(tl.float32)
    w_u64 = tl.load(w_u64_ptr + d, mask=mask, other=0)
    w0 = ((w_u64 & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    w1 = (((w_u64 >> 16) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    w2 = (((w_u64 >> 32) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    w3 = (((w_u64 >> 48) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)

    if HAS_BIAS:
        acc = tl.load(b_ptr + d * stride_bd, mask=mask, other=0.0).to(tl.float32)
    else:
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    if HAS_STATE:
        s0 = tl.load(s_ptr + d * stride_sd + 0 * stride_sk, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_ptr + d * stride_sd + 1 * stride_sk, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_ptr + d * stride_sd + 2 * stride_sk, mask=mask, other=0.0).to(tl.float32)
        acc = acc + s0 * w0 + s1 * w1 + s2 * w2 + x0 * w3
    else:
        s1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        s2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc = acc + x0 * w3

    if HAS_SILU:
        acc = acc * tl.sigmoid(acc)

    tl.store(out_ptr + d * stride_od, acc, mask=mask)

    if RETURN_FINAL_STATE:
        tl.store(fs_ptr + d * stride_fsd + 0 * stride_fsk, s1, mask=mask)
        tl.store(fs_ptr + d * stride_fsd + 1 * stride_fsk, s2, mask=mask)
        tl.store(fs_ptr + d * stride_fsd + 2 * stride_fsk, x0, mask=mask)


@triton.jit
def _causal_conv1d_u64_2d_w4_kernel(
    x_u64_ptr,
    w_u64_ptr,
    b_ptr,
    s_ptr,
    out_u64_ptr,
    fs_ptr,
    D,
    stride_bd,
    stride_sd,
    stride_sk,
    stride_fsd,
    stride_fsk,
    HAS_BIAS: tl.constexpr,
    HAS_STATE: tl.constexpr,
    HAS_SILU: tl.constexpr,
    RETURN_FINAL_STATE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    Q_LEN: tl.constexpr,
):
    pid_d = tl.program_id(0).to(tl.int64)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    m_d = d < D

    w_u64 = tl.load(w_u64_ptr + d, mask=m_d, other=0)
    w0 = ((w_u64 & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)[:, None]
    w1 = (((w_u64 >> 16) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)[:, None]
    w2 = (((w_u64 >> 32) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)[:, None]
    w3 = (((w_u64 >> 48) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)[:, None]

    if HAS_BIAS:
        bias = tl.load(b_ptr + d * stride_bd, mask=m_d, other=0.0).to(tl.float32)[:, None]
    else:
        bias = 0.0

    if HAS_STATE:
        s0 = tl.load(s_ptr + d * stride_sd + 0 * stride_sk, mask=m_d, other=0.0).to(tl.float32)[:, None]
        s1 = tl.load(s_ptr + d * stride_sd + 1 * stride_sk, mask=m_d, other=0.0).to(tl.float32)[:, None]
        s2 = tl.load(s_ptr + d * stride_sd + 2 * stride_sk, mask=m_d, other=0.0).to(tl.float32)[:, None]
    else:
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0

    q = tl.arange(0, Q_LEN).to(tl.int64)
    offs = d[:, None] * Q_LEN + q[None, :]
    m_2d = m_d[:, None]

    cur = tl.load(x_u64_ptr + offs, mask=m_2d, other=0)
    prev = tl.load(x_u64_ptr + offs - 1, mask=m_2d & (q[None, :] > 0), other=0)

    p1 = tl.where(q[None, :] > 0, (((prev >> 16) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True), s0)
    p2 = tl.where(q[None, :] > 0, (((prev >> 32) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True), s1)
    p3 = tl.where(q[None, :] > 0, (((prev >> 48) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True), s2)

    c0 = ((cur & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    c1 = (((cur >> 16) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    c2 = (((cur >> 32) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    c3 = (((cur >> 48) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)

    y0 = bias + p1 * w0 + p2 * w1 + p3 * w2 + c0 * w3
    y1 = bias + p2 * w0 + p3 * w1 + c0 * w2 + c1 * w3
    y2 = bias + p3 * w0 + c0 * w1 + c1 * w2 + c2 * w3
    y3 = bias + c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3

    if HAS_SILU:
        y0 = y0 * tl.sigmoid(y0)
        y1 = y1 * tl.sigmoid(y1)
        y2 = y2 * tl.sigmoid(y2)
        y3 = y3 * tl.sigmoid(y3)

    packed = (
        y0.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
        | (y1.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64) << 16)
        | (y2.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64) << 32)
        | (y3.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64) << 48)
    )
    tl.store(out_u64_ptr + offs, packed, mask=m_2d)

    if RETURN_FINAL_STATE:
        last_u64 = tl.load(x_u64_ptr + d * Q_LEN + (Q_LEN - 1), mask=m_d, other=0)
        f0 = (((last_u64 >> 16) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        f1 = (((last_u64 >> 32) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        f2 = (((last_u64 >> 48) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        tl.store(fs_ptr + d * stride_fsd + 0 * stride_fsk, f0, mask=m_d)
        tl.store(fs_ptr + d * stride_fsd + 1 * stride_fsk, f1, mask=m_d)
        tl.store(fs_ptr + d * stride_fsd + 2 * stride_fsk, f2, mask=m_d)


@triton.jit
def _causal_conv1d_u64_flat_w4_kernel(
    x_u64_ptr,
    w_u64_ptr,
    b_ptr,
    s_ptr,
    out_u64_ptr,
    D,
    L,
    TOTAL_Q,
    stride_bd,
    stride_sd,
    stride_sk,
    HAS_BIAS: tl.constexpr,
    HAS_STATE: tl.constexpr,
    HAS_SILU: tl.constexpr,
    EVICT_STORE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    q_base = pid * BLOCK_Q
    L64 = L.to(tl.int64)
    D64 = D.to(tl.int64)

    f_first = q_base << 2
    d_first = f_first // L64
    t_first = f_first - d_first * L64

    # Fast path: entire block strictly inside a single row with t_first >= 3 and no tail
    if (q_base + BLOCK_Q <= TOTAL_Q) and (t_first >= 3) and (t_first + (BLOCK_Q << 2) <= L64):
        w_u64 = tl.load(w_u64_ptr + d_first)
        w0 = ((w_u64 & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        w1 = (((w_u64 >> 16) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        w2 = (((w_u64 >> 32) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        w3 = (((w_u64 >> 48) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        bias = tl.load(b_ptr + d_first * stride_bd).to(tl.float32) if HAS_BIAS else 0.0

        q = q_base + tl.arange(0, BLOCK_Q).to(tl.int64)
        cur = tl.load(x_u64_ptr + q)
        prev = tl.load(x_u64_ptr + q - 1)

        p1 = (((prev >> 16) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        p2 = (((prev >> 32) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        p3 = (((prev >> 48) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)

        c0 = ((cur & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        c1 = (((cur >> 16) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        c2 = (((cur >> 32) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        c3 = (((cur >> 48) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)

        y0 = bias + p1 * w0 + p2 * w1 + p3 * w2 + c0 * w3
        y1 = bias + p2 * w0 + p3 * w1 + c0 * w2 + c1 * w3
        y2 = bias + p3 * w0 + c0 * w1 + c1 * w2 + c2 * w3
        y3 = bias + c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3

        if HAS_SILU:
            y0 = y0 * tl.sigmoid(y0)
            y1 = y1 * tl.sigmoid(y1)
            y2 = y2 * tl.sigmoid(y2)
            y3 = y3 * tl.sigmoid(y3)

        packed = (
            y0.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
            | (y1.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64) << 16)
            | (y2.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64) << 32)
            | (y3.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64) << 48)
        )
        if EVICT_STORE:
            tl.store(out_u64_ptr + q, packed, eviction_policy="evict_first")
        else:
            tl.store(out_u64_ptr + q, packed)
    else:
        q = q_base + tl.arange(0, BLOCK_Q).to(tl.int64)
        m_q = q < TOTAL_Q

        cur = tl.load(x_u64_ptr + q, mask=m_q, other=0)
        prev = tl.load(x_u64_ptr + q - 1, mask=m_q & (q > 0), other=0)

        p1 = (((prev >> 16) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        p2 = (((prev >> 32) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        p3 = (((prev >> 48) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)

        c0 = ((cur & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        c1 = (((cur >> 16) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        c2 = (((cur >> 32) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        c3 = (((cur >> 48) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)

        f0 = q << 2
        d0 = f0 // L64
        t0 = f0 - d0 * L64
        d1 = d0 + 1

        w0_u64 = tl.load(w_u64_ptr + d0, mask=m_q, other=0)
        w0_0 = ((w0_u64 & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        w1_0 = (((w0_u64 >> 16) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        w2_0 = (((w0_u64 >> 32) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        w3_0 = (((w0_u64 >> 48) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        b_0 = tl.load(b_ptr + d0 * stride_bd, mask=m_q, other=0.0).to(tl.float32) if HAS_BIAS else 0.0

        cross = m_q & (t0 >= L64 - 3) & (d1 < D64)
        w1_u64 = tl.load(w_u64_ptr + d1, mask=cross, other=0)
        w0_1 = ((w1_u64 & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        w1_1 = (((w1_u64 >> 16) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        w2_1 = (((w1_u64 >> 32) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        w3_1 = (((w1_u64 >> 48) & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        b_1 = tl.load(b_ptr + d1 * stride_bd, mask=cross, other=0.0).to(tl.float32) if HAS_BIAS else 0.0

        if HAS_STATE:
            need_s0 = m_q & (t0 < 3)
            s0_0 = tl.load(s_ptr + d0 * stride_sd + 0 * stride_sk, mask=need_s0, other=0.0).to(tl.float32)
            s1_0 = tl.load(s_ptr + d0 * stride_sd + 1 * stride_sk, mask=need_s0, other=0.0).to(tl.float32)
            s2_0 = tl.load(s_ptr + d0 * stride_sd + 2 * stride_sk, mask=need_s0, other=0.0).to(tl.float32)

            s0_1 = tl.load(s_ptr + d1 * stride_sd + 0 * stride_sk, mask=cross, other=0.0).to(tl.float32)
            s1_1 = tl.load(s_ptr + d1 * stride_sd + 1 * stride_sk, mask=cross, other=0.0).to(tl.float32)
            s2_1 = tl.load(s_ptr + d1 * stride_sd + 2 * stride_sk, mask=cross, other=0.0).to(tl.float32)
        else:
            s0_0 = 0.0
            s1_0 = 0.0
            s2_0 = 0.0
            s0_1 = 0.0
            s1_1 = 0.0
            s2_1 = 0.0

        # Lane 0 (always row d0, t = t0)
        l0_a = tl.where(t0 >= 3, p1, tl.where(t0 == 2, s2_0, tl.where(t0 == 1, s1_0, s0_0)))
        l0_b = tl.where(t0 >= 2, p2, tl.where(t0 == 1, s2_0, s1_0))
        l0_c = tl.where(t0 >= 1, p3, s2_0)
        y0 = b_0 + l0_a * w0_0 + l0_b * w1_0 + l0_c * w2_0 + c0 * w3_0

        # Lane 1 (row d0 if t0 + 1 < L else row d1 at t = 0)
        in_d0_1 = (t0 + 1) < L64
        l1_a = tl.where(in_d0_1, tl.where(t0 >= 2, p2, tl.where(t0 == 1, s2_0, s1_0)), s0_1)
        l1_b = tl.where(in_d0_1, tl.where(t0 >= 1, p3, s2_0), s1_1)
        l1_c = tl.where(in_d0_1, c0, s2_1)
        y1 = (
            tl.where(in_d0_1, b_0, b_1)
            + l1_a * tl.where(in_d0_1, w0_0, w0_1)
            + l1_b * tl.where(in_d0_1, w1_0, w1_1)
            + l1_c * tl.where(in_d0_1, w2_0, w2_1)
            + c1 * tl.where(in_d0_1, w3_0, w3_1)
        )

        # Lane 2 (row d0 if t0 + 2 < L else row d1 at t_new in {0, 1})
        in_d0_2 = (t0 + 2) < L64
        tn2 = t0 + 2 - L64
        l2_a = tl.where(in_d0_2, tl.where(t0 >= 1, p3, s2_0), tl.where(tn2 == 0, s0_1, s1_1))
        l2_b = tl.where(in_d0_2, c0, tl.where(tn2 == 0, s1_1, s2_1))
        l2_c = tl.where(in_d0_2, c1, tl.where(tn2 == 0, s2_1, c1))
        y2 = (
            tl.where(in_d0_2, b_0, b_1)
            + l2_a * tl.where(in_d0_2, w0_0, w0_1)
            + l2_b * tl.where(in_d0_2, w1_0, w1_1)
            + l2_c * tl.where(in_d0_2, w2_0, w2_1)
            + c2 * tl.where(in_d0_2, w3_0, w3_1)
        )

        # Lane 3 (row d0 if t0 + 3 < L else row d1 at t_new in {0, 1, 2})
        in_d0_3 = (t0 + 3) < L64
        tn3 = t0 + 3 - L64
        l3_a = tl.where(in_d0_3, c0, tl.where(tn3 == 0, s0_1, tl.where(tn3 == 1, s1_1, s2_1)))
        l3_b = tl.where(in_d0_3, c1, tl.where(tn3 == 0, s1_1, tl.where(tn3 == 1, s2_1, c1)))
        l3_c = tl.where(in_d0_3, c2, tl.where(tn3 == 0, s2_1, c2))
        y3 = (
            tl.where(in_d0_3, b_0, b_1)
            + l3_a * tl.where(in_d0_3, w0_0, w0_1)
            + l3_b * tl.where(in_d0_3, w1_0, w1_1)
            + l3_c * tl.where(in_d0_3, w2_0, w2_1)
            + c3 * tl.where(in_d0_3, w3_0, w3_1)
        )

        if HAS_SILU:
            y0 = y0 * tl.sigmoid(y0)
            y1 = y1 * tl.sigmoid(y1)
            y2 = y2 * tl.sigmoid(y2)
            y3 = y3 * tl.sigmoid(y3)

        packed = (
            y0.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)
            | (y1.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64) << 16)
            | (y2.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64) << 32)
            | (y3.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64) << 48)
        )
        if EVICT_STORE:
            tl.store(out_u64_ptr + q, packed, mask=m_q, eviction_policy="evict_first")
        else:
            tl.store(out_u64_ptr + q, packed, mask=m_q)


@triton.jit
def _causal_conv1d_general_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    s_ptr,
    out_ptr,
    fs_ptr,
    D,
    L,
    W,
    S_LEN,
    stride_xd,
    stride_xl,
    stride_wd,
    stride_wk,
    stride_bd,
    stride_sd,
    stride_sk,
    stride_od,
    stride_ol,
    stride_fsd,
    stride_fsk,
    HAS_BIAS: tl.constexpr,
    HAS_STATE: tl.constexpr,
    HAS_SILU: tl.constexpr,
    RETURN_FINAL_STATE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    d = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    mask = t < L

    if HAS_BIAS:
        acc = tl.full((BLOCK_T,), tl.load(b_ptr + d * stride_bd).to(tl.float32), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_T,), dtype=tl.float32)

    state_offset = S_LEN - (W - 1)
    for k in range(W):
        wk = tl.load(w_ptr + d * stride_wd + k * stride_wk).to(tl.float32)
        idx = t - (W - 1 - k)
        in_x = mask & (idx >= 0)
        vx = tl.load(x_ptr + d * stride_xd + idx * stride_xl, mask=in_x, other=0.0).to(tl.float32)
        if HAS_STATE:
            s_idx = state_offset + (W - 1) + idx
            in_s = mask & (idx < 0) & (s_idx >= 0) & (s_idx < S_LEN)
            vs = tl.load(s_ptr + d * stride_sd + s_idx * stride_sk, mask=in_s, other=0.0).to(tl.float32)
            v = tl.where(idx >= 0, vx, vs)
        else:
            v = vx
        acc = acc + v * wk

    if HAS_SILU:
        acc = acc * tl.sigmoid(acc)

    tl.store(out_ptr + d * stride_od + t * stride_ol, acc, mask=mask)

    if RETURN_FINAL_STATE and pid_t == 0:
        for k in range(W - 1):
            src_t = L - (W - 1) + k
            if src_t >= 0:
                fv = tl.load(x_ptr + d * stride_xd + src_t * stride_xl).to(tl.float32)
            elif HAS_STATE:
                s_idx = state_offset + (W - 1) + src_t
                if (s_idx >= 0) and (s_idx < S_LEN):
                    fv = tl.load(s_ptr + d * stride_sd + s_idx * stride_sk).to(tl.float32)
                else:
                    fv = 0.0
            else:
                fv = 0.0
            tl.store(fs_ptr + d * stride_fsd + k * stride_fsk, fv)


class Model(nn.Module):
    def __init__(self, activation: str | None = "silu") -> None:
        super().__init__()
        if activation not in (None, "silu", "swish"):
            raise ValueError(f"unsupported activation: {activation}")
        self.activation = activation

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        return_final_states: bool = False,
    ):
        if self.activation not in (None, "silu", "swish"):
            raise ValueError(f"unsupported activation: {self.activation}")
        has_silu = self.activation in ("silu", "swish")

        if x.ndim == 3:
            if x.shape[0] != 1:
                raise ValueError(f"unsupported batch size: {x.shape[0]}")
            x_2d = x[0]
            squeeze_batch = False
        else:
            x_2d = x
            squeeze_batch = True

        D, L = x_2d.shape
        W = weight.shape[1]
        out = torch.empty_like(x_2d)

        has_bias = bias is not None
        b_ptr = bias if has_bias else x_2d
        stride_bd = bias.stride(0) if has_bias else 0

        has_state = initial_state is not None and W > 1
        if has_state:
            s_2d = initial_state[0] if initial_state.ndim == 3 else initial_state
            s_len = s_2d.shape[1]
            s_base = s_2d[:, -(W - 1):] if s_len >= (W - 1) else s_2d
            s_ptr_fast = s_base
            stride_sd_fast = s_base.stride(0)
            stride_sk_fast = s_base.stride(1)
            s_ptr_gen = s_2d
            stride_sd_gen = s_2d.stride(0)
            stride_sk_gen = s_2d.stride(1)
        else:
            s_len = 0
            s_ptr_fast = x_2d
            stride_sd_fast = 0
            stride_sk_fast = 0
            s_ptr_gen = x_2d
            stride_sd_gen = 0
            stride_sk_gen = 0

        if return_final_states:
            fs = torch.empty((1, D, max(W - 1, 0)), dtype=x_2d.dtype, device=x_2d.device)
            fs_2d = fs[0]
            stride_fsd = fs_2d.stride(0) if W > 1 else 0
            stride_fsk = fs_2d.stride(1) if W > 1 else 0
        else:
            fs = None
            fs_2d = x_2d
            stride_fsd = 0
            stride_fsk = 0

        w_u64_ok = (
            W == 4
            and weight.dtype == torch.bfloat16
            and weight.stride(1) == 1
            and weight.stride(0) == 4
            and (weight.data_ptr() % 8 == 0)
        )
        x_u64_ok = (
            w_u64_ok
            and x_2d.dtype == torch.bfloat16
            and x_2d.stride(1) == 1
            and x_2d.stride(0) == L
            and out.stride(1) == 1
            and out.stride(0) == L
            and (x_2d.data_ptr() % 8 == 0)
            and (out.data_ptr() % 8 == 0)
            and (not has_state or s_len >= 3)
        )

        if L == 1 and w_u64_ok and (not has_state or s_len >= 3):
            w_u64 = weight.reshape(-1).view(torch.uint64)
            if D <= 4096:
                bd, nw = BLOCK_D_L1_S, NW_L1_S
            else:
                bd, nw = BLOCK_D_L1_L, NW_L1_L
            grid = (triton.cdiv(D, bd),)
            _causal_conv1d_l1_w4_u64w_kernel[grid](
                x_2d,
                w_u64,
                b_ptr,
                s_ptr_fast,
                out,
                fs_2d,
                D,
                x_2d.stride(0),
                stride_bd,
                stride_sd_fast,
                stride_sk_fast,
                out.stride(0),
                stride_fsd,
                stride_fsk,
                HAS_BIAS=has_bias,
                HAS_STATE=has_state,
                HAS_SILU=has_silu,
                RETURN_FINAL_STATE=return_final_states,
                BLOCK_D=bd,
                num_warps=nw,
            )
        elif x_u64_ok and L in (128, 256, 1024):
            w_u64 = weight.reshape(-1).view(torch.uint64)
            x_u64 = x_2d.reshape(-1).view(torch.uint64)
            out_u64 = out.reshape(-1).view(torch.uint64)
            q_len = L // 4
            if L == 128:
                bd, nw = BLOCK_D_128, NW_128
            elif L == 256:
                bd, nw = BLOCK_D_256, NW_256
            else:
                bd, nw = BLOCK_D_1024, NW_1024
            grid = (triton.cdiv(D, bd),)
            _causal_conv1d_u64_2d_w4_kernel[grid](
                x_u64,
                w_u64,
                b_ptr,
                s_ptr_fast,
                out_u64,
                fs_2d,
                D,
                stride_bd,
                stride_sd_fast,
                stride_sk_fast,
                stride_fsd,
                stride_fsk,
                HAS_BIAS=has_bias,
                HAS_STATE=has_state,
                HAS_SILU=has_silu,
                RETURN_FINAL_STATE=return_final_states,
                BLOCK_D=bd,
                Q_LEN=q_len,
                num_warps=nw,
            )
        elif x_u64_ok and L >= 16 and ((D * L) % 4 == 0) and (not return_final_states):
            w_u64 = weight.reshape(-1).view(torch.uint64)
            total_q = (D * L) // 4
            x_u64 = x_2d.reshape(-1).view(torch.uint64)
            out_u64 = out.reshape(-1).view(torch.uint64)
            if L <= 1024:
                bq, nw = BLOCK_Q_FLAT_MED, NW_FLAT_MED
            else:
                bq, nw = BLOCK_Q_FLAT_LARGE, NW_FLAT_LARGE
            evict_store = (D * L * 4) > (48 * 1024 * 1024)
            grid = (triton.cdiv(total_q, bq),)
            _causal_conv1d_u64_flat_w4_kernel[grid](
                x_u64,
                w_u64,
                b_ptr,
                s_ptr_fast,
                out_u64,
                D,
                L,
                total_q,
                stride_bd,
                stride_sd_fast,
                stride_sk_fast,
                HAS_BIAS=has_bias,
                HAS_STATE=has_state,
                HAS_SILU=has_silu,
                EVICT_STORE=evict_store,
                BLOCK_Q=bq,
                num_warps=nw,
            )
        else:
            block_t = 256
            grid = (D, triton.cdiv(L, block_t))
            _causal_conv1d_general_kernel[grid](
                x_2d,
                weight,
                b_ptr,
                s_ptr_gen,
                out,
                fs_2d,
                D,
                L,
                W,
                s_len,
                x_2d.stride(0),
                x_2d.stride(1),
                weight.stride(0),
                weight.stride(1),
                stride_bd,
                stride_sd_gen,
                stride_sk_gen,
                out.stride(0),
                out.stride(1),
                stride_fsd,
                stride_fsk,
                HAS_BIAS=has_bias,
                HAS_STATE=has_state,
                HAS_SILU=has_silu,
                RETURN_FINAL_STATE=return_final_states,
                BLOCK_T=block_t,
                num_warps=4,
            )

        res = out if squeeze_batch else out.unsqueeze(0)
        if return_final_states:
            return res, fs
        return res
