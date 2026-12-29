import torch
import torch.nn as nn
import triton
import triton.language as tl

DECODE_BLOCK_D = 64
DECODE_WARPS = 4
LARGE_BLOCK_L = 1024
LARGE_WARPS = 4
LARGE_STAGES = 1


@triton.jit
def _causal_conv1d_decode_w4_contig_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    s_ptr,
    out_ptr,
    D,
    HAS_BIAS: tl.constexpr,
    HAS_STATE: tl.constexpr,
    HAS_SILU: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    d = pid * BLOCK_D + tl.arange(0, BLOCK_D)
    if EVEN_D:
        x0 = tl.load(x_ptr + d).to(tl.float32)
        w_base = w_ptr + d * 4
        w0 = tl.load(w_base).to(tl.float32)
        w1 = tl.load(w_base + 1).to(tl.float32)
        w2 = tl.load(w_base + 2).to(tl.float32)
        w3 = tl.load(w_base + 3).to(tl.float32)
        acc = w3 * x0
        if HAS_STATE:
            s_base = s_ptr + d * 3
            s0 = tl.load(s_base).to(tl.float32)
            s1 = tl.load(s_base + 1).to(tl.float32)
            s2 = tl.load(s_base + 2).to(tl.float32)
            acc += w0 * s0 + w1 * s1 + w2 * s2
        if HAS_BIAS:
            b = tl.load(b_ptr + d).to(tl.float32)
            acc += b
        if HAS_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + d, acc.to(out_ptr.dtype.element_ty))
    else:
        mask = d < D
        x0 = tl.load(x_ptr + d, mask=mask, other=0.0).to(tl.float32)
        w_base = w_ptr + d * 4
        w0 = tl.load(w_base, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3, mask=mask, other=0.0).to(tl.float32)
        acc = w3 * x0
        if HAS_STATE:
            s_base = s_ptr + d * 3
            s0 = tl.load(s_base, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(s_base + 1, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(s_base + 2, mask=mask, other=0.0).to(tl.float32)
            acc += w0 * s0 + w1 * s1 + w2 * s2
        if HAS_BIAS:
            b = tl.load(b_ptr + d, mask=mask, other=0.0).to(tl.float32)
            acc += b
        if HAS_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + d, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _causal_conv1d_2d_w4_aligned_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    s_ptr,
    out_ptr,
    D,
    L,
    HAS_BIAS: tl.constexpr,
    HAS_STATE: tl.constexpr,
    HAS_SILU: tl.constexpr,
    EVEN_D: tl.constexpr,
    EVEN_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_l = tl.program_id(0)
    pid_d = tl.program_id(1)

    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d64 = d.to(tl.int64)
    L_al = tl.multiple_of(L, 8)

    t_start = pid_l * BLOCK_L
    t = t_start + tl.arange(0, BLOCK_L)

    w_base = w_ptr + d64 * 4
    if EVEN_D:
        w0 = tl.load(w_base).to(tl.float32)[:, None]
        w1 = tl.load(w_base + 1).to(tl.float32)[:, None]
        w2 = tl.load(w_base + 2).to(tl.float32)[:, None]
        w3 = tl.load(w_base + 3).to(tl.float32)[:, None]
        b = tl.load(b_ptr + d64).to(tl.float32)[:, None] if HAS_BIAS else 0.0
    else:
        d_mask = d < D
        w0 = tl.load(w_base, mask=d_mask, other=0.0).to(tl.float32)[:, None]
        w1 = tl.load(w_base + 1, mask=d_mask, other=0.0).to(tl.float32)[:, None]
        w2 = tl.load(w_base + 2, mask=d_mask, other=0.0).to(tl.float32)[:, None]
        w3 = tl.load(w_base + 3, mask=d_mask, other=0.0).to(tl.float32)[:, None]
        b = tl.load(b_ptr + d64, mask=d_mask, other=0.0).to(tl.float32)[:, None] if HAS_BIAS else 0.0

    row_offs = d64[:, None] * L_al + t[None, :]

    if EVEN_D and EVEN_L:
        if pid_l == 0:
            x3 = tl.load(x_ptr + row_offs).to(tl.float32)
            x2 = tl.load(x_ptr + row_offs - 1, mask=t[None, :] >= 1, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + row_offs - 2, mask=t[None, :] >= 2, other=0.0).to(tl.float32)
            x0 = tl.load(x_ptr + row_offs - 3, mask=t[None, :] >= 3, other=0.0).to(tl.float32)
            if HAS_STATE:
                s_base = s_ptr + d64 * 3
                s0 = tl.load(s_base).to(tl.float32)[:, None]
                s1 = tl.load(s_base + 1).to(tl.float32)[:, None]
                s2 = tl.load(s_base + 2).to(tl.float32)[:, None]
                t_row = t[None, :]
                x0 = tl.where(t_row == 0, s0, tl.where(t_row == 1, s1, tl.where(t_row == 2, s2, x0)))
                x1 = tl.where(t_row == 0, s1, tl.where(t_row == 1, s2, x1))
                x2 = tl.where(t_row == 0, s2, x2)
            acc = b + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
        else:
            x3 = tl.load(x_ptr + row_offs).to(tl.float32)
            x2 = tl.load(x_ptr + row_offs - 1).to(tl.float32)
            x1 = tl.load(x_ptr + row_offs - 2).to(tl.float32)
            x0 = tl.load(x_ptr + row_offs - 3).to(tl.float32)
            acc = b + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
        if HAS_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + row_offs, acc.to(out_ptr.dtype.element_ty))
    else:
        d_mask = d < D
        l_mask = t < L
        m2d = d_mask[:, None] & l_mask[None, :]
        if pid_l == 0:
            x3 = tl.load(x_ptr + row_offs, mask=m2d, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + row_offs - 1, mask=m2d & (t[None, :] >= 1), other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + row_offs - 2, mask=m2d & (t[None, :] >= 2), other=0.0).to(tl.float32)
            x0 = tl.load(x_ptr + row_offs - 3, mask=m2d & (t[None, :] >= 3), other=0.0).to(tl.float32)
            if HAS_STATE:
                s_base = s_ptr + d64 * 3
                s0 = tl.load(s_base, mask=d_mask, other=0.0).to(tl.float32)[:, None]
                s1 = tl.load(s_base + 1, mask=d_mask, other=0.0).to(tl.float32)[:, None]
                s2 = tl.load(s_base + 2, mask=d_mask, other=0.0).to(tl.float32)[:, None]
                t_row = t[None, :]
                x0 = tl.where(t_row == 0, s0, tl.where(t_row == 1, s1, tl.where(t_row == 2, s2, x0)))
                x1 = tl.where(t_row == 0, s1, tl.where(t_row == 1, s2, x1))
                x2 = tl.where(t_row == 0, s2, x2)
            acc = b + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
        else:
            x3 = tl.load(x_ptr + row_offs, mask=m2d, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + row_offs - 1, mask=m2d, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + row_offs - 2, mask=m2d, other=0.0).to(tl.float32)
            x0 = tl.load(x_ptr + row_offs - 3, mask=m2d, other=0.0).to(tl.float32)
            acc = b + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
        if HAS_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + row_offs, acc.to(out_ptr.dtype.element_ty), mask=m2d)


@triton.jit
def _causal_conv1d_med_tail8_w4_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    s_ptr,
    out_ptr,
    L,
    HAS_BIAS: tl.constexpr,
    HAS_STATE: tl.constexpr,
    HAS_SILU: tl.constexpr,
    SMALL_TAIL: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_d = tl.program_id(0).to(tl.int64)

    w_base = w_ptr + pid_d * 4
    w0 = tl.load(w_base).to(tl.float32)
    w1 = tl.load(w_base + 1).to(tl.float32)
    w2 = tl.load(w_base + 2).to(tl.float32)
    w3 = tl.load(w_base + 3).to(tl.float32)

    b = tl.load(b_ptr + pid_d).to(tl.float32) if HAS_BIAS else 0.0

    row_start = pid_d * L
    rem = row_start & 7
    aligned_row_start = tl.multiple_of(row_start - rem, 8)
    total_aligned = L + rem

    offs = tl.arange(0, BLOCK_L)

    # Tile 0
    t = offs - rem
    m = (t >= 0) & (t < L)
    x3 = tl.load(x_ptr + aligned_row_start + offs, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + aligned_row_start + offs - 1, mask=(t >= 1) & (t < L), other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + aligned_row_start + offs - 2, mask=(t >= 2) & (t < L), other=0.0).to(tl.float32)
    x0 = tl.load(x_ptr + aligned_row_start + offs - 3, mask=(t >= 3) & (t < L), other=0.0).to(tl.float32)

    if HAS_STATE:
        s_row = s_ptr + pid_d * 3
        s0 = tl.load(s_row).to(tl.float32)
        s1 = tl.load(s_row + 1).to(tl.float32)
        s2 = tl.load(s_row + 2).to(tl.float32)
        x0 = tl.where(t == 0, s0, tl.where(t == 1, s1, tl.where(t == 2, s2, x0)))
        x1 = tl.where(t == 0, s1, tl.where(t == 1, s2, x1))
        x2 = tl.where(t == 0, s2, x2)

    acc = b + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
    if HAS_SILU:
        acc = acc * tl.sigmoid(acc)
    tl.store(out_ptr + aligned_row_start + offs, acc.to(out_ptr.dtype.element_ty), mask=m)

    if SMALL_TAIL:
        # Tail is guaranteed <= 16 elements (e.g. L=514 with BLOCK_L=512 -> 2..9 elements)
        base = tl.multiple_of(aligned_row_start + BLOCK_L, 8)
        t_offs = tl.arange(0, 16)
        t_tail = (BLOCK_L - rem) + t_offs
        m_tail = t_tail < L
        v3 = tl.load(x_ptr + base + t_offs, mask=m_tail, other=0.0).to(tl.float32)
        v2 = tl.load(x_ptr + base + t_offs - 1, mask=m_tail, other=0.0).to(tl.float32)
        v1 = tl.load(x_ptr + base + t_offs - 2, mask=m_tail, other=0.0).to(tl.float32)
        v0 = tl.load(x_ptr + base + t_offs - 3, mask=m_tail, other=0.0).to(tl.float32)
        acc_t = b + w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
        if HAS_SILU:
            acc_t = acc_t * tl.sigmoid(acc_t)
        tl.store(out_ptr + base + t_offs, acc_t.to(out_ptr.dtype.element_ty), mask=m_tail)
    else:
        t_start = BLOCK_L
        while t_start + BLOCK_L <= total_aligned:
            base = tl.multiple_of(aligned_row_start + t_start, 8)
            v3 = tl.load(x_ptr + base + offs).to(tl.float32)
            v2 = tl.load(x_ptr + base + offs - 1).to(tl.float32)
            v1 = tl.load(x_ptr + base + offs - 2).to(tl.float32)
            v0 = tl.load(x_ptr + base + offs - 3).to(tl.float32)
            acc = b + w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
            if HAS_SILU:
                acc = acc * tl.sigmoid(acc)
            tl.store(out_ptr + base + offs, acc.to(out_ptr.dtype.element_ty))
            t_start += BLOCK_L

        if t_start < total_aligned:
            base = tl.multiple_of(aligned_row_start + t_start, 8)
            t_tail = (t_start - rem) + offs
            m_tail = t_tail < L
            v3 = tl.load(x_ptr + base + offs, mask=m_tail, other=0.0).to(tl.float32)
            v2 = tl.load(x_ptr + base + offs - 1, mask=m_tail, other=0.0).to(tl.float32)
            v1 = tl.load(x_ptr + base + offs - 2, mask=m_tail, other=0.0).to(tl.float32)
            v0 = tl.load(x_ptr + base + offs - 3, mask=m_tail, other=0.0).to(tl.float32)
            acc = b + w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
            if HAS_SILU:
                acc = acc * tl.sigmoid(acc)
            tl.store(out_ptr + base + offs, acc.to(out_ptr.dtype.element_ty), mask=m_tail)


@triton.jit
def _causal_conv1d_2dgrid_aligned_w4_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    s_ptr,
    out_ptr,
    L,
    HAS_BIAS: tl.constexpr,
    HAS_STATE: tl.constexpr,
    HAS_SILU: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_l = tl.program_id(0)
    pid_d = tl.program_id(1).to(tl.int64)

    row_start = pid_d * L
    rem = row_start & 7
    aligned_row_start = tl.multiple_of(row_start - rem, 8)
    total_aligned = L + rem

    t_start = pid_l * BLOCK_L
    if t_start >= total_aligned:
        return

    w_base = w_ptr + pid_d * 4
    w0 = tl.load(w_base).to(tl.float32)
    w1 = tl.load(w_base + 1).to(tl.float32)
    w2 = tl.load(w_base + 2).to(tl.float32)
    w3 = tl.load(w_base + 3).to(tl.float32)
    b = tl.load(b_ptr + pid_d).to(tl.float32) if HAS_BIAS else 0.0

    offs = tl.arange(0, BLOCK_L)
    base = tl.multiple_of(aligned_row_start + t_start, 8)

    if pid_l == 0:
        t = offs - rem
        m = (t >= 0) & (t < L)
        acc = b + w3 * tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        if HAS_STATE:
            s_row = s_ptr + pid_d * 3
            s2 = tl.load(s_row + 2).to(tl.float32)
            v2 = tl.load(x_ptr + base + offs - 1, mask=(t >= 1) & (t < L), other=0.0).to(tl.float32)
            acc += w2 * tl.where(t == 0, s2, v2)
            s1 = tl.load(s_row + 1).to(tl.float32)
            v1 = tl.load(x_ptr + base + offs - 2, mask=(t >= 2) & (t < L), other=0.0).to(tl.float32)
            acc += w1 * tl.where(t == 0, s1, tl.where(t == 1, s2, v1))
            s0 = tl.load(s_row).to(tl.float32)
            v0 = tl.load(x_ptr + base + offs - 3, mask=(t >= 3) & (t < L), other=0.0).to(tl.float32)
            acc += w0 * tl.where(t == 0, s0, tl.where(t == 1, s1, tl.where(t == 2, s2, v0)))
        else:
            acc += w2 * tl.load(x_ptr + base + offs - 1, mask=(t >= 1) & (t < L), other=0.0).to(tl.float32)
            acc += w1 * tl.load(x_ptr + base + offs - 2, mask=(t >= 2) & (t < L), other=0.0).to(tl.float32)
            acc += w0 * tl.load(x_ptr + base + offs - 3, mask=(t >= 3) & (t < L), other=0.0).to(tl.float32)
        if HAS_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + base + offs, acc.to(out_ptr.dtype.element_ty), mask=m, eviction_policy="evict_first")
    elif t_start + BLOCK_L <= total_aligned:
        acc = b + w3 * tl.load(x_ptr + base + offs).to(tl.float32)
        acc += w2 * tl.load(x_ptr + base + offs - 1).to(tl.float32)
        acc += w1 * tl.load(x_ptr + base + offs - 2).to(tl.float32)
        acc += w0 * tl.load(x_ptr + base + offs - 3, eviction_policy="evict_first").to(tl.float32)
        if HAS_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + base + offs, acc.to(out_ptr.dtype.element_ty), eviction_policy="evict_first")
    else:
        t_tail = (t_start - rem) + offs
        m_tail = t_tail < L
        acc = b + w3 * tl.load(x_ptr + base + offs, mask=m_tail, other=0.0).to(tl.float32)
        acc += w2 * tl.load(x_ptr + base + offs - 1, mask=m_tail, other=0.0).to(tl.float32)
        acc += w1 * tl.load(x_ptr + base + offs - 2, mask=m_tail, other=0.0).to(tl.float32)
        acc += w0 * tl.load(x_ptr + base + offs - 3, mask=m_tail, other=0.0).to(tl.float32)
        if HAS_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + base + offs, acc.to(out_ptr.dtype.element_ty), mask=m_tail, eviction_policy="evict_first")


@triton.jit
def _causal_conv1d_general_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    s_ptr,
    out_ptr,
    L,
    W,
    stride_xd,
    stride_xl,
    stride_wd,
    stride_ww,
    stride_bd,
    stride_sd,
    stride_sl,
    stride_od,
    stride_ol,
    HAS_BIAS: tl.constexpr,
    HAS_STATE: tl.constexpr,
    HAS_SILU: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_d = tl.program_id(0).to(tl.int64)
    b = tl.load(b_ptr + pid_d * stride_bd).to(tl.float32) if HAS_BIAS else 0.0
    x_row = x_ptr + pid_d * stride_xd
    w_row = w_ptr + pid_d * stride_wd
    s_row = s_ptr + pid_d * stride_sd
    out_row = out_ptr + pid_d * stride_od
    offs = tl.arange(0, BLOCK_L)

    for t_start in range(0, L, BLOCK_L):
        t = t_start + offs
        m = t < L
        acc = tl.full([BLOCK_L], b, dtype=tl.float32)
        for k in range(0, W):
            wk = tl.load(w_row + k * stride_ww).to(tl.float32)
            idx = t + k - (W - 1)
            in_x = (idx >= 0) & m
            val = tl.load(x_row + idx.to(tl.int64) * stride_xl, mask=in_x, other=0.0).to(tl.float32)
            if HAS_STATE:
                s_idx = t + k
                in_s = (idx < 0) & m
                s_val = tl.load(s_row + s_idx.to(tl.int64) * stride_sl, mask=in_s, other=0.0).to(tl.float32)
                val = tl.where(idx < 0, s_val, val)
            acc += wk * val
        if HAS_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_row + t.to(tl.int64) * stride_ol, acc.to(out_ptr.dtype.element_ty), mask=m)


class Model(nn.Module):

    def __init__(self, activation: str | None = "silu") -> None:
        super().__init__()
        self.activation = activation

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.activation in ("silu", "swish"):
            has_silu = True
        elif self.activation is None:
            has_silu = False
        else:
            raise ValueError(f"unsupported activation: {self.activation}")

        D, L = x.shape
        W = weight.shape[1]
        out = torch.empty_like(x)
        if D == 0 or L == 0:
            return out

        has_bias = bias is not None
        has_state = initial_state is not None and W > 1

        if has_state:
            state_len = initial_state.shape[-1]
            state_slice = initial_state[:, :, state_len - (W - 1) :]
            s_ptr = state_slice
            stride_sd = state_slice.stride(1)
            stride_sl = state_slice.stride(2)
            s_contig = (stride_sl == 1) and (stride_sd == W - 1)
        else:
            s_ptr = x
            stride_sd = 0
            stride_sl = 0
            s_contig = True

        b_ptr = bias if has_bias else x
        stride_bd = bias.stride(0) if has_bias else 0
        b_contig = (not has_bias) or (stride_bd == 1)

        is_contig = (
            x.is_contiguous()
            and out.is_contiguous()
            and weight.is_contiguous()
            and b_contig
            and s_contig
        )

        if W == 4 and L == 1 and is_contig:
            BLOCK_D = DECODE_BLOCK_D
            grid = (triton.cdiv(D, BLOCK_D),)
            _causal_conv1d_decode_w4_contig_kernel[grid](
                x,
                weight,
                b_ptr,
                s_ptr,
                out,
                D,
                HAS_BIAS=has_bias,
                HAS_STATE=has_state,
                HAS_SILU=has_silu,
                EVEN_D=(D % BLOCK_D == 0),
                BLOCK_D=BLOCK_D,
                num_warps=DECODE_WARPS,
            )
            return out

        if W == 4 and is_contig and L <= 1024 and (L % 8 == 0):
            if L <= 128:
                BLOCK_D, BLOCK_L, num_warps = 4, 128, 2
            elif L <= 256:
                BLOCK_D, BLOCK_L, num_warps = 4, 256, 4
            else:
                BLOCK_D, BLOCK_L, num_warps = 2, 512, 4
            grid = (triton.cdiv(L, BLOCK_L), triton.cdiv(D, BLOCK_D))
            _causal_conv1d_2d_w4_aligned_kernel[grid](
                x,
                weight,
                b_ptr,
                s_ptr,
                out,
                D,
                L,
                HAS_BIAS=has_bias,
                HAS_STATE=has_state,
                HAS_SILU=has_silu,
                EVEN_D=(D % BLOCK_D == 0),
                EVEN_L=(L % BLOCK_L == 0),
                BLOCK_D=BLOCK_D,
                BLOCK_L=BLOCK_L,
                num_warps=num_warps,
            )
            return out

        if W == 4 and is_contig and L <= 1024:
            BLOCK_L = 512
            small_tail = (L > BLOCK_L) and (L + 7 <= BLOCK_L + 16)
            grid = (D,)
            _causal_conv1d_med_tail8_w4_kernel[grid](
                x,
                weight,
                b_ptr,
                s_ptr,
                out,
                L,
                HAS_BIAS=has_bias,
                HAS_STATE=has_state,
                HAS_SILU=has_silu,
                SMALL_TAIL=small_tail,
                BLOCK_L=BLOCK_L,
                num_warps=2,
                num_stages=1,
            )
            return out

        if W == 4 and is_contig:
            BLOCK_L = LARGE_BLOCK_L
            grid = (triton.cdiv(L + 7, BLOCK_L), D)
            _causal_conv1d_2dgrid_aligned_w4_kernel[grid](
                x,
                weight,
                b_ptr,
                s_ptr,
                out,
                L,
                HAS_BIAS=has_bias,
                HAS_STATE=has_state,
                HAS_SILU=has_silu,
                BLOCK_L=BLOCK_L,
                num_warps=LARGE_WARPS,
                num_stages=LARGE_STAGES,
            )
            return out

        BLOCK_L = 256
        grid = (D,)
        _causal_conv1d_general_kernel[grid](
            x,
            weight,
            b_ptr,
            s_ptr,
            out,
            L,
            W,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            weight.stride(1),
            stride_bd,
            stride_sd,
            stride_sl,
            out.stride(0),
            out.stride(1),
            HAS_BIAS=has_bias,
            HAS_STATE=has_state,
            HAS_SILU=has_silu,
            BLOCK_L=BLOCK_L,
            num_warps=4,
        )
        return out
