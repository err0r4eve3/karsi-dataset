# Causal depthwise conv1d + optional activation fused into one Triton kernel.
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _causal_conv1d_kernel(
    x_ptr, w_ptr, b_ptr, s_ptr, out_ptr,
    L, state_len,
    WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_t = tl.program_id(0)
    c = tl.program_id(1)
    t0 = pid_t * BLOCK_T
    offs = t0 + tl.arange(0, BLOCK_T)
    tmask = offs < L

    w_base = w_ptr + c * WIDTH
    x_base = x_ptr + c * L
    o_base = out_ptr + c * L
    w_ty = w_ptr.dtype.element_ty

    acc = tl.zeros([BLOCK_T], dtype=tl.float32)

    if WIDTH == 1:
        v = tl.load(x_base + offs, mask=tmask, other=0.0)
        w = tl.load(w_base).to(tl.float32)
        acc += w * v.to(w_ty).to(tl.float32)
    else:
        if t0 < WIDTH - 1:
            s_base = s_ptr + c * state_len + (state_len - (WIDTH - 1))
            for k in tl.static_range(WIDTH):
                p = offs + k
                in_state = p < (WIDTH - 1)
                v_s = tl.load(s_base + p, mask=in_state & tmask, other=0.0)
                v_x = tl.load(x_base + (p - (WIDTH - 1)),
                              mask=(~in_state) & tmask, other=0.0)
                v = tl.where(in_state, v_s, v_x)
                w = tl.load(w_base + k).to(tl.float32)
                acc += w * v.to(w_ty).to(tl.float32)
        else:
            for k in tl.static_range(WIDTH):
                v = tl.load(x_base + (offs + k - (WIDTH - 1)), mask=tmask, other=0.0)
                w = tl.load(w_base + k).to(tl.float32)
                acc += w * v.to(w_ty).to(tl.float32)

    if HAS_BIAS:
        acc += tl.load(b_ptr + c).to(tl.float32)
    if APPLY_SILU:
        acc = acc / (1.0 + tl.exp(-acc))
    tl.store(o_base + offs, acc.to(out_ptr.dtype.element_ty), mask=tmask)


@triton.jit
def _causal_conv1d_2d_kernel(
    x_ptr, w_ptr, b_ptr, s_ptr, out_ptr,
    C, L, state_len,
    WIDTH: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = offs_c < C
    tmask = offs_t < L
    mask2 = cmask[:, None] & tmask[None, :]

    x_ptrs = x_ptr + offs_c[:, None] * L + offs_t[None, :]
    out_ptrs = out_ptr + offs_c[:, None] * L + offs_t[None, :]
    w_base = w_ptr + offs_c * WIDTH
    w_ty = w_ptr.dtype.element_ty

    acc = tl.zeros([BLOCK_C, BLOCK_T], dtype=tl.float32)

    if WIDTH == 1:
        v = tl.load(x_ptrs, mask=mask2, other=0.0)
        w = tl.load(w_base, mask=cmask, other=0.0).to(tl.float32)
        acc += w[:, None] * v.to(w_ty).to(tl.float32)
    else:
        if pid_t * BLOCK_T >= WIDTH - 1:
            for k in tl.static_range(WIDTH):
                v = tl.load(x_ptrs + (k - (WIDTH - 1)), mask=mask2, other=0.0)
                w = tl.load(w_base + k, mask=cmask, other=0.0).to(tl.float32)
                acc += w[:, None] * v.to(w_ty).to(tl.float32)
        else:
            s_base = s_ptr + offs_c * state_len + (state_len - (WIDTH - 1))
            for k in tl.static_range(WIDTH):
                p = offs_t[None, :] + k
                in_state = p < (WIDTH - 1)
                v_s = tl.load(s_base[:, None] + p,
                              mask=cmask[:, None] & in_state & tmask[None, :],
                              other=0.0)
                v_x = tl.load(x_ptrs + (k - (WIDTH - 1)),
                              mask=cmask[:, None] & (~in_state) & tmask[None, :],
                              other=0.0)
                v = tl.where(in_state, v_s, v_x)
                w = tl.load(w_base + k, mask=cmask, other=0.0).to(tl.float32)
                acc += w[:, None] * v.to(w_ty).to(tl.float32)

    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_c, mask=cmask, other=0.0).to(tl.float32)[:, None]
    if APPLY_SILU:
        acc = acc / (1.0 + tl.exp(-acc))
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask2)


@triton.jit
def _causal_conv1d_channel_kernel(
    x_ptr, w_ptr, b_ptr, s_ptr, out_ptr,
    C, L, state_len,
    WIDTH: tl.constexpr,
    BLOCK_C: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_c = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = offs_c < C

    w_base = w_ptr + offs_c * WIDTH
    x_base = x_ptr + offs_c * L
    s_base = s_ptr + offs_c * state_len + (state_len - (WIDTH - 1))
    o_base = out_ptr + offs_c * L
    w_ty = w_ptr.dtype.element_ty

    for t in range(0, L):
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for k in tl.static_range(WIDTH):
            p = t + k
            if p < WIDTH - 1:
                v = tl.load(s_base + p, mask=cmask, other=0.0)
            else:
                v = tl.load(x_base + (p - (WIDTH - 1)), mask=cmask, other=0.0)
            w = tl.load(w_base + k, mask=cmask, other=0.0).to(tl.float32)
            acc += w * v.to(w_ty).to(tl.float32)
        if HAS_BIAS:
            acc += tl.load(b_ptr + offs_c, mask=cmask, other=0.0).to(tl.float32)
        if APPLY_SILU:
            acc = acc / (1.0 + tl.exp(-acc))
        tl.store(o_base + t, acc.to(out_ptr.dtype.element_ty), mask=cmask)


class Model(nn.Module):

    def __init__(self, activation: str | None = 'silu') -> None:
        super().__init__()
        self.activation = activation

    def forward(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, initial_state: torch.Tensor) -> torch.Tensor:
        if self.activation in ('silu', 'swish'):
            apply_silu = True
        elif self.activation is None:
            apply_silu = False
        else:
            raise ValueError(f'unsupported activation: {self.activation}')

        if not x.is_contiguous():
            x = x.contiguous()
        if not weight.is_contiguous():
            weight = weight.contiguous()
        if not initial_state.is_contiguous():
            initial_state = initial_state.contiguous()

        C, L = x.shape
        W = weight.shape[1]
        state_len = initial_state.shape[-1]

        out = torch.empty_like(x)
        if C == 0 or L == 0:
            return out

        if bias is not None:
            if not bias.is_contiguous():
                bias = bias.contiguous()
            b_ptr = bias
            has_bias = True
        else:
            b_ptr = weight
            has_bias = False

        if L == 1:
            BLOCK_C = min(64, max(1, triton.next_power_of_2(C)))
            grid = (triton.cdiv(C, BLOCK_C),)
            _causal_conv1d_channel_kernel[grid](
                x, weight, b_ptr, initial_state, out,
                C, L, state_len,
                WIDTH=W, BLOCK_C=BLOCK_C, APPLY_SILU=apply_silu, HAS_BIAS=has_bias,
                num_warps=2,
            )
            return out

        if L < 512:
            BT = min(128, triton.next_power_of_2(L))
            BC = min(64, max(1, 512 // BT))
            cpow = max(1, triton.next_power_of_2(C))
            if BC > cpow:
                BC = cpow
            n_tiles_t = triton.cdiv(L, BT)
            while BC < 256 and triton.cdiv(C, BC) * n_tiles_t > 32768:
                BC *= 2
            while (triton.cdiv(C, BC) * n_tiles_t < 32 and BT > 16
                   and C * L >= 4096):
                BT //= 2
                n_tiles_t = triton.cdiv(L, BT)
                BC = min(64, max(1, 512 // BT))
                if BC > cpow:
                    BC = cpow
            num_warps = 4 if BC * BT >= 256 else 2
            grid = (n_tiles_t, triton.cdiv(C, BC))
            _causal_conv1d_2d_kernel[grid](
                x, weight, b_ptr, initial_state, out,
                C, L, state_len,
                WIDTH=W, BLOCK_C=BC, BLOCK_T=BT,
                APPLY_SILU=apply_silu, HAS_BIAS=has_bias,
                num_warps=num_warps,
            )
            return out

        BT_max = min(1024, triton.next_power_of_2(L))
        need_tiles = max(1, triton.cdiv(384, C))
        if need_tiles <= 1:
            BT = BT_max
        else:
            BT = min(BT_max, max(32, triton.next_power_of_2(triton.cdiv(L, need_tiles))))
        num_warps = 2 if BT <= 128 else (4 if BT <= 512 else 8)
        grid = (triton.cdiv(L, BT), C)
        _causal_conv1d_kernel[grid](
            x, weight, b_ptr, initial_state, out,
            L, state_len,
            WIDTH=W, BLOCK_T=BT, APPLY_SILU=apply_silu, HAS_BIAS=has_bias,
            num_warps=num_warps,
        )
        return out
