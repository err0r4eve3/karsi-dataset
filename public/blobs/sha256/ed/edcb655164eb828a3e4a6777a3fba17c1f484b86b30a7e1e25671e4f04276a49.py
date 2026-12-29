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

        if L <= 8:
            BLOCK_C = 64
            num_warps = 2 if BLOCK_C <= 64 else 4
            grid = (triton.cdiv(C, BLOCK_C),)
            _causal_conv1d_channel_kernel[grid](
                x, weight, b_ptr, initial_state, out,
                C, L, state_len,
                WIDTH=W, BLOCK_C=BLOCK_C, APPLY_SILU=apply_silu, HAS_BIAS=has_bias,
                num_warps=num_warps,
            )
            return out

        if L >= 1024:
            BLOCK_T = 1024
            num_warps = 8
        elif L >= 512:
            BLOCK_T = 512
            num_warps = 4
        elif L >= 256:
            BLOCK_T = 256
            num_warps = 4
        else:
            BLOCK_T = max(16, triton.next_power_of_2(L))
            num_warps = 2 if BLOCK_T <= 128 else 4

        grid = (triton.cdiv(L, BLOCK_T), C)
        _causal_conv1d_kernel[grid](
            x, weight, b_ptr, initial_state, out,
            L, state_len,
            WIDTH=W, BLOCK_T=BLOCK_T, APPLY_SILU=apply_silu, HAS_BIAS=has_bias,
            num_warps=num_warps,
        )
        return out
