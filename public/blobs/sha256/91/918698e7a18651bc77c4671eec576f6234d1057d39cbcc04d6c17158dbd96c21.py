import torch
import torch.nn as nn
import triton
import triton.language as tl

_LOG2E: tl.constexpr = 1.4426950408889634


@triton.jit
def _silu_mul_2d_aligned_kernel(
    x_ptr,
    out_ptr,
    M,
    H: tl.constexpr,
    stride_xm: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    row_x = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm
    row_o = out_ptr + offs_m[:, None].to(tl.int64) * H

    g_ptrs = row_x + offs_h[None, :]
    u_ptrs = g_ptrs + H
    o_ptrs = row_o + offs_h[None, :]

    if pid_m * BLOCK_M + BLOCK_M <= M:
        g = tl.load(g_ptrs)
        u = tl.load(u_ptrs)
        g_f = g.to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp2(-g_f * _LOG2E))
        act = (g_f * sig).to(g.dtype)
        tl.store(o_ptrs, act * u)
    else:
        mask = offs_m[:, None] < M
        g = tl.load(g_ptrs, mask=mask, other=0.0)
        u = tl.load(u_ptrs, mask=mask, other=0.0)
        g_f = g.to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp2(-g_f * _LOG2E))
        act = (g_f * sig).to(g.dtype)
        tl.store(o_ptrs, act * u, mask=mask)


@triton.jit
def _silu_mul_1d_aligned_kernel(
    x_ptr,
    out_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_h = tl.program_id(0)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    g = tl.load(x_ptr + offs_h)
    u = tl.load(x_ptr + H + offs_h)
    g_f = g.to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp2(-g_f * _LOG2E))
    act = (g_f * sig).to(g.dtype)
    tl.store(out_ptr + offs_h, act * u)


@triton.jit
def _silu_mul_generic_kernel(
    x_ptr,
    out_ptr,
    M,
    H,
    stride_xm,
    BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs_h < H
    base_x = x_ptr + pid_m.to(tl.int64) * stride_xm
    base_o = out_ptr + pid_m.to(tl.int64) * H
    g = tl.load(base_x + offs_h, mask=mask, other=0.0)
    u = tl.load(base_x + H + offs_h, mask=mask, other=0.0)
    g_f = g.to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp2(-g_f * _LOG2E))
    act = (g_f * sig).to(g.dtype)
    tl.store(base_o + offs_h, act * u, mask=mask)


@triton.jit
def _silu_only_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    g = tl.load(x_ptr + offs, mask=mask, other=0.0)
    g_f = g.to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp2(-g_f * _LOG2E))
    tl.store(out_ptr + offs, (g_f * sig).to(g.dtype), mask=mask)


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        last_dim = orig_shape[-1]
        if last_dim < 2:
            if not x.is_contiguous():
                x = x.contiguous()
            out = torch.empty_like(x)
            n = x.numel()
            if n > 0:
                grid = (triton.cdiv(n, 256),)
                _silu_only_kernel[grid](x, out, n, BLOCK_N=256, num_warps=4)
            return out

        H = last_dim // 2
        out_shape = orig_shape[:-1] + (H,)
        x_2d = x.reshape(-1, last_dim)
        if x_2d.stride(1) != 1:
            x_2d = x_2d.contiguous()
        M = x_2d.shape[0]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        if M == 0 or H == 0:
            return out

        stride_xm = x_2d.stride(0)
        if M == 1 and (H & 255) == 0:
            _silu_mul_1d_aligned_kernel[(H >> 8,)](
                x_2d, out, H=H, BLOCK_H=256, num_warps=4
            )
            return out

        if (H & 511) == 0 and stride_xm == last_dim:
            grid = (H >> 9, (M + 1) >> 1)
            _silu_mul_2d_aligned_kernel[grid](
                x_2d, out, M, H=H, stride_xm=stride_xm, BLOCK_M=2, BLOCK_H=512, num_warps=4
            )
            return out

        if (H & 255) == 0 and stride_xm == last_dim:
            grid = (H >> 8, (M + 3) >> 2)
            _silu_mul_2d_aligned_kernel[grid](
                x_2d, out, M, H=H, stride_xm=stride_xm, BLOCK_M=4, BLOCK_H=256, num_warps=4
            )
            return out

        grid = (M, triton.cdiv(H, 256))
        _silu_mul_generic_kernel[grid](
            x_2d, out, M, H, stride_xm, BLOCK_H=256, num_warps=4
        )
        return out
