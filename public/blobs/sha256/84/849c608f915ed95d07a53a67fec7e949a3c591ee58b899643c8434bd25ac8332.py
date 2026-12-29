import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_mul_row_aligned_kernel(
    x_ptr,
    out_ptr,
    H: tl.constexpr,
    stride_xm: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    row_x = x_ptr + pid_m.to(tl.int64) * stride_xm
    row_o = out_ptr + pid_m.to(tl.int64) * H

    g = tl.load(row_x + offs_h)
    u = tl.load(row_x + H + offs_h)
    g_f = g.to(tl.float32)
    out = (g_f * tl.sigmoid(g_f)) * u.to(tl.float32)
    tl.store(row_o + offs_h, out.to(g.dtype))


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
    out = (g_f * tl.sigmoid(g_f)) * u.to(tl.float32)
    tl.store(out_ptr + offs_h, out.to(g.dtype))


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
    out = (g_f * tl.sigmoid(g_f)) * u.to(tl.float32)
    tl.store(base_o + offs_h, out.to(g.dtype), mask=mask)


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
    tl.store(out_ptr + offs, (g_f * tl.sigmoid(g_f)).to(g.dtype), mask=mask)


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
                _silu_only_kernel[(triton.cdiv(n, 256),)](
                    x, out, n, BLOCK_N=256, num_warps=4
                )
            return out

        H = last_dim >> 1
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
                x_2d, out, H=H, BLOCK_H=256, num_warps=2
            )
            return out

        if (H & 511) == 0 and stride_xm == last_dim:
            _silu_mul_row_aligned_kernel[(M, H >> 9)](
                x_2d, out, H=H, stride_xm=stride_xm, BLOCK_H=512, num_warps=4
            )
            return out

        if (H & 255) == 0 and stride_xm == last_dim:
            _silu_mul_row_aligned_kernel[(M, H >> 8)](
                x_2d, out, H=H, stride_xm=stride_xm, BLOCK_H=256, num_warps=4
            )
            return out

        _silu_mul_generic_kernel[(M, triton.cdiv(H, 256))](
            x_2d, out, M, H, stride_xm, BLOCK_H=256, num_warps=4
        )
        return out
