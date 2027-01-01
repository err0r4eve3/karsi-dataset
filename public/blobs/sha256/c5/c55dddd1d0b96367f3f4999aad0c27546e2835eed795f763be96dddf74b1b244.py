import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_fwd(X, W, B, Y,
            stride_xm, stride_xd,
            stride_wd, stride_bd,
            stride_ym, stride_yd,
            M, D,
            ROWS: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS + tl.arange(0, ROWS)[:, None].to(tl.int64)
    rmask = rows < M
    cols = tl.arange(0, BLOCK_D)[None, :]
    cmask = cols < D
    m2 = rmask & cmask
    x = tl.load(X + rows * stride_xm + cols * stride_xd, mask=m2, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=1) / D
    diff = tl.where(m2, x - mean[:, None], 0.0)
    var = tl.sum(diff * diff, axis=1) / D
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    w = tl.load(W + cols * stride_wd, mask=cmask, other=0.0).to(tl.float32)
    b = tl.load(B + cols * stride_bd, mask=cmask, other=0.0).to(tl.float32)
    y = diff * rstd[:, None] * w + b
    tl.store(Y + rows * stride_ym + cols * stride_yd, y.to(Y.dtype.element_ty), mask=m2)


class Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0:
            return x.clone()
        if x.numel() == 0:
            return torch.empty_like(x)
        D = x.shape[-1]
        if not x.is_contiguous():
            x = x.contiguous()
        M = x.numel() // D
        x2 = x.reshape(M, D)
        y = torch.empty_like(x2)
        BLOCK_D = triton.next_power_of_2(D)
        ROWS = 2 if M >= 4096 else 1
        if ROWS == 2 or BLOCK_D >= 4096:
            num_warps = 8
        else:
            num_warps = 4
        grid = ((M + ROWS - 1) // ROWS,)
        _ln_fwd[grid](
            x2, weight, bias, y,
            x2.stride(0), x2.stride(1),
            weight.stride(0), bias.stride(0),
            y.stride(0), y.stride(1),
            M, D,
            ROWS=ROWS, BLOCK_D=BLOCK_D, num_warps=num_warps,
        )
        return y.reshape(x.shape)
