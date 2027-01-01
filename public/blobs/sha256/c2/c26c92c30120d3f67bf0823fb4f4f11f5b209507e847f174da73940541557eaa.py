import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_fwd(X, W, B, Y,
            stride_xm, stride_xd,
            stride_wd, stride_bd,
            stride_ym, stride_yd,
            D,
            EVICT: tl.constexpr, BLOCK_D: tl.constexpr,
            TWO_TILE: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if TWO_TILE:
        c0 = tl.arange(0, BLOCK_A)
        c1 = BLOCK_A + tl.arange(0, BLOCK_B)
        x0 = tl.load(X + row * stride_xm + c0 * stride_xd).to(tl.float32)
        x1 = tl.load(X + row * stride_xm + c1 * stride_xd).to(tl.float32)
        s0, ss0 = tl.split(tl.sum(tl.join(x0, x0 * x0), axis=0))
        s1, ss1 = tl.split(tl.sum(tl.join(x1, x1 * x1), axis=0))
        mean = (s0 + s1) / D
        var = tl.maximum((ss0 + ss1) / D - mean * mean, 0.0)
        rstd = 1.0 / tl.sqrt(var + 1e-5)
        w0 = tl.load(W + c0 * stride_wd).to(tl.float32)
        w1 = tl.load(W + c1 * stride_wd).to(tl.float32)
        b0 = tl.load(B + c0 * stride_bd).to(tl.float32)
        b1 = tl.load(B + c1 * stride_bd).to(tl.float32)
        tl.store(Y + row * stride_ym + c0 * stride_yd, ((x0 - mean) * rstd * w0 + b0).to(Y.dtype.element_ty))
        tl.store(Y + row * stride_ym + c1 * stride_yd, ((x1 - mean) * rstd * w1 + b1).to(Y.dtype.element_ty))
    else:
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        if EVICT:
            x = tl.load(X + row * stride_xm + cols * stride_xd, mask=mask, other=0.0, eviction_policy='evict_first').to(tl.float32)
        else:
            x = tl.load(X + row * stride_xm + cols * stride_xd, mask=mask, other=0.0).to(tl.float32)
        sx, sxx = tl.split(tl.sum(tl.join(x, x * x), axis=0))
        mean = sx / D
        var = tl.maximum(sxx / D - mean * mean, 0.0)
        rstd = 1.0 / tl.sqrt(var + 1e-5)
        w = tl.load(W + cols * stride_wd, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B + cols * stride_bd, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * w + b
        tl.store(Y + row * stride_ym + cols * stride_yd, y.to(Y.dtype.element_ty), mask=mask)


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
        TWO_TILE = False
        BLOCK_A = BLOCK_D
        BLOCK_B = 0
        if D > 2048:
            rem = D - (BLOCK_D // 2)
            if rem > 0 and (rem & (rem - 1)) == 0:
                TWO_TILE = True
                BLOCK_A = BLOCK_D // 2
                BLOCK_B = rem
        EVICT = (M * D * x2.element_size() * 2) > (100 * 1024 * 1024)
        if BLOCK_D >= 8192:
            num_warps = 16
        elif BLOCK_D >= 2048:
            num_warps = 8
        else:
            num_warps = 4
        _ln_fwd[(M,)](
            x2, weight, bias, y,
            x2.stride(0), x2.stride(1),
            weight.stride(-1), bias.stride(-1),
            y.stride(0), y.stride(1),
            D,
            EVICT=EVICT, BLOCK_D=BLOCK_D,
            TWO_TILE=TWO_TILE, BLOCK_A=BLOCK_A, BLOCK_B=BLOCK_B, num_warps=num_warps,
        )
        return y.reshape(x.shape)
