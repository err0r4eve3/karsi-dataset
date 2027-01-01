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
            EVICT: tl.constexpr, BLOCK_D: tl.constexpr, ROWS: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    dmask = cols < D
    w = tl.load(W + cols * stride_wd, mask=dmask, other=0.0).to(tl.float32)
    b = tl.load(B + cols * stride_bd, mask=dmask, other=0.0).to(tl.float32)
    base = pid * ROWS
    Xp = X + base * stride_xm
    Yp = Y + base * stride_ym
    if EVICT:
        x = tl.load(Xp + cols * stride_xd, mask=dmask, other=0.0, eviction_policy='evict_first').to(tl.float32)
    else:
        x = tl.load(Xp + cols * stride_xd, mask=dmask, other=0.0).to(tl.float32)
    for i in tl.range(0, ROWS):
        nxt = base + i + 1
        msk = dmask & (nxt < M)
        if EVICT:
            xn = tl.load(Xp + (i + 1) * stride_xm + cols * stride_xd, mask=msk, other=0.0, eviction_policy='evict_first').to(tl.float32)
        else:
            xn = tl.load(Xp + (i + 1) * stride_xm + cols * stride_xd, mask=msk, other=0.0).to(tl.float32)
        sx, sxx = tl.split(tl.sum(tl.join(x, x * x), axis=0))
        mean = sx / D
        var = tl.maximum(sxx / D - mean * mean, 0.0)
        rstd = 1.0 / tl.sqrt(var + 1e-5)
        y = (x - mean) * rstd * w + b
        tl.store(Yp + i * stride_ym + cols * stride_yd, y.to(Y.dtype.element_ty), mask=dmask & (base + i < M))
        x = xn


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
        EVICT = (M * D * x2.element_size() * 2) > (100 * 1024 * 1024)
        if BLOCK_D >= 8192:
            num_warps = 16
        elif BLOCK_D >= 2048:
            num_warps = 8
        else:
            num_warps = 4
        ROWS = 8 if (M >= 4096 and BLOCK_D <= 4096) else 1
        grid = ((M + ROWS - 1) // ROWS,)
        _ln_fwd[grid](
            x2, weight, bias, y,
            x2.stride(0), x2.stride(1),
            weight.stride(-1), bias.stride(-1),
            y.stride(0), y.stride(1),
            M, D,
            EVICT=EVICT, BLOCK_D=BLOCK_D, ROWS=ROWS, num_warps=num_warps,
        )
        return y.reshape(x.shape)
