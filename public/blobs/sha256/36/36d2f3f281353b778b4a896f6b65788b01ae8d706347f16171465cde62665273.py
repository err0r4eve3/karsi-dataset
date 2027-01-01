import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_fwd_kernel(
    X, W, B, Y,
    stride_xr, M,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
    base = pid * ROWS
    for r in tl.static_range(ROWS):
        row = base + r
        rmask = mask & (row < M)
        x = tl.load(X + row * stride_xr + cols, mask=rmask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xc = tl.where(rmask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / N
        rstd = tl.rsqrt(var + 1e-5)
        y = xc * rstd * w + b
        tl.store(Y + row * N + cols, y.to(Y.dtype.element_ty), mask=rmask)


class Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0:
            return x.clone()
        N = x.shape[-1]
        xr = x.reshape(-1, N)
        M = xr.shape[0]
        y = x.new_empty(x.shape)
        BLOCK = 1 << (N - 1).bit_length()
        ROWS = 4 if M >= 4096 else (2 if M >= 512 else 1)
        G = (M + ROWS - 1) // ROWS
        _layer_norm_fwd_kernel[(G,)](
            xr, weight, bias, y, xr.stride(0), M,
            N, BLOCK, ROWS,
            num_warps=16 if BLOCK >= 8192 else 4,
        )
        return y
