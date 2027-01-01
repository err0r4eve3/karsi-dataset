import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_fwd_kernel(
    X, W, B, Y,
    stride_xr,
    N: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
    BLOCK_T: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    ca = tl.arange(0, H)
    xa = tl.load(X + row * stride_xr + ca).to(tl.float32)
    s = tl.sum(xa, axis=0)
    if T > 0:
        cb = tl.arange(0, BLOCK_T)
        mb = cb < T
        xb = tl.load(X + row * stride_xr + H + cb, mask=mb, other=0.0).to(tl.float32)
        s = s + tl.sum(xb, axis=0)
    mean = s / N
    xca = xa - mean
    v = tl.sum(xca * xca, axis=0)
    if T > 0:
        xcb = tl.where(mb, xb - mean, 0.0)
        v = v + tl.sum(xcb * xcb, axis=0)
    rstd = tl.rsqrt(v / N + EPS)
    wa = tl.load(W + ca).to(tl.float32)
    ba = tl.load(B + ca).to(tl.float32)
    ya = xca * rstd * wa + ba
    tl.store(Y + row * N + ca, ya.to(Y.dtype.element_ty))
    if T > 0:
        wb = tl.load(W + H + cb, mask=mb, other=0.0).to(tl.float32)
        bb = tl.load(B + H + cb, mask=mb, other=0.0).to(tl.float32)
        yb = xcb * rstd * wb + bb
        tl.store(Y + row * N + H + cb, yb.to(Y.dtype.element_ty), mask=mb)


class Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0:
            return x.clone()
        N = x.shape[-1]
        xr = x.reshape(-1, N)
        M = xr.shape[0]
        y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        if N >= 2:
            H = 1 << ((N - 1).bit_length() - 1)
        else:
            H = 1
        T = N - H
        BLOCK_T = 1 << (T - 1).bit_length() if T > 1 else max(T, 1)
        _layer_norm_fwd_kernel[(M,)](
            xr, weight, bias, y, xr.stride(0),
            N, H, T, BLOCK_T, 1e-5,
            num_warps=8 if H >= 2048 else 4,
        )
        return y
