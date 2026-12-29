# Optimize Model.forward with @triton.jit on AMD RX 7900 XTX; keep class Model(nn.Module) signature and return format; avoid torch.nn.* spelling.
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_single_kernel(
    X, R, W, OUT, RES,
    stride_xr, stride_rr, stride_or,
    N, eps,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(X + row * stride_xr + cols)
        r = tl.load(R + row * stride_rr + cols)
        w = tl.load(W + cols).to(tl.float32)
    else:
        mask = cols < N
        x = tl.load(X + row * stride_xr + cols, mask=mask, other=0.0)
        r = tl.load(R + row * stride_rr + cols, mask=mask, other=0.0)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    res = x + r
    if EVEN:
        tl.store(RES + row * stride_rr + cols, res)
    else:
        tl.store(RES + row * stride_rr + cols, res, mask=mask)

    res_f = res.to(tl.float32)
    ss = tl.sum(res_f * res_f, axis=0)
    rstd = tl.rsqrt(ss / N + eps)
    out = (res_f * rstd * w).to(x.dtype)
    if EVEN:
        tl.store(OUT + row * stride_or + cols, out)
    else:
        tl.store(OUT + row * stride_or + cols, out, mask=mask)


@triton.jit
def _fused_loop_kernel(
    X, R, W, OUT, RES,
    stride_xr, stride_rr, stride_or,
    N, eps,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_base = X + row * stride_xr
    r_base = R + row * stride_rr
    o_base = OUT + row * stride_or
    res_base = RES + row * stride_rr

    ss = 0.0
    n_iters = tl.cdiv(N, BLOCK)
    if EVEN:
        for i in range(n_iters):
            cols = i * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(x_base + cols)
            r = tl.load(r_base + cols)
            res = x + r
            tl.store(res_base + cols, res)
            res_f = res.to(tl.float32)
            ss += tl.sum(res_f * res_f, axis=0)
    else:
        for i in range(n_iters):
            cols = i * BLOCK + tl.arange(0, BLOCK)
            mask = cols < N
            x = tl.load(x_base + cols, mask=mask, other=0.0)
            r = tl.load(r_base + cols, mask=mask, other=0.0)
            res = x + r
            tl.store(res_base + cols, res, mask=mask)
            res_f = res.to(tl.float32)
            ss += tl.sum(res_f * res_f, axis=0)

    rstd = tl.rsqrt(ss / N + eps)
    if EVEN:
        for i in range(n_iters):
            cols = i * BLOCK + tl.arange(0, BLOCK)
            res = tl.load(res_base + cols)
            w = tl.load(W + cols).to(tl.float32)
            out = (res.to(tl.float32) * rstd * w).to(OUT.dtype.element_ty)
            tl.store(o_base + cols, out)
    else:
        for i in range(n_iters):
            cols = i * BLOCK + tl.arange(0, BLOCK)
            mask = cols < N
            res = tl.load(res_base + cols, mask=mask, other=0.0)
            w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
            out = (res.to(tl.float32) * rstd * w).to(OUT.dtype.element_ty)
            tl.store(o_base + cols, out, mask=mask)


class Model(nn.Module):

    def __init__(self, eps: float = 1e-06) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> dict[str, torch.Tensor]:
        N = x.shape[-1]
        x2 = x.reshape(-1, N)
        r2 = residual.reshape(-1, N)
        M = x2.shape[0]
        out = torch.empty_like(x2)
        res_out = torch.empty_like(r2)
        if N <= 4096:
            BLOCK = triton.next_power_of_2(N)
            num_warps = 2 if BLOCK <= 1024 else 4
            _fused_single_kernel[(M,)](
                x2, r2, weight, out, res_out,
                x2.stride(0), r2.stride(0), out.stride(0),
                N, self.eps,
                BLOCK=BLOCK, EVEN=(N == BLOCK),
                num_warps=num_warps,
            )
        else:
            BLOCK = 2048
            if N % 2048 == 0:
                BLOCK = 2048
            elif N % 1024 == 0:
                BLOCK = 1024
            elif N % 512 == 0:
                BLOCK = 512
            elif N % 256 == 0:
                BLOCK = 256
            _fused_loop_kernel[(M,)](
                x2, r2, weight, out, res_out,
                x2.stride(0), r2.stride(0), out.stride(0),
                N, self.eps,
                BLOCK=BLOCK, EVEN=(N % BLOCK == 0),
                num_warps=4,
            )
        return {
            'out': out.reshape(x.shape),
            'residual': res_out.reshape(residual.shape),
        }
