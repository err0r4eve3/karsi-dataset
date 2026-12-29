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
    if EVEN:
        ss = tl.sum(res_f * res_f, axis=0)
    else:
        ss = tl.sum(tl.where(mask, res_f * res_f, 0.0), axis=0)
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
):
    row = tl.program_id(0).to(tl.int64)
    x_base = X + row * stride_xr
    r_base = R + row * stride_rr
    o_base = OUT + row * stride_or
    res_base = RES + row * stride_rr

    ss = 0.0
    n_iters = tl.cdiv(N, BLOCK)
    for i in range(n_iters):
        cols = i * BLOCK + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(x_base + cols, mask=mask, other=0.0)
        r = tl.load(r_base + cols, mask=mask, other=0.0)
        res = x + r
        tl.store(res_base + cols, res, mask=mask)
        res_f = res.to(tl.float32)
        ss += tl.sum(tl.where(mask, res_f * res_f, 0.0), axis=0)

    rstd = tl.rsqrt(ss / N + eps)
    for i in range(n_iters):
        cols = i * BLOCK + tl.arange(0, BLOCK)
        mask = cols < N
        res = tl.load(res_base + cols, mask=mask, other=0.0)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        out = (res.to(tl.float32) * rstd * w).to(OUT.dtype.element_ty)
        tl.store(o_base + cols, out, mask=mask)


@triton.jit
def _split_sum_kernel(
    X, R, RES, PART,
    stride_xr, stride_rr,
    N,
    BLOCK: tl.constexpr,
    SPLIT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    x_base = X + row * stride_xr
    r_base = R + row * stride_rr
    res_base = RES + row * stride_rr
    step = SPLIT * BLOCK
    ss = 0.0
    start = s * BLOCK
    n_iters = tl.cdiv(N - start, step)
    for i in range(n_iters):
        cols = start + i * step + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(x_base + cols, mask=mask, other=0.0)
        r = tl.load(r_base + cols, mask=mask, other=0.0)
        res = x + r
        tl.store(res_base + cols, res, mask=mask)
        res_f = res.to(tl.float32)
        ss += tl.sum(tl.where(mask, res_f * res_f, 0.0), axis=0)
    tl.store(PART + row * SPLIT + s, ss)


@triton.jit
def _split_norm_kernel(
    W, OUT, RES, PART,
    stride_or, stride_rr,
    N, eps,
    BLOCK: tl.constexpr,
    SPLIT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    parts = tl.load(PART + row * SPLIT + tl.arange(0, SPLIT))
    total = tl.sum(parts, axis=0)
    rstd = tl.rsqrt(total / N + eps)
    o_base = OUT + row * stride_or
    res_base = RES + row * stride_rr
    step = SPLIT * BLOCK
    start = s * BLOCK
    n_iters = tl.cdiv(N - start, step)
    for i in range(n_iters):
        cols = start + i * step + tl.arange(0, BLOCK)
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
        elif M < 384 and N >= 8192:
            split = 1
            while split < 16 and M * split < 384 and (N // (split * 2)) >= 1024:
                split *= 2
            if split == 1:
                _fused_loop_kernel[(M,)](
                    x2, r2, weight, out, res_out,
                    x2.stride(0), r2.stride(0), out.stride(0),
                    N, self.eps,
                    BLOCK=2048,
                    num_warps=4,
                )
            else:
                part = torch.empty((M, split), dtype=torch.float32, device=x.device)
                _split_sum_kernel[(M, split)](
                    x2, r2, res_out, part,
                    x2.stride(0), r2.stride(0),
                    N,
                    BLOCK=1024, SPLIT=split,
                    num_warps=4,
                )
                _split_norm_kernel[(M, split)](
                    weight, out, res_out, part,
                    out.stride(0), res_out.stride(0),
                    N, self.eps,
                    BLOCK=1024, SPLIT=split,
                    num_warps=4,
                )
        else:
            _fused_loop_kernel[(M,)](
                x2, r2, weight, out, res_out,
                x2.stride(0), r2.stride(0), out.stride(0),
                N, self.eps,
                BLOCK=2048,
                num_warps=4,
            )
        return {
            'out': out.reshape(x.shape),
            'residual': res_out.reshape(residual.shape),
        }
