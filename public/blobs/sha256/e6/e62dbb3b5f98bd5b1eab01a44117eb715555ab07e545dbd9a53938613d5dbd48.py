# Optimize Model.forward with @triton.jit on AMD RX 7900 XTX; keep class Model(nn.Module) signature and return format; avoid torch.nn.* spelling.
import functools
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_chunk_kernel(
    X, R, W, OUT, RES,
    N, eps,
    S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    xb = X + row * N
    rb = R + row * N
    ob = OUT + row * N
    sb = RES + row * N
    rdt = RES.dtype.element_ty
    dtype = OUT.dtype.element_ty

    c0 = tl.arange(0, S0)
    y0 = (tl.load(xb + c0) + tl.load(rb + c0)).to(rdt)
    tl.store(sb + c0, y0)
    f0 = y0.to(tl.float32)
    ss = tl.sum(f0 * f0, axis=0)
    if S1 > 0:
        c1 = S0 + tl.arange(0, S1)
        y1 = (tl.load(xb + c1) + tl.load(rb + c1)).to(rdt)
        tl.store(sb + c1, y1)
        f1 = y1.to(tl.float32)
        ss += tl.sum(f1 * f1, axis=0)
    if S2 > 0:
        c2 = S0 + S1 + tl.arange(0, S2)
        y2 = (tl.load(xb + c2) + tl.load(rb + c2)).to(rdt)
        tl.store(sb + c2, y2)
        f2 = y2.to(tl.float32)
        ss += tl.sum(f2 * f2, axis=0)
    if S3 > 0:
        c3 = S0 + S1 + S2 + tl.arange(0, S3)
        y3 = (tl.load(xb + c3) + tl.load(rb + c3)).to(rdt)
        tl.store(sb + c3, y3)
        f3 = y3.to(tl.float32)
        ss += tl.sum(f3 * f3, axis=0)

    rstd = tl.rsqrt(ss / N + eps)
    tl.store(ob + c0, (f0 * rstd * tl.load(W + c0).to(tl.float32)).to(dtype))
    if S1 > 0:
        c1 = S0 + tl.arange(0, S1)
        tl.store(ob + c1, (f1 * rstd * tl.load(W + c1).to(tl.float32)).to(dtype))
    if S2 > 0:
        c2 = S0 + S1 + tl.arange(0, S2)
        tl.store(ob + c2, (f2 * rstd * tl.load(W + c2).to(tl.float32)).to(dtype))
    if S3 > 0:
        c3 = S0 + S1 + S2 + tl.arange(0, S3)
        tl.store(ob + c3, (f3 * rstd * tl.load(W + c3).to(tl.float32)).to(dtype))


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
    rdt = RES.dtype.element_ty

    ss = 0.0
    n_iters = tl.cdiv(N, BLOCK)
    for i in range(n_iters):
        cols = i * BLOCK + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(x_base + cols, mask=mask, other=0.0)
        r = tl.load(r_base + cols, mask=mask, other=0.0)
        res = (x + r).to(rdt)
        tl.store(res_base + cols, res, mask=mask)
        res_f = res.to(tl.float32)
        ss += tl.sum(res_f * res_f, axis=0)

    rstd = tl.rsqrt(ss / N + eps)
    for i in range(n_iters):
        cols = i * BLOCK + tl.arange(0, BLOCK)
        mask = cols < N
        res = tl.load(res_base + cols, mask=mask, other=0.0)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        out = (res.to(tl.float32) * rstd * w).to(OUT.dtype.element_ty)
        tl.store(o_base + cols, out, mask=mask)


def _decompose(n, max_chunks=4, max_chunk=4096):
    chunks = []
    rem = n
    while rem > 0:
        if rem >= max_chunk:
            c = max_chunk
        else:
            c = 1 << (rem.bit_length() - 1)
        chunks.append(c)
        rem -= c
        if len(chunks) > max_chunks:
            return None
    while len(chunks) < max_chunks:
        chunks.append(0)
    return tuple(chunks)


@functools.lru_cache(maxsize=128)
def _plan(N):
    if N <= 4096:
        ch = _decompose(N)
        if ch is not None:
            return (1, ch[0], ch[1], ch[2], ch[3], 2 if N <= 1024 else 4, 0)
    return (0, 0, 0, 0, 0, 4, 2048)


class Model(nn.Module):

    def __init__(self, eps: float = 1e-06) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> dict[str, torch.Tensor]:
        N = x.shape[-1]
        if x.dim() == 2 and x.is_contiguous() and residual.dim() == 2 and residual.is_contiguous():
            x2 = x
            r2 = residual
            two_d = True
        else:
            x2 = x.reshape(-1, N)
            r2 = residual.reshape(-1, N)
            two_d = False
        M = x2.shape[0]
        out = torch.empty_like(x2)
        res_out = torch.empty_like(r2)
        kind, s0, s1, s2, s3, warps, block = _plan(N)
        if kind:
            _fused_chunk_kernel[(M,)](
                x2, r2, weight, out, res_out,
                N, self.eps,
                S0=s0, S1=s1, S2=s2, S3=s3,
                num_warps=warps,
            )
        else:
            _fused_loop_kernel[(M,)](
                x2, r2, weight, out, res_out,
                x2.stride(0), r2.stride(0), out.stride(0),
                N, self.eps,
                BLOCK=block,
                num_warps=warps,
            )
        if two_d:
            return {'out': out, 'residual': res_out}
        return {
            'out': out.reshape(x.shape),
            'residual': res_out.reshape(residual.shape),
        }
