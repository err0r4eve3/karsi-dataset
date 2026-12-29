import torch
import torch.nn as nn
import triton
import triton.language as tl

NW_1X_SMALL = 8
NW_1X_LARGE = 4
NW_2X_LARGE_H = 4
NW_MASKED_SMALL_H = 4
NW_MASKED_LARGE_H = 8
CG_ELEM_THRESHOLD = 4000000


@triton.jit
def _fused_1chunk_kernel(
    X_ptr,
    R_ptr,
    W_ptr,
    OUT_ptr,
    RES_OUT_ptr,
    stride_x,
    stride_r,
    stride_out,
    stride_res_out,
    inv_H,
    eps,
    B1: tl.constexpr,
    USE_CG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c1 = tl.arange(0, B1)
    tl.max_contiguous(c1, B1)

    if USE_CG:
        x1 = tl.load(X_ptr + row * stride_x + c1, cache_modifier=".cg")
        r1 = tl.load(R_ptr + row * stride_r + c1, cache_modifier=".cg")
    else:
        x1 = tl.load(X_ptr + row * stride_x + c1)
        r1 = tl.load(R_ptr + row * stride_r + c1)
    w1 = tl.load(W_ptr + c1, eviction_policy="evict_last")
    s1 = (x1 + r1).to(r1.dtype)
    tl.store(RES_OUT_ptr + row * stride_res_out + c1, s1)

    f1 = s1.to(tl.float32)
    var = tl.sum(f1 * f1, axis=0) * inv_H
    rstd = tl.rsqrt(var + eps)

    o1 = (f1 * rstd * w1.to(tl.float32)).to(x1.dtype)
    tl.store(OUT_ptr + row * stride_out + c1, o1)


@triton.jit
def _fused_2chunk_kernel(
    X_ptr,
    R_ptr,
    W_ptr,
    OUT_ptr,
    RES_OUT_ptr,
    stride_x,
    stride_r,
    stride_out,
    stride_res_out,
    inv_H,
    eps,
    B1: tl.constexpr,
    B2: tl.constexpr,
    USE_CG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c1 = tl.arange(0, B1)
    c2 = B1 + tl.arange(0, B2)
    tl.max_contiguous(c1, B1)
    tl.max_contiguous(c2, B2)

    x_base = X_ptr + row * stride_x
    r_base = R_ptr + row * stride_r
    res_base = RES_OUT_ptr + row * stride_res_out
    out_base = OUT_ptr + row * stride_out

    if USE_CG:
        x1 = tl.load(x_base + c1, cache_modifier=".cg")
        r1 = tl.load(r_base + c1, cache_modifier=".cg")
        x2 = tl.load(x_base + c2, cache_modifier=".cg")
        r2 = tl.load(r_base + c2, cache_modifier=".cg")
    else:
        x1 = tl.load(x_base + c1)
        r1 = tl.load(r_base + c1)
        x2 = tl.load(x_base + c2)
        r2 = tl.load(r_base + c2)

    s1 = (x1 + r1).to(r1.dtype)
    s2 = (x2 + r2).to(r2.dtype)
    tl.store(res_base + c1, s1)
    tl.store(res_base + c2, s2)

    w1 = tl.load(W_ptr + c1, eviction_policy="evict_last")
    w2 = tl.load(W_ptr + c2, eviction_policy="evict_last")

    f1 = s1.to(tl.float32)
    f2 = s2.to(tl.float32)
    var = (tl.sum(f1 * f1, axis=0) + tl.sum(f2 * f2, axis=0)) * inv_H
    rstd = tl.rsqrt(var + eps)

    o1 = (f1 * rstd * w1.to(tl.float32)).to(x1.dtype)
    o2 = (f2 * rstd * w2.to(tl.float32)).to(x2.dtype)
    tl.store(out_base + c1, o1)
    tl.store(out_base + c2, o2)


@triton.jit
def _fused_masked_kernel(
    X_ptr,
    R_ptr,
    W_ptr,
    OUT_ptr,
    RES_OUT_ptr,
    stride_x,
    stride_r,
    stride_out,
    stride_res_out,
    H,
    inv_H,
    eps,
    BLOCK_H: tl.constexpr,
    USE_CG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    tl.max_contiguous(cols, BLOCK_H)
    mask = cols < H

    if USE_CG:
        x_val = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0, cache_modifier=".cg")
        r_val = tl.load(R_ptr + row * stride_r + cols, mask=mask, other=0.0, cache_modifier=".cg")
    else:
        x_val = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0)
        r_val = tl.load(R_ptr + row * stride_r + cols, mask=mask, other=0.0)
    w_val = tl.load(W_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last")
    res_out = (x_val + r_val).to(r_val.dtype)
    tl.store(RES_OUT_ptr + row * stride_res_out + cols, res_out, mask=mask)

    r_fp32 = tl.where(mask, res_out.to(tl.float32), 0.0)
    var = tl.sum(r_fp32 * r_fp32, axis=0) * inv_H
    rstd = tl.rsqrt(var + eps)

    normed = (r_fp32 * rstd * w_val.to(tl.float32)).to(x_val.dtype)
    tl.store(OUT_ptr + row * stride_out + cols, normed, mask=mask)


@triton.jit
def _fused_multi_pass_kernel(
    X_ptr,
    R_ptr,
    W_ptr,
    OUT_ptr,
    RES_OUT_ptr,
    stride_x,
    stride_r,
    stride_out,
    stride_res_out,
    H,
    inv_H,
    eps,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_base = X_ptr + row * stride_x
    r_base = R_ptr + row * stride_r
    out_base = OUT_ptr + row * stride_out
    res_out_base = RES_OUT_ptr + row * stride_res_out

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for off in range(0, H, BLOCK_H):
        cols = off + tl.arange(0, BLOCK_H)
        mask = cols < H
        x_val = tl.load(x_base + cols, mask=mask, other=0.0, cache_modifier=".cg")
        r_val = tl.load(r_base + cols, mask=mask, other=0.0, cache_modifier=".cg")
        res_out = (x_val + r_val).to(r_val.dtype)
        tl.store(res_out_base + cols, res_out, mask=mask)
        r_fp32 = tl.where(mask, res_out.to(tl.float32), 0.0)
        acc += r_fp32 * r_fp32

    var = tl.sum(acc, axis=0) * inv_H
    rstd = tl.rsqrt(var + eps)

    for off in range(0, H, BLOCK_H):
        cols = off + tl.arange(0, BLOCK_H)
        mask = cols < H
        r_val = tl.load(res_out_base + cols, mask=mask, other=0.0)
        w_val = tl.load(W_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last")
        normed = (r_val.to(tl.float32) * rstd * w_val.to(tl.float32)).to(r_val.dtype)
        tl.store(out_base + cols, normed, mask=mask)


def _decompose_pow2(n: int) -> list[int]:
    parts = []
    bit = 1 << (n.bit_length() - 1)
    rem = n
    while bit > 0 and rem > 0:
        if rem & bit:
            parts.append(bit)
            rem ^= bit
        bit >>= 1
    return parts


class Model(nn.Module):

    def __init__(self, eps: float = 1e-06) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.stride(-1) != 1:
            x = x.contiguous()
        if residual.stride(-1) != 1:
            residual = residual.contiguous()
        if weight.stride(-1) != 1:
            weight = weight.contiguous()

        orig_shape = x.shape
        H = orig_shape[-1]
        M = x.numel() // H if H > 0 else 0

        x_2d = x.reshape(M, H)
        r_2d = residual.reshape(M, H)
        out_2d = torch.empty_like(x_2d)
        res_out_2d = torch.empty_like(r_2d)

        if M == 0 or H == 0:
            return {"out": out_2d.reshape(orig_shape), "residual": res_out_2d.reshape(orig_shape)}

        inv_H = 1.0 / H
        sx = x_2d.stride(0)
        sr = r_2d.stride(0)
        so = out_2d.stride(0)
        sro = res_out_2d.stride(0)
        use_cg = (M * H) > CG_ELEM_THRESHOLD

        if H <= 8192:
            parts = _decompose_pow2(H)
            if len(parts) == 1 and parts[0] >= 32:
                nw = NW_1X_SMALL if (H >= 2048 and M <= 300) else (NW_1X_LARGE if H <= 2048 else 8)
                _fused_1chunk_kernel[(M,)](
                    x_2d, r_2d, weight, out_2d, res_out_2d,
                    sx, sr, so, sro, inv_H, self.eps,
                    B1=parts[0], USE_CG=use_cg, num_warps=nw,
                )
            elif len(parts) == 2 and H > 2048 and parts[1] >= 32:
                _fused_2chunk_kernel[(M,)](
                    x_2d, r_2d, weight, out_2d, res_out_2d,
                    sx, sr, so, sro, inv_H, self.eps,
                    B1=parts[0], B2=parts[1], USE_CG=use_cg, num_warps=NW_2X_LARGE_H,
                )
            else:
                BLOCK_H = max(32, triton.next_power_of_2(H))
                nw = NW_MASKED_SMALL_H if BLOCK_H <= 2048 else NW_MASKED_LARGE_H
                _fused_masked_kernel[(M,)](
                    x_2d, r_2d, weight, out_2d, res_out_2d,
                    sx, sr, so, sro, H, inv_H, self.eps,
                    BLOCK_H=BLOCK_H, USE_CG=use_cg, num_warps=nw,
                )
        else:
            _fused_multi_pass_kernel[(M,)](
                x_2d, r_2d, weight, out_2d, res_out_2d,
                sx, sr, so, sro, H, inv_H, self.eps,
                BLOCK_H=2048, num_warps=8,
            )

        return {"out": out_2d.reshape(orig_shape), "residual": res_out_2d.reshape(orig_shape)}
