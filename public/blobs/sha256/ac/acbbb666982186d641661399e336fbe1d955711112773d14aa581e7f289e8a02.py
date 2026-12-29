import torch
import torch.nn as nn
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)
L2_THRESHOLD_BYTES = 54 * 1024 * 1024
STREAM_THRESHOLD_BYTES = 32 * 1024 * 1024


@triton.jit
def _silu_and_mul_kernel(
    x_ptr,
    out_ptr,
    x_row_stride,
    H: tl.constexpr,
    n_col_tiles: tl.constexpr,
    BLOCK: tl.constexpr,
    ALIGNED: tl.constexpr,
    STREAM: tl.constexpr,
    EVICT: tl.constexpr,
    SILU_ONLY: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // n_col_tiles
    col_tile = pid % n_col_tiles
    col_offs = col_tile * BLOCK + tl.arange(0, BLOCK)

    x_base = row.to(tl.int64) * x_row_stride
    out_base = row.to(tl.int64) * H
    out_dtype = out_ptr.dtype.element_ty

    if SILU_ONLY:
        if ALIGNED:
            g = tl.load(x_ptr + x_base + col_offs).to(tl.float32)
        else:
            mask = col_offs < H
            g = tl.load(x_ptr + x_base + col_offs, mask=mask, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp2(-g * LOG2E))
        res = (g * sig).to(out_dtype)
        if ALIGNED:
            tl.store(out_ptr + out_base + col_offs, res)
        else:
            tl.store(out_ptr + out_base + col_offs, res, mask=mask)
    else:
        if ALIGNED:
            if EVICT:
                g = tl.load(
                    x_ptr + x_base + col_offs,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                ).to(tl.float32)
                u = tl.load(
                    x_ptr + x_base + H + col_offs,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                ).to(tl.float32)
            elif STREAM:
                g = tl.load(x_ptr + x_base + col_offs, cache_modifier=".cg").to(tl.float32)
                u = tl.load(x_ptr + x_base + H + col_offs, cache_modifier=".cg").to(tl.float32)
            else:
                g = tl.load(x_ptr + x_base + col_offs).to(tl.float32)
                u = tl.load(x_ptr + x_base + H + col_offs).to(tl.float32)
        else:
            mask = col_offs < H
            if EVICT:
                g = tl.load(
                    x_ptr + x_base + col_offs,
                    mask=mask,
                    other=0.0,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                ).to(tl.float32)
                u = tl.load(
                    x_ptr + x_base + H + col_offs,
                    mask=mask,
                    other=0.0,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                ).to(tl.float32)
            elif STREAM:
                g = tl.load(
                    x_ptr + x_base + col_offs,
                    mask=mask,
                    other=0.0,
                    cache_modifier=".cg",
                ).to(tl.float32)
                u = tl.load(
                    x_ptr + x_base + H + col_offs,
                    mask=mask,
                    other=0.0,
                    cache_modifier=".cg",
                ).to(tl.float32)
            else:
                g = tl.load(x_ptr + x_base + col_offs, mask=mask, other=0.0).to(tl.float32)
                u = tl.load(x_ptr + x_base + H + col_offs, mask=mask, other=0.0).to(tl.float32)

        sig = 1.0 / (1.0 + tl.exp2(-g * LOG2E))
        res = (g * sig * u).to(out_dtype)

        if ALIGNED:
            if EVICT:
                tl.store(
                    out_ptr + out_base + col_offs,
                    res,
                    cache_modifier=".cs",
                    eviction_policy="evict_first",
                )
            elif STREAM:
                tl.store(out_ptr + out_base + col_offs, res, cache_modifier=".cs")
            else:
                tl.store(out_ptr + out_base + col_offs, res)
        else:
            if EVICT:
                tl.store(
                    out_ptr + out_base + col_offs,
                    res,
                    mask=mask,
                    cache_modifier=".cs",
                    eviction_policy="evict_first",
                )
            elif STREAM:
                tl.store(out_ptr + out_base + col_offs, res, mask=mask, cache_modifier=".cs")
            else:
                tl.store(out_ptr + out_base + col_offs, res, mask=mask)


class Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        D = x.shape[-1]
        if D == 0:
            return torch.empty_like(x)

        silu_only = D < 2
        H = 1 if silu_only else (D // 2)

        if x.ndim == 2:
            M = x.shape[0]
            if x.stride(-1) == 1:
                x_row_stride = x.stride(0)
            else:
                x = x.contiguous()
                x_row_stride = D
            out = torch.empty((M, H), device=x.device, dtype=x.dtype)
        elif x.is_contiguous():
            M = x.numel() // D
            x_row_stride = D
            out = torch.empty((*x.shape[:-1], H), device=x.device, dtype=x.dtype)
        else:
            x = x.contiguous()
            M = x.numel() // D
            x_row_stride = D
            out = torch.empty((*x.shape[:-1], H), device=x.device, dtype=x.dtype)

        if M == 0:
            return out

        if (not silu_only) and (H % 512 == 0) and (M * (H // 512) >= 192):
            BLOCK = 512
        else:
            BLOCK = 256

        n_col_tiles = (H + BLOCK - 1) // BLOCK
        aligned = (H % BLOCK) == 0
        total_bytes = M * (D + H) * x.element_size()
        stream = total_bytes >= STREAM_THRESHOLD_BYTES
        evict = total_bytes >= L2_THRESHOLD_BYTES

        grid = (M * n_col_tiles,)
        _silu_and_mul_kernel[grid](
            x,
            out,
            x_row_stride,
            H=H,
            n_col_tiles=n_col_tiles,
            BLOCK=BLOCK,
            ALIGNED=aligned,
            STREAM=stream,
            EVICT=evict,
            SILU_ONLY=silu_only,
            num_warps=4,
            num_stages=1,
        )
        return out
