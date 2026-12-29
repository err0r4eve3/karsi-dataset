import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_only_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    y = xf * tl.sigmoid(xf)
    tl.store(out_ptr + offs, y.to(x.dtype), mask=mask)


@triton.jit
def _silu_and_mul_2d_kernel(
    x_ptr,
    out_ptr,
    stride_x_row,
    stride_out_row,
    d,
    BLOCK_D: tl.constexpr,
    MASK_D: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    col_offs = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)
    col_offs = tl.max_contiguous(tl.multiple_of(col_offs, BLOCK_D), BLOCK_D)

    x_row_ptr = x_ptr + row * stride_x_row
    out_row_ptr = out_ptr + row * stride_out_row

    if MASK_D:
        mask = col_offs < d
        gate = tl.load(x_row_ptr + col_offs, mask=mask, other=0.0)
        up = tl.load(x_row_ptr + d + col_offs, mask=mask, other=0.0)
        gf = gate.to(tl.float32)
        act = (gf * tl.sigmoid(gf)).to(gate.dtype)
        out = (act.to(tl.float32) * up.to(tl.float32)).to(gate.dtype)
        tl.store(out_row_ptr + col_offs, out, mask=mask)
    else:
        if EVICT_FIRST:
            gate = tl.load(x_row_ptr + col_offs, eviction_policy="evict_first")
            up = tl.load(x_row_ptr + d + col_offs, eviction_policy="evict_first")
        else:
            gate = tl.load(x_row_ptr + col_offs)
            up = tl.load(x_row_ptr + d + col_offs)
        gf = gate.to(tl.float32)
        act = (gf * tl.sigmoid(gf)).to(gate.dtype)
        out = (act.to(tl.float32) * up.to(tl.float32)).to(gate.dtype)
        if EVICT_FIRST:
            tl.store(out_row_ptr + col_offs, out, eviction_policy="evict_first")
        else:
            tl.store(out_row_ptr + col_offs, out)


@triton.jit
def _silu_and_mul_persist_tile_kernel(
    x_ptr,
    out_ptr,
    M,
    stride_x_row,
    stride_out_row,
    d,
    NUM_COL_BLKS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total_tiles = M * NUM_COL_BLKS
    offs = tl.arange(0, BLOCK_D)
    offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK_D), BLOCK_D)

    tile = pid
    while tile < total_tiles:
        row = tile // NUM_COL_BLKS
        col_blk = tile - row * NUM_COL_BLKS
        c = col_blk * BLOCK_D + offs
        row64 = row.to(tl.int64)
        xr = x_ptr + row64 * stride_x_row + c
        or_ = out_ptr + row64 * stride_out_row + c
        if EVICT_FIRST:
            gate = tl.load(xr, eviction_policy="evict_first")
            up = tl.load(xr + d, eviction_policy="evict_first")
        else:
            gate = tl.load(xr)
            up = tl.load(xr + d)
        gf = gate.to(tl.float32)
        act = (gf * tl.sigmoid(gf)).to(gate.dtype)
        out = (act.to(tl.float32) * up.to(tl.float32)).to(gate.dtype)
        if EVICT_FIRST:
            tl.store(or_, out, eviction_policy="evict_first")
        else:
            tl.store(or_, out)
        tile += nprog


@triton.jit
def _silu_and_mul_persist_tile_unroll2_kernel(
    x_ptr,
    out_ptr,
    M,
    stride_x_row,
    stride_out_row,
    d,
    NUM_COL_BLKS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total_tiles = M * NUM_COL_BLKS
    offs = tl.arange(0, BLOCK_D)
    offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK_D), BLOCK_D)

    tile = pid
    step2 = nprog * 2
    while tile + nprog < total_tiles:
        r0 = tile // NUM_COL_BLKS
        c0 = (tile - r0 * NUM_COL_BLKS) * BLOCK_D + offs
        t1 = tile + nprog
        r1 = t1 // NUM_COL_BLKS
        c1 = (t1 - r1 * NUM_COL_BLKS) * BLOCK_D + offs
        xr0 = x_ptr + r0.to(tl.int64) * stride_x_row + c0
        xr1 = x_ptr + r1.to(tl.int64) * stride_x_row + c1
        if EVICT_FIRST:
            g0 = tl.load(xr0, eviction_policy="evict_first")
            u0 = tl.load(xr0 + d, eviction_policy="evict_first")
            g1 = tl.load(xr1, eviction_policy="evict_first")
            u1 = tl.load(xr1 + d, eviction_policy="evict_first")
        else:
            g0 = tl.load(xr0)
            u0 = tl.load(xr0 + d)
            g1 = tl.load(xr1)
            u1 = tl.load(xr1 + d)
        gf0 = g0.to(tl.float32)
        gf1 = g1.to(tl.float32)
        a0 = (gf0 * tl.sigmoid(gf0)).to(g0.dtype)
        a1 = (gf1 * tl.sigmoid(gf1)).to(g1.dtype)
        o0 = (a0.to(tl.float32) * u0.to(tl.float32)).to(g0.dtype)
        o1 = (a1.to(tl.float32) * u1.to(tl.float32)).to(g1.dtype)
        or0 = out_ptr + r0.to(tl.int64) * stride_out_row + c0
        or1 = out_ptr + r1.to(tl.int64) * stride_out_row + c1
        if EVICT_FIRST:
            tl.store(or0, o0, eviction_policy="evict_first")
            tl.store(or1, o1, eviction_policy="evict_first")
        else:
            tl.store(or0, o0)
            tl.store(or1, o1)
        tile += step2
    if tile < total_tiles:
        r0 = tile // NUM_COL_BLKS
        c0 = (tile - r0 * NUM_COL_BLKS) * BLOCK_D + offs
        xr0 = x_ptr + r0.to(tl.int64) * stride_x_row + c0
        or0 = out_ptr + r0.to(tl.int64) * stride_out_row + c0
        if EVICT_FIRST:
            g0 = tl.load(xr0, eviction_policy="evict_first")
            u0 = tl.load(xr0 + d, eviction_policy="evict_first")
        else:
            g0 = tl.load(xr0)
            u0 = tl.load(xr0 + d)
        gf0 = g0.to(tl.float32)
        a0 = (gf0 * tl.sigmoid(gf0)).to(g0.dtype)
        o0 = (a0.to(tl.float32) * u0.to(tl.float32)).to(g0.dtype)
        if EVICT_FIRST:
            tl.store(or0, o0, eviction_policy="evict_first")
        else:
            tl.store(or0, o0)


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0:
            x = x.reshape(1)
        last_dim = x.shape[-1]
        if last_dim < 2:
            if not x.is_contiguous():
                x = x.contiguous()
            out = torch.empty_like(x)
            n = x.numel()
            if n > 0:
                BLOCK = 256
                grid = (triton.cdiv(n, BLOCK),)
                _silu_only_kernel[grid](x, out, n, BLOCK=BLOCK, num_warps=4)
            return out

        d = last_dim // 2
        out_shape = (*x.shape[:-1], d)
        if x.numel() == 0:
            return torch.empty(out_shape, dtype=x.dtype, device=x.device)

        if not x.is_contiguous():
            x = x.contiguous()

        x_2d = x.view(-1, last_dim)
        M = x_2d.shape[0]
        out = torch.empty((M, d), dtype=x.dtype, device=x.device)

        total_bytes = M * d * (3 * x.element_size())

        # Regime 3: Large streaming (>= 28 MB): low-contention 116-CTA persistent + evict_first
        if total_bytes >= 28 * 1024 * 1024 and (d % 512) == 0 and (d // 512) <= 16 and M * (d // 512) < (1 << 30):
            ncb = d // 512
            nprog = min(M * ncb, 116)
            _silu_and_mul_persist_tile_kernel[(nprog,)](
                x_2d,
                out,
                M,
                x_2d.stride(0),
                out.stride(0),
                d,
                NUM_COL_BLKS=ncb,
                BLOCK_D=512,
                EVICT_FIRST=True,
                num_warps=1,
            )
        elif total_bytes >= 28 * 1024 * 1024 and (d % 256) == 0 and (d // 256) <= 16 and M * (d // 256) < (1 << 30):
            ncb = d // 256
            nprog = min(M * ncb, 116)
            _silu_and_mul_persist_tile_unroll2_kernel[(nprog,)](
                x_2d,
                out,
                M,
                x_2d.stride(0),
                out.stride(0),
                d,
                NUM_COL_BLKS=ncb,
                BLOCK_D=256,
                EVICT_FIRST=True,
                num_warps=1,
            )
        # Regime 1: Small & L2-fit (< 13 MB, or 1-row-per-CTA d==2048 < 28 MB): dynamic 2D grid with 16 elem/thread
        elif (total_bytes < 13 * 1024 * 1024 or (d == 2048 and total_bytes < 28 * 1024 * 1024)) and M > 4 and (d % 256) == 0:
            if total_bytes < 2 * 1024 * 1024:
                BLOCK_D, nw, ev = 256, 1, False
            elif (d % 2048) == 0 and total_bytes >= 8 * 1024 * 1024:
                BLOCK_D, nw, ev = 2048, 4, False
            elif (d % 1024) == 0 and total_bytes >= 5 * 1024 * 1024:
                BLOCK_D, nw, ev = 1024, 2, False
            elif (d % 512) == 0:
                BLOCK_D, nw, ev = 512, 1, (total_bytes >= 6 * 1024 * 1024)
            else:
                BLOCK_D, nw, ev = 256, 1, True
            _silu_and_mul_2d_kernel[(M, d // BLOCK_D)](
                x_2d,
                out,
                x_2d.stride(0),
                out.stride(0),
                d,
                BLOCK_D=BLOCK_D,
                MASK_D=False,
                EVICT_FIRST=ev,
                num_warps=nw,
            )
        # Regime 2: Mid-size (13 MB - 28 MB): persistent flat-tile with SM-aligned nprog
        elif M > 4 and (d % 1024) == 0 and (d // 1024) <= 16 and M * (d // 1024) < (1 << 30):
            ncb = d // 1024
            nprog = min(M * ncb, 464)
            _silu_and_mul_persist_tile_kernel[(nprog,)](
                x_2d,
                out,
                M,
                x_2d.stride(0),
                out.stride(0),
                d,
                NUM_COL_BLKS=ncb,
                BLOCK_D=1024,
                EVICT_FIRST=True,
                num_warps=2,
            )
        elif M > 4 and (d % 512) == 0 and (d // 512) <= 16 and M * (d // 512) < (1 << 30):
            ncb = d // 512
            nprog = min(M * ncb, 116)
            _silu_and_mul_persist_tile_kernel[(nprog,)](
                x_2d,
                out,
                M,
                x_2d.stride(0),
                out.stride(0),
                d,
                NUM_COL_BLKS=ncb,
                BLOCK_D=512,
                EVICT_FIRST=True,
                num_warps=1,
            )
        elif M > 4 and (d % 256) == 0 and (d // 256) <= 16 and M * (d // 256) < (1 << 30):
            ncb = d // 256
            nprog = min(M * ncb, 232)
            _silu_and_mul_persist_tile_kernel[(nprog,)](
                x_2d,
                out,
                M,
                x_2d.stride(0),
                out.stride(0),
                d,
                NUM_COL_BLKS=ncb,
                BLOCK_D=256,
                EVICT_FIRST=True,
                num_warps=1,
            )
        else:
            BLOCK_D = 256
            num_col_blocks = (d + BLOCK_D - 1) // BLOCK_D
            mask_d = (d % BLOCK_D) != 0
            grid = (M, num_col_blocks)
            _silu_and_mul_2d_kernel[grid](
                x_2d,
                out,
                x_2d.stride(0),
                out.stride(0),
                d,
                BLOCK_D=BLOCK_D,
                MASK_D=mask_d,
                EVICT_FIRST=False,
                num_warps=4,
            )
        return out.view(out_shape)
