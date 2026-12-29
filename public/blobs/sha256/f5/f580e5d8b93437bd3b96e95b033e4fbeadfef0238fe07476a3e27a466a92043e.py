import torch
import torch.nn as nn
import triton
import triton.language as tl


BLOCK_N: int = 1024
NUM_WARPS: int = 4
NUM_STAGES: int = 2
SMALL_BLOCK_N: int = 512
SMALL_NUM_WARPS: int = 4
PERSIST_FACTOR: int = 4
USE_EVICT_LARGE: int = 0
USE_PERSIST: int = 1
ROWS_PER_BLOCK: int = 1


@triton.jit
def _silu_mul_2d_kernel(
    x_ptr,
    out_ptr,
    N,
    stride_xm,
    stride_om,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    x_row = x_ptr + row * stride_xm
    out_row = out_ptr + row * stride_om

    if EVEN_N:
        if EVICT_FIRST:
            g = tl.load(x_row + cols, eviction_policy="evict_first").to(tl.float32)
            u = tl.load(x_row + N + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            g = tl.load(x_row + cols).to(tl.float32)
            u = tl.load(x_row + N + cols).to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        if EVICT_FIRST:
            tl.store(out_row + cols, out.to(out_ptr.dtype.element_ty), eviction_policy="evict_first")
        else:
            tl.store(out_row + cols, out.to(out_ptr.dtype.element_ty))
    else:
        mask = cols < N
        if EVICT_FIRST:
            g = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            u = tl.load(x_row + N + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        else:
            g = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(x_row + N + cols, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        if EVICT_FIRST:
            tl.store(out_row + cols, out.to(out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        else:
            tl.store(out_row + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _silu_mul_persist_row_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride_xm,
    stride_om,
    n_tiles,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_n = tl.arange(0, BLOCK_N)
    out_dtype = out_ptr.dtype.element_ty

    row = pid
    while row < M:
        x_row = x_ptr + row * stride_xm
        out_row = out_ptr + row * stride_om
        for tile in range(0, n_tiles):
            cols = tile * BLOCK_N + offs_n
            if EVEN_N:
                if EVICT_FIRST:
                    g = tl.load(x_row + cols, eviction_policy="evict_first").to(tl.float32)
                    u = tl.load(x_row + N + cols, eviction_policy="evict_first").to(tl.float32)
                else:
                    g = tl.load(x_row + cols).to(tl.float32)
                    u = tl.load(x_row + N + cols).to(tl.float32)
                out = (g * tl.sigmoid(g)) * u
                if EVICT_FIRST:
                    tl.store(out_row + cols, out.to(out_dtype), eviction_policy="evict_first")
                else:
                    tl.store(out_row + cols, out.to(out_dtype))
            else:
                mask = cols < N
                if EVICT_FIRST:
                    g = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                    u = tl.load(x_row + N + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                else:
                    g = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
                    u = tl.load(x_row + N + cols, mask=mask, other=0.0).to(tl.float32)
                out = (g * tl.sigmoid(g)) * u
                if EVICT_FIRST:
                    tl.store(out_row + cols, out.to(out_dtype), mask=mask, eviction_policy="evict_first")
                else:
                    tl.store(out_row + cols, out.to(out_dtype), mask=mask)
        row += num_progs


@triton.jit
def _silu_1d_fallback_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    g = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = g * tl.sigmoid(g)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        last_dim = orig_shape[-1]
        if last_dim < 2:
            out = torch.empty_like(x)
            n_el = x.numel()
            _silu_1d_fallback_kernel[(triton.cdiv(n_el, 256),)](x, out, n_el, BLOCK_SIZE=256)
            return out

        N = last_dim // 2
        if not x.is_contiguous():
            x = x.contiguous()
        x_2d = x.view(-1, last_dim)
        M = x_2d.shape[0]
        out_shape = orig_shape[:-1] + (N,)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        if M == 0 or N == 0:
            return out

        if M <= 4:
            bn = SMALL_BLOCK_N
            nw = SMALL_NUM_WARPS
            if N % bn != 0 and N % 256 == 0:
                bn = 256
        else:
            bn = BLOCK_N
            nw = NUM_WARPS
            if N % bn != 0:
                if N % 512 == 0:
                    bn = 512
                elif N % 256 == 0:
                    bn = 256

        even_n = (N % bn == 0)
        n_tiles = (N + bn - 1) // bn
        ws_bytes = M * (last_dim + N) * x.element_size()
        evict_first = (USE_EVICT_LARGE != 0) and (ws_bytes > 54 * 1024 * 1024)

        if USE_PERSIST != 0 and M > 96 * PERSIST_FACTOR:
            grid = (96 * PERSIST_FACTOR,)
            _silu_mul_persist_row_kernel[grid](
                x_2d,
                out.view(M, N),
                M,
                N,
                x_2d.stride(0),
                N,
                n_tiles,
                BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                num_warps=nw,
                num_stages=NUM_STAGES,
            )
        else:
            _silu_mul_2d_kernel[(M, n_tiles)](
                x_2d,
                out.view(M, N),
                N,
                x_2d.stride(0),
                N,
                BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                num_warps=nw,
                num_stages=NUM_STAGES,
            )
        return out
