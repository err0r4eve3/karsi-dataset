import torch
import torch.nn as nn
import triton
import triton.language as tl


BLOCK_N: int = 512
NUM_WARPS: int = 4
NUM_STAGES: int = 1
SMALL_BLOCK_N: int = 256
SMALL_NUM_WARPS: int = 2
LARGE_BLOCK_N: int = 1024
LARGE_NUM_WARPS: int = 8
PERSIST_FACTOR: int = 8
USE_EVICT_LARGE: int = 1
USE_PERSIST: int = 0
USE_EXP2_SIG: int = 0
EVICT_THRESHOLD_MB: int = 54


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
    USE_EXP2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    x_row = x_ptr + row * stride_xm
    out_row = out_ptr + row * stride_om
    out_dtype = out_ptr.dtype.element_ty

    if EVEN_N:
        if EVICT_FIRST:
            g = tl.load(x_row + cols, eviction_policy="evict_first").to(tl.float32)
            u = tl.load(x_row + N + cols, eviction_policy="evict_first")
        else:
            g = tl.load(x_row + cols).to(tl.float32)
            u = tl.load(x_row + N + cols)
        if USE_EXP2:
            sig = 1.0 / (1.0 + tl.exp2(-g * 1.4426950408889634))
        else:
            sig = tl.sigmoid(g)
        out = (g * sig) * u.to(tl.float32)
        if EVICT_FIRST:
            tl.store(out_row + cols, out.to(out_dtype), eviction_policy="evict_first")
        else:
            tl.store(out_row + cols, out.to(out_dtype))
    else:
        mask = cols < N
        if EVICT_FIRST:
            g = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            u = tl.load(x_row + N + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        else:
            g = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(x_row + N + cols, mask=mask, other=0.0)
        if USE_EXP2:
            sig = 1.0 / (1.0 + tl.exp2(-g * 1.4426950408889634))
        else:
            sig = tl.sigmoid(g)
        out = (g * sig) * u.to(tl.float32)
        if EVICT_FIRST:
            tl.store(out_row + cols, out.to(out_dtype), mask=mask, eviction_policy="evict_first")
        else:
            tl.store(out_row + cols, out.to(out_dtype), mask=mask)


@triton.jit
def _silu_mul_persist_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride_xm,
    stride_om,
    n_tiles: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
    USE_EXP2: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    offs_n = tl.arange(0, BLOCK_N)
    out_dtype = out_ptr.dtype.element_ty

    row = pid
    M64 = M.to(tl.int64)
    while row < M64:
        x_row = x_ptr + row * stride_xm
        out_row = out_ptr + row * stride_om
        for tile in tl.static_range(0, n_tiles):
            cols = tile * BLOCK_N + offs_n
            if EVEN_N:
                if EVICT_FIRST:
                    g = tl.load(x_row + cols, eviction_policy="evict_first").to(tl.float32)
                    u = tl.load(x_row + N + cols, eviction_policy="evict_first")
                else:
                    g = tl.load(x_row + cols).to(tl.float32)
                    u = tl.load(x_row + N + cols)
                if USE_EXP2:
                    sig = 1.0 / (1.0 + tl.exp2(-g * 1.4426950408889634))
                else:
                    sig = tl.sigmoid(g)
                out = (g * sig) * u.to(tl.float32)
                if EVICT_FIRST:
                    tl.store(out_row + cols, out.to(out_dtype), eviction_policy="evict_first")
                else:
                    tl.store(out_row + cols, out.to(out_dtype))
            else:
                mask = cols < N
                if EVICT_FIRST:
                    g = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                    u = tl.load(x_row + N + cols, mask=mask, other=0.0, eviction_policy="evict_first")
                else:
                    g = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
                    u = tl.load(x_row + N + cols, mask=mask, other=0.0)
                if USE_EXP2:
                    sig = 1.0 / (1.0 + tl.exp2(-g * 1.4426950408889634))
                else:
                    sig = tl.sigmoid(g)
                out = (g * sig) * u.to(tl.float32)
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

        ws_bytes = M * (last_dim + N) * x.element_size()
        is_large = ws_bytes > EVICT_THRESHOLD_MB * 1024 * 1024
        evict_first = (USE_EVICT_LARGE != 0) and is_large

        if M <= 4:
            bn = SMALL_BLOCK_N
            nw = SMALL_NUM_WARPS
        elif is_large:
            bn = LARGE_BLOCK_N
            nw = LARGE_NUM_WARPS
        else:
            bn = BLOCK_N
            nw = NUM_WARPS

        if N % bn != 0:
            if N % 512 == 0 and bn > 512:
                bn = 512
            elif N % 256 == 0:
                bn = 256

        even_n = (N % bn == 0)
        n_tiles = (N + bn - 1) // bn
        use_exp2 = (USE_EXP2_SIG != 0)

        if USE_PERSIST != 0 and M > 96 * PERSIST_FACTOR and n_tiles <= 4:
            grid = (96 * PERSIST_FACTOR,)
            _silu_mul_persist_kernel[grid](
                x_2d,
                out.view(M, N),
                M,
                N,
                x_2d.stride(0),
                N,
                n_tiles=n_tiles,
                BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                USE_EXP2=use_exp2,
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
                USE_EXP2=use_exp2,
                num_warps=nw,
                num_stages=NUM_STAGES,
            )
        return out
