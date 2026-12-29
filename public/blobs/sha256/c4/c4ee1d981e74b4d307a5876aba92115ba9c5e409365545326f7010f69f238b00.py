import torch
import torch.nn as nn
import triton
import triton.language as tl


BLOCK_N = 1024
BLOCK_M = 4
NUM_WARPS = 4
NUM_STAGES = 1
USE_EVICT = 1
EVICT_THRESHOLD_MB = 54
USE_EXP2 = 1


@triton.jit
def _silu_mul_multirow_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride_xm,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
    USE_EXP2: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    row_base = pid_m * BLOCK_M
    cols = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    out_dtype = out_ptr.dtype.element_ty
    LOG2E: tl.constexpr = 1.4426950408889634

    for r in tl.static_range(0, BLOCK_M):
        row = row_base + r
        if row < M:
            x_row = x_ptr + row * stride_xm
            out_row = out_ptr + row * stride_om
            if EVEN_N:
                if EVICT_FIRST:
                    g = tl.load(x_row + cols, eviction_policy="evict_first").to(tl.float32)
                    u = tl.load(x_row + N + cols, eviction_policy="evict_first")
                else:
                    g = tl.load(x_row + cols).to(tl.float32)
                    u = tl.load(x_row + N + cols)
                if USE_EXP2:
                    sig = 1.0 / (1.0 + tl.exp2(-g * LOG2E))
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
                    sig = 1.0 / (1.0 + tl.exp2(-g * LOG2E))
                else:
                    sig = tl.sigmoid(g)
                out = (g * sig) * u.to(tl.float32)
                if EVICT_FIRST:
                    tl.store(out_row + cols, out.to(out_dtype), mask=mask, eviction_policy="evict_first")
                else:
                    tl.store(out_row + cols, out.to(out_dtype), mask=mask)


@triton.jit
def _silu_mul_small_kernel(
    x_ptr,
    out_ptr,
    N,
    stride_xm,
    stride_om,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    x_row = x_ptr + row * stride_xm
    out_row = out_ptr + row * stride_om
    out_dtype = out_ptr.dtype.element_ty
    if EVEN_N:
        g = tl.load(x_row + cols).to(tl.float32)
        u = tl.load(x_row + N + cols)
        out = (g * tl.sigmoid(g)) * u.to(tl.float32)
        tl.store(out_row + cols, out.to(out_dtype))
    else:
        mask = cols < N
        g = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(x_row + N + cols, mask=mask, other=0.0)
        out = (g * tl.sigmoid(g)) * u.to(tl.float32)
        tl.store(out_row + cols, out.to(out_dtype), mask=mask)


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
            bn = 256
            even_n = (N % bn == 0)
            n_tiles = (N + bn - 1) // bn
            _silu_mul_small_kernel[(M, n_tiles)](
                x_2d,
                out.view(M, N),
                N,
                x_2d.stride(0),
                N,
                BLOCK_N=bn,
                EVEN_N=even_n,
                num_warps=2,
                num_stages=1,
            )
            return out

        bn = BLOCK_N
        if N % bn != 0:
            if N % 512 == 0 and bn > 512:
                bn = 512
            elif N % 256 == 0:
                bn = 256

        even_n = (N % bn == 0)
        n_tiles = (N + bn - 1) // bn
        ws_bytes = M * (last_dim + N) * x.element_size()
        evict_first = (USE_EVICT != 0) and (ws_bytes > EVICT_THRESHOLD_MB * 1024 * 1024)
        bm = BLOCK_M if M >= BLOCK_M * 96 else 1
        grid_m = (M + bm - 1) // bm

        _silu_mul_multirow_kernel[(grid_m, n_tiles)](
            x_2d,
            out.view(M, N),
            M,
            N,
            x_2d.stride(0),
            N,
            BLOCK_M=bm,
            BLOCK_N=bn,
            EVEN_N=even_n,
            EVICT_FIRST=evict_first,
            USE_EXP2=(USE_EXP2 != 0),
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
        return out
