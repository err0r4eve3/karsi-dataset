import torch
import torch.nn as nn
import triton
import triton.language as tl

# Top-level tunable knobs for campaign sweep
BLOCK_SMALL = 256
NW_SMALL = 4

BLOCK_MED = 512
NW_MED = 4

BLOCK_LARGE = 1024
NW_LARGE = 8

NUM_STAGES = 2
CACHE_EVICT_LARGE = 1


@triton.jit
def _silu_and_mul_aligned_kernel(
    x_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LOG2E: tl.constexpr,
    EVICT_LARGE: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_per_row: tl.constexpr = N // BLOCK_N
    row = pid // tiles_per_row
    col_tile = pid - row * tiles_per_row
    offs = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)

    x_row_ptr = x_ptr + row * ROW_STRIDE
    out_row_ptr = out_ptr + row * N

    if EVICT_LARGE:
        g = tl.load(x_row_ptr + offs, eviction_policy="evict_first")
        u = tl.load(x_row_ptr + N + offs, eviction_policy="evict_first")
    else:
        g = tl.load(x_row_ptr + offs)
        u = tl.load(x_row_ptr + N + offs)

    g_f32 = g.to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp2(-g_f32 * LOG2E))
    act = (g_f32 * sig).to(g.dtype)
    out = act * u

    if EVICT_LARGE:
        tl.store(out_row_ptr + offs, out, eviction_policy="evict_first")
    else:
        tl.store(out_row_ptr + offs, out)


@triton.jit
def _silu_and_mul_generic_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    row_stride,
    BLOCK_N: tl.constexpr,
    LOG2E: tl.constexpr,
):
    row = tl.program_id(0)
    col_tile = tl.program_id(1)
    offs = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    x_row_ptr = x_ptr + row * row_stride
    out_row_ptr = out_ptr + row * N

    g = tl.load(x_row_ptr + offs, mask=mask, other=0.0)
    u = tl.load(x_row_ptr + N + offs, mask=mask, other=0.0)

    g_f32 = g.to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp2(-g_f32 * LOG2E))
    act = (g_f32 * sig).to(g.dtype)
    out = act * u

    tl.store(out_row_ptr + offs, out, mask=mask)


@triton.jit
def _silu_only_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_N: tl.constexpr,
    LOG2E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < n_elements
    g = tl.load(x_ptr + offs, mask=mask, other=0.0)
    g_f32 = g.to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp2(-g_f32 * LOG2E))
    tl.store(out_ptr + offs, (g_f32 * sig).to(g.dtype), mask=mask)


_LOG2E = 1.4426950408889634


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last_dim = x.shape[-1]
        if last_dim < 2:
            out = torch.empty_like(x)
            n = x.numel()
            if n == 0:
                return out
            xc = x if x.is_contiguous() else x.contiguous()
            grid = (triton.cdiv(n, 256),)
            _silu_only_kernel[grid](xc, out, n, BLOCK_N=256, LOG2E=_LOG2E, num_warps=4)
            return out

        N = last_dim // 2
        orig_shape = x.shape
        x2d = x if (x.is_contiguous() and x.dim() == 2) else x.contiguous().view(-1, last_dim)
        M = x2d.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        if M == 0 or N == 0:
            return out.view(*orig_shape[:-1], N)

        row_stride = x2d.stride(0)
        # Estimate working set bytes: read 2*M*N + write M*N = 3*M*N elements
        ws_bytes = 3 * M * N * x.element_size()

        if ws_bytes < 512 * 1024 and (N % BLOCK_SMALL == 0):
            grid = (M * (N // BLOCK_SMALL),)
            _silu_and_mul_aligned_kernel[grid](
                x2d,
                out,
                M,
                N=N,
                ROW_STRIDE=row_stride,
                BLOCK_N=BLOCK_SMALL,
                LOG2E=_LOG2E,
                EVICT_LARGE=0,
                num_warps=NW_SMALL,
                num_stages=NUM_STAGES,
            )
        elif ws_bytes < 54 * 1024 * 1024 and (N % BLOCK_MED == 0):
            grid = (M * (N // BLOCK_MED),)
            _silu_and_mul_aligned_kernel[grid](
                x2d,
                out,
                M,
                N=N,
                ROW_STRIDE=row_stride,
                BLOCK_N=BLOCK_MED,
                LOG2E=_LOG2E,
                EVICT_LARGE=0,
                num_warps=NW_MED,
                num_stages=NUM_STAGES,
            )
        elif ws_bytes >= 54 * 1024 * 1024 and (N % BLOCK_LARGE == 0):
            grid = (M * (N // BLOCK_LARGE),)
            _silu_and_mul_aligned_kernel[grid](
                x2d,
                out,
                M,
                N=N,
                ROW_STRIDE=row_stride,
                BLOCK_N=BLOCK_LARGE,
                LOG2E=_LOG2E,
                EVICT_LARGE=CACHE_EVICT_LARGE,
                num_warps=NW_LARGE,
                num_stages=NUM_STAGES,
            )
        else:
            # Generic aligned-friendly fallback (still Triton!)
            block_n = 256 if (N % 256 == 0) else 1024
            if N % block_n == 0:
                grid = (M * (N // block_n),)
                evict = 1 if (ws_bytes >= 54 * 1024 * 1024 and CACHE_EVICT_LARGE) else 0
                _silu_and_mul_aligned_kernel[grid](
                    x2d,
                    out,
                    M,
                    N=N,
                    ROW_STRIDE=row_stride,
                    BLOCK_N=block_n,
                    LOG2E=_LOG2E,
                    EVICT_LARGE=evict,
                    num_warps=4,
                    num_stages=NUM_STAGES,
                )
            else:
                grid = (M, triton.cdiv(N, 512))
                _silu_and_mul_generic_kernel[grid](
                    x2d,
                    out,
                    M,
                    N,
                    row_stride,
                    BLOCK_N=512,
                    LOG2E=_LOG2E,
                    num_warps=4,
                )

        if len(orig_shape) == 2:
            return out
        return out.view(*orig_shape[:-1], N)
