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
    N: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVICT_LARGE: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_per_row: tl.constexpr = N // BLOCK_N
    row = pid // tiles_per_row
    col_tile = pid - row * tiles_per_row
    offs = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK_N), BLOCK_N)

    x_row_ptr = x_ptr + row * ROW_STRIDE
    out_row_ptr = out_ptr + row * N

    if EVICT_LARGE:
        g = tl.load(x_row_ptr + offs, eviction_policy="evict_first")
        u = tl.load(x_row_ptr + N + offs, eviction_policy="evict_first")
    else:
        g = tl.load(x_row_ptr + offs)
        u = tl.load(x_row_ptr + N + offs)

    g_f32 = g.to(tl.float32)
    sig = tl.sigmoid(g_f32)
    act = (g_f32 * sig).to(g.dtype)
    out = (act.to(tl.float32) * u.to(tl.float32)).to(g.dtype)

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
    sig = tl.sigmoid(g_f32)
    act = (g_f32 * sig).to(g.dtype)
    out = (act.to(tl.float32) * u.to(tl.float32)).to(g.dtype)

    tl.store(out_row_ptr + offs, out, mask=mask)


@triton.jit
def _silu_only_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < n_elements
    g = tl.load(x_ptr + offs, mask=mask, other=0.0)
    g_f32 = g.to(tl.float32)
    sig = tl.sigmoid(g_f32)
    tl.store(out_ptr + offs, (g_f32 * sig).to(g.dtype), mask=mask)


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._launch_cache = {}
        self._use_fast_launch = None

    def _get_or_warmup(self, x2d, out, N, row_stride, block_n, evict, nw, ns):
        key = (N, row_stride, block_n, evict, nw, ns, x2d.dtype, x2d.device.index)
        entry = self._launch_cache.get(key)
        if entry is not None:
            return entry
        ck = _silu_and_mul_aligned_kernel.warmup(
            x2d,
            out,
            N=N,
            ROW_STRIDE=row_stride,
            BLOCK_N=block_n,
            EVICT_LARGE=evict,
            grid=(1,),
            num_warps=nw,
            num_stages=ns,
        )
        entry = (ck.run, ck.function, ck.packed_metadata)
        self._launch_cache[key] = entry
        return entry

    def _launch_aligned(self, x2d, out, grid_x, N, row_stride, block_n, evict, nw, ns):
        if self._use_fast_launch is not False:
            try:
                run, fn, meta = self._get_or_warmup(x2d, out, N, row_stride, block_n, evict, nw, ns)
                stream = torch.cuda.current_stream(x2d.device).cuda_stream
                run(grid_x, 1, 1, stream, fn, meta, None, None, None, x2d, out, None)
                self._use_fast_launch = True
                return
            except TypeError:
                self._use_fast_launch = False
        _silu_and_mul_aligned_kernel[(grid_x,)](
            x2d,
            out,
            N=N,
            ROW_STRIDE=row_stride,
            BLOCK_N=block_n,
            EVICT_LARGE=evict,
            num_warps=nw,
            num_stages=ns,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last_dim = x.shape[-1]
        if last_dim < 2:
            out = torch.empty_like(x)
            n = x.numel()
            if n == 0:
                return out
            xc = x if x.is_contiguous() else x.contiguous()
            grid = (triton.cdiv(n, 256),)
            _silu_only_kernel[grid](xc, out, n, BLOCK_N=256, num_warps=4)
            return out

        N = last_dim // 2
        orig_shape = x.shape
        x2d = x if (x.is_contiguous() and x.dim() == 2) else x.contiguous().view(-1, last_dim)
        M = x2d.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        if M == 0 or N == 0:
            return out.view(*orig_shape[:-1], N)

        row_stride = x2d.stride(0)
        ws_bytes = 3 * M * N * x.element_size()

        if ws_bytes < 512 * 1024 and (N % BLOCK_SMALL == 0):
            self._launch_aligned(x2d, out, M * (N // BLOCK_SMALL), N, row_stride, BLOCK_SMALL, 0, NW_SMALL, NUM_STAGES)
        elif ws_bytes < 54 * 1024 * 1024 and (N % BLOCK_MED == 0):
            self._launch_aligned(x2d, out, M * (N // BLOCK_MED), N, row_stride, BLOCK_MED, 0, NW_MED, NUM_STAGES)
        elif ws_bytes >= 54 * 1024 * 1024 and (N % BLOCK_LARGE == 0):
            self._launch_aligned(
                x2d, out, M * (N // BLOCK_LARGE), N, row_stride, BLOCK_LARGE, CACHE_EVICT_LARGE, NW_LARGE, NUM_STAGES
            )
        else:
            block_n = 256 if (N % 256 == 0) else 0
            if block_n:
                evict = CACHE_EVICT_LARGE if ws_bytes >= 54 * 1024 * 1024 else 0
                nw = NW_LARGE if ws_bytes >= 54 * 1024 * 1024 else NW_MED
                self._launch_aligned(x2d, out, M * (N // block_n), N, row_stride, block_n, evict, nw, NUM_STAGES)
            else:
                grid = (M, triton.cdiv(N, 512))
                _silu_and_mul_generic_kernel[grid](
                    x2d,
                    out,
                    M,
                    N,
                    row_stride,
                    BLOCK_N=512,
                    num_warps=4,
                )

        if len(orig_shape) == 2:
            return out
        return out.view(*orig_shape[:-1], N)
