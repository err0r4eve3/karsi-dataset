import torch
import torch.nn as nn
import triton
import triton.language as tl

# Top-level tunable knobs for campaign sweep
NW_SMALL = 1
NW_MED = 1
NW_LARGE = 1
BLOCK_N_MED = 256
BLOCK_N_LARGE = 256
PERSISTENT_MULT = 16
NUM_STAGES = 2
CACHE_EVICT_LARGE = 1


@triton.jit
def _silu_and_mul_aligned_256_kernel(
    x_ptr,
    out_ptr,
    N: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_per_row: tl.constexpr = N // BLOCK_N
    row = pid // tiles_per_row
    col_tile = pid - row * tiles_per_row
    offs = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK_N), BLOCK_N)

    x_row_ptr = x_ptr + row * ROW_STRIDE
    out_row_ptr = out_ptr + row * N

    if EVICT_FIRST:
        g = tl.load(x_row_ptr + offs, eviction_policy="evict_first")
        u = tl.load(x_row_ptr + N + offs, eviction_policy="evict_first")
    else:
        g = tl.load(x_row_ptr + offs)
        u = tl.load(x_row_ptr + N + offs)

    g_f32 = g.to(tl.float32)
    sig = tl.sigmoid(g_f32)
    act = (g_f32 * sig).to(g.dtype)
    out = (act.to(tl.float32) * u.to(tl.float32)).to(g.dtype)

    if EVICT_FIRST:
        tl.store(out_row_ptr + offs, out, eviction_policy="evict_first")
    else:
        tl.store(out_row_ptr + offs, out)


@triton.jit
def _silu_and_mul_persistent_kernel(
    x_ptr,
    out_ptr,
    total_tiles,
    N: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_per_row: tl.constexpr = N // BLOCK_N
    offs_base = tl.arange(0, BLOCK_N)

    tile_id = pid
    while tile_id < total_tiles:
        row = tile_id // tiles_per_row
        col_tile = tile_id - row * tiles_per_row
        offs = col_tile * BLOCK_N + offs_base
        offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK_N), BLOCK_N)

        x_row_ptr = x_ptr + row * ROW_STRIDE
        out_row_ptr = out_ptr + row * N

        if EVICT_FIRST:
            g = tl.load(x_row_ptr + offs, eviction_policy="evict_first")
            u = tl.load(x_row_ptr + N + offs, eviction_policy="evict_first")
        else:
            g = tl.load(x_row_ptr + offs)
            u = tl.load(x_row_ptr + N + offs)

        g_f32 = g.to(tl.float32)
        sig = tl.sigmoid(g_f32)
        act = (g_f32 * sig).to(g.dtype)
        out = (act.to(tl.float32) * u.to(tl.float32)).to(g.dtype)

        if EVICT_FIRST:
            tl.store(out_row_ptr + offs, out, eviction_policy="evict_first")
        else:
            tl.store(out_row_ptr + offs, out)

        tile_id += NUM_CTAS


@triton.jit
def _silu_and_mul_single_row_kernel(
    x_ptr,
    out_ptr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    g = tl.load(x_ptr + offs, mask=mask, other=0.0)
    u = tl.load(x_ptr + N + offs, mask=mask, other=0.0)
    g_f32 = g.to(tl.float32)
    sig = tl.sigmoid(g_f32)
    act = (g_f32 * sig).to(g.dtype)
    out = (act.to(tl.float32) * u.to(tl.float32)).to(g.dtype)
    tl.store(out_ptr + offs, out, mask=mask)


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
        self._aligned_cache = {}
        self._persist_cache = {}
        self._single_cache = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last_dim = x.shape[-1]
        if last_dim < 2:
            out = torch.empty_like(x)
            n = x.numel()
            if n == 0:
                return out
            xc = x if x.is_contiguous() else x.contiguous()
            _silu_only_kernel[(triton.cdiv(n, 256),)](xc, out, n, BLOCK_N=256, num_warps=4)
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

        if M == 1 and N <= 4096:
            block_n = triton.next_power_of_2(N)
            nw = max(1, min(8, block_n // 256))
            key = (N, block_n, nw, x2d.dtype, x2d.device.index)
            entry = self._single_cache.get(key)
            if entry is None:
                ck = _silu_and_mul_single_row_kernel.warmup(
                    x2d, out, N=N, BLOCK_N=block_n, grid=(1,), num_warps=nw, num_stages=1
                )
                entry = (ck.run, ck.function, ck.packed_metadata)
                self._single_cache[key] = entry
            run, fn, meta = entry
            stream = torch.cuda.current_stream(x2d.device).cuda_stream
            run(1, 1, 1, stream, fn, meta, None, None, None, x2d, out, None)
        elif ws_bytes >= 54 * 1024 * 1024 and (N % BLOCK_N_LARGE == 0):
            total_tiles = M * (N // BLOCK_N_LARGE)
            num_ctas = 96 * PERSISTENT_MULT
            if total_tiles < num_ctas:
                num_ctas = total_tiles
            key = (N, row_stride, BLOCK_N_LARGE, num_ctas, CACHE_EVICT_LARGE, NW_LARGE, NUM_STAGES, x2d.dtype, x2d.device.index)
            entry = self._persist_cache.get(key)
            if entry is None:
                ck = _silu_and_mul_persistent_kernel.warmup(
                    x2d,
                    out,
                    total_tiles,
                    N=N,
                    ROW_STRIDE=row_stride,
                    BLOCK_N=BLOCK_N_LARGE,
                    NUM_CTAS=num_ctas,
                    EVICT_FIRST=CACHE_EVICT_LARGE,
                    grid=(1,),
                    num_warps=NW_LARGE,
                    num_stages=NUM_STAGES,
                )
                entry = (ck.run, ck.function, ck.packed_metadata)
                self._persist_cache[key] = entry
            run, fn, meta = entry
            stream = torch.cuda.current_stream(x2d.device).cuda_stream
            run(num_ctas, 1, 1, stream, fn, meta, None, None, None, x2d, out, total_tiles, None)
        elif N % BLOCK_N_MED == 0:
            grid_x = M * (N // BLOCK_N_MED)
            nw = NW_SMALL if ws_bytes < 512 * 1024 else NW_MED
            # Keep 128-bit vectorization: 8 bf16/thread -> max warps = BLOCK_N / 256
            max_nw = max(1, BLOCK_N_MED // 256)
            nw_eff = min(nw, max_nw) if BLOCK_N_MED >= 256 else nw
            key = (N, row_stride, BLOCK_N_MED, 0, nw_eff, NUM_STAGES, x2d.dtype, x2d.device.index)
            entry = self._aligned_cache.get(key)
            if entry is None:
                ck = _silu_and_mul_aligned_256_kernel.warmup(
                    x2d,
                    out,
                    N=N,
                    ROW_STRIDE=row_stride,
                    BLOCK_N=BLOCK_N_MED,
                    EVICT_FIRST=0,
                    grid=(1,),
                    num_warps=nw_eff,
                    num_stages=NUM_STAGES,
                )
                entry = (ck.run, ck.function, ck.packed_metadata)
                self._aligned_cache[key] = entry
            run, fn, meta = entry
            stream = torch.cuda.current_stream(x2d.device).cuda_stream
            run(grid_x, 1, 1, stream, fn, meta, None, None, None, x2d, out, None)
        elif N % 256 == 0:
            block_n = 256
            grid_x = M * (N // block_n)
            evict = CACHE_EVICT_LARGE if ws_bytes >= 54 * 1024 * 1024 else 0
            key = (N, row_stride, block_n, evict, 1, NUM_STAGES, x2d.dtype, x2d.device.index)
            entry = self._aligned_cache.get(key)
            if entry is None:
                ck = _silu_and_mul_aligned_256_kernel.warmup(
                    x2d,
                    out,
                    N=N,
                    ROW_STRIDE=row_stride,
                    BLOCK_N=block_n,
                    EVICT_FIRST=evict,
                    grid=(1,),
                    num_warps=1,
                    num_stages=NUM_STAGES,
                )
                entry = (ck.run, ck.function, ck.packed_metadata)
                self._aligned_cache[key] = entry
            run, fn, meta = entry
            stream = torch.cuda.current_stream(x2d.device).cuda_stream
            run(grid_x, 1, 1, stream, fn, meta, None, None, None, x2d, out, None)
        else:
            grid = (M, triton.cdiv(N, 512))
            _silu_and_mul_generic_kernel[grid](x2d, out, M, N, row_stride, BLOCK_N=512, num_warps=4)

        if len(orig_shape) == 2:
            return out
        return out.view(*orig_shape[:-1], N)
