# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM).
import torch
import torch.nn as nn
import triton
import triton.language as tl

# --- Specialist v0 (silu-r2-s0004) ---
SPEC_V0_BLOCK_N: int = 512
SPEC_V0_NUM_WARPS: int = 4
SPEC_V0_NUM_STAGES: int = 1
SPEC_V0_SMALL_BLOCK_N: int = 256
SPEC_V0_SMALL_NUM_WARPS: int = 2
SPEC_V0_LARGE_BLOCK_N: int = 1024
SPEC_V0_LARGE_NUM_WARPS: int = 8
SPEC_V0_PERSIST_FACTOR: int = 8
SPEC_V0_USE_EVICT_LARGE: int = 1
SPEC_V0_USE_PERSIST: int = 0
SPEC_V0_USE_EXP2_SIG: int = 0
SPEC_V0_EVICT_THRESHOLD_MB: int = 54


@triton.jit
def spec_v0_silu_mul_2d_kernel(
    x_ptr,
    out_ptr,
    N,
    stride_xm,
    stride_om,
    SPEC_V0_BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
    USE_EXP2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * SPEC_V0_BLOCK_N + tl.arange(0, SPEC_V0_BLOCK_N)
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
def spec_v0_silu_mul_persist_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride_xm,
    stride_om,
    n_tiles: tl.constexpr,
    SPEC_V0_BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
    USE_EXP2: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    offs_n = tl.arange(0, SPEC_V0_BLOCK_N)
    out_dtype = out_ptr.dtype.element_ty

    row = pid
    M64 = M.to(tl.int64)
    while row < M64:
        x_row = x_ptr + row * stride_xm
        out_row = out_ptr + row * stride_om
        for tile in tl.static_range(0, n_tiles):
            cols = tile * SPEC_V0_BLOCK_N + offs_n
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
def spec_v0_silu_1d_fallback_kernel(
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


class BucketVariant0Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        last_dim = orig_shape[-1]
        if last_dim < 2:
            out = torch.empty_like(x)
            n_el = x.numel()
            spec_v0_silu_1d_fallback_kernel[(triton.cdiv(n_el, 256),)](x, out, n_el, BLOCK_SIZE=256)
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
        is_large = ws_bytes > SPEC_V0_EVICT_THRESHOLD_MB * 1024 * 1024
        evict_first = (SPEC_V0_USE_EVICT_LARGE != 0) and is_large

        if M <= 4:
            bn = SPEC_V0_SMALL_BLOCK_N
            nw = SPEC_V0_SMALL_NUM_WARPS
        elif is_large:
            bn = SPEC_V0_LARGE_BLOCK_N
            nw = SPEC_V0_LARGE_NUM_WARPS
        else:
            bn = SPEC_V0_BLOCK_N
            nw = SPEC_V0_NUM_WARPS

        if N % bn != 0:
            if N % 512 == 0 and bn > 512:
                bn = 512
            elif N % 256 == 0:
                bn = 256

        even_n = (N % bn == 0)
        n_tiles = (N + bn - 1) // bn
        use_exp2 = (SPEC_V0_USE_EXP2_SIG != 0)

        if SPEC_V0_USE_PERSIST != 0 and M > 96 * SPEC_V0_PERSIST_FACTOR and n_tiles <= 4:
            grid = (96 * SPEC_V0_PERSIST_FACTOR,)
            spec_v0_silu_mul_persist_kernel[grid](
                x_2d,
                out.view(M, N),
                M,
                N,
                x_2d.stride(0),
                N,
                n_tiles=n_tiles,
                SPEC_V0_BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                USE_EXP2=use_exp2,
                num_warps=nw,
                num_stages=SPEC_V0_NUM_STAGES,
            )
        else:
            spec_v0_silu_mul_2d_kernel[(M, n_tiles)](
                x_2d,
                out.view(M, N),
                N,
                x_2d.stride(0),
                N,
                SPEC_V0_BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                USE_EXP2=use_exp2,
                num_warps=nw,
                num_stages=SPEC_V0_NUM_STAGES,
            )
        return out

# --- Specialist v1 (silu-r2-s0008) ---
SPEC_V1_BLOCK_N = 1024
SPEC_V1_NUM_WARPS = 8
SPEC_V1_NUM_STAGES = 1
SPEC_V1_PERSIST_FACTOR = 8
SPEC_V1_EVICT_THRESHOLD_MB = 54
SPEC_V1_USE_EVICT = 1


@triton.jit
def spec_v1_silu_mul_lowreg_persist_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride_xm,
    stride_om,
    n_tiles: tl.constexpr,
    SPEC_V1_BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    offs_n = tl.arange(0, SPEC_V1_BLOCK_N)
    out_dtype = out_ptr.dtype.element_ty
    LOG2E: tl.constexpr = 1.4426950408889634

    row = pid
    M64 = M.to(tl.int64)
    while row < M64:
        x_row = x_ptr + row * stride_xm
        out_row = out_ptr + row * stride_om
        for tile in tl.static_range(0, n_tiles):
            cols = tile * SPEC_V1_BLOCK_N + offs_n
            if EVEN_N:
                if EVICT_FIRST:
                    g = tl.load(x_row + cols, eviction_policy="evict_first").to(tl.float32)
                    u = tl.load(x_row + N + cols, eviction_policy="evict_first")
                else:
                    g = tl.load(x_row + cols).to(tl.float32)
                    u = tl.load(x_row + N + cols)
                sig = 1.0 / (1.0 + tl.exp2(-g * LOG2E))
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
                sig = 1.0 / (1.0 + tl.exp2(-g * LOG2E))
                out = (g * sig) * u.to(tl.float32)
                if EVICT_FIRST:
                    tl.store(out_row + cols, out.to(out_dtype), mask=mask, eviction_policy="evict_first")
                else:
                    tl.store(out_row + cols, out.to(out_dtype), mask=mask)
        row += num_progs


@triton.jit
def spec_v1_silu_mul_direct_kernel(
    x_ptr,
    out_ptr,
    N,
    stride_xm,
    stride_om,
    SPEC_V1_BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * SPEC_V1_BLOCK_N + tl.arange(0, SPEC_V1_BLOCK_N)
    x_row = x_ptr + row * stride_xm
    out_row = out_ptr + row * stride_om
    out_dtype = out_ptr.dtype.element_ty
    LOG2E: tl.constexpr = 1.4426950408889634

    if EVEN_N:
        if EVICT_FIRST:
            g = tl.load(x_row + cols, eviction_policy="evict_first").to(tl.float32)
            u = tl.load(x_row + N + cols, eviction_policy="evict_first")
        else:
            g = tl.load(x_row + cols).to(tl.float32)
            u = tl.load(x_row + N + cols)
        sig = 1.0 / (1.0 + tl.exp2(-g * LOG2E))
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
        sig = 1.0 / (1.0 + tl.exp2(-g * LOG2E))
        out = (g * sig) * u.to(tl.float32)
        if EVICT_FIRST:
            tl.store(out_row + cols, out.to(out_dtype), mask=mask, eviction_policy="evict_first")
        else:
            tl.store(out_row + cols, out.to(out_dtype), mask=mask)


@triton.jit
def spec_v1_silu_1d_fallback_kernel(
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


class BucketVariant1Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        last_dim = orig_shape[-1]
        if last_dim < 2:
            out = torch.empty_like(x)
            n_el = x.numel()
            spec_v1_silu_1d_fallback_kernel[(triton.cdiv(n_el, 256),)](x, out, n_el, BLOCK_SIZE=256)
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
        evict_first = (SPEC_V1_USE_EVICT != 0) and (ws_bytes > SPEC_V1_EVICT_THRESHOLD_MB * 1024 * 1024)

        bn = SPEC_V1_BLOCK_N
        if N % bn != 0:
            if N % 512 == 0 and bn > 512:
                bn = 512
            elif N % 256 == 0:
                bn = 256
        # Keep 4 elems/thread (bn // 128 warps) for low VGPR pressure & high occupancy
        nw = max(2, min(8, bn // 128))
        even_n = (N % bn == 0)
        n_tiles = (N + bn - 1) // bn

        if M > 96 * SPEC_V1_PERSIST_FACTOR and n_tiles <= 4:
            grid = (96 * SPEC_V1_PERSIST_FACTOR,)
            spec_v1_silu_mul_lowreg_persist_kernel[grid](
                x_2d,
                out.view(M, N),
                M,
                N,
                x_2d.stride(0),
                N,
                n_tiles=n_tiles,
                SPEC_V1_BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                num_warps=nw,
                num_stages=SPEC_V1_NUM_STAGES,
            )
        else:
            spec_v1_silu_mul_direct_kernel[(M, n_tiles)](
                x_2d,
                out.view(M, N),
                N,
                x_2d.stride(0),
                N,
                SPEC_V1_BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                num_warps=nw,
                num_stages=SPEC_V1_NUM_STAGES,
            )
        return out

# --- Specialist v2 (silu-r2-s0005) ---
SPEC_V2_BLOCK_N = 1024
SPEC_V2_NUM_WARPS = 4
SPEC_V2_NUM_STAGES = 2
SPEC_V2_SMALL_BLOCK_N = 256
SPEC_V2_SMALL_NUM_WARPS = 2
SPEC_V2_PERSIST_FACTOR = 4
SPEC_V2_USE_EVICT_LARGE = 1
SPEC_V2_USE_PERSIST = 1
SPEC_V2_VEC_8 = 1
SPEC_V2_EVICT_THRESHOLD_MB = 54


@triton.jit
def spec_v2_silu_mul_2d_kernel(
    x_ptr,
    out_ptr,
    N,
    stride_xm,
    stride_om,
    SPEC_V2_BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * SPEC_V2_BLOCK_N + tl.arange(0, SPEC_V2_BLOCK_N)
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
        out = (g * tl.sigmoid(g)) * u.to(tl.float32)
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
        out = (g * tl.sigmoid(g)) * u.to(tl.float32)
        if EVICT_FIRST:
            tl.store(out_row + cols, out.to(out_dtype), mask=mask, eviction_policy="evict_first")
        else:
            tl.store(out_row + cols, out.to(out_dtype), mask=mask)


@triton.jit
def spec_v2_silu_mul_persist_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride_xm,
    stride_om,
    n_tiles: tl.constexpr,
    SPEC_V2_BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    offs_n = tl.arange(0, SPEC_V2_BLOCK_N)
    out_dtype = out_ptr.dtype.element_ty

    row = pid
    M64 = M.to(tl.int64)
    while row < M64:
        x_row = x_ptr + row * stride_xm
        out_row = out_ptr + row * stride_om
        for tile in tl.static_range(0, n_tiles):
            cols = tile * SPEC_V2_BLOCK_N + offs_n
            if EVEN_N:
                if EVICT_FIRST:
                    g = tl.load(x_row + cols, eviction_policy="evict_first").to(tl.float32)
                    u = tl.load(x_row + N + cols, eviction_policy="evict_first")
                else:
                    g = tl.load(x_row + cols).to(tl.float32)
                    u = tl.load(x_row + N + cols)
                out = (g * tl.sigmoid(g)) * u.to(tl.float32)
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
                out = (g * tl.sigmoid(g)) * u.to(tl.float32)
                if EVICT_FIRST:
                    tl.store(out_row + cols, out.to(out_dtype), mask=mask, eviction_policy="evict_first")
                else:
                    tl.store(out_row + cols, out.to(out_dtype), mask=mask)
        row += num_progs


@triton.jit
def spec_v2_silu_1d_fallback_kernel(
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


class BucketVariant2Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        last_dim = orig_shape[-1]
        if last_dim < 2:
            out = torch.empty_like(x)
            n_el = x.numel()
            spec_v2_silu_1d_fallback_kernel[(triton.cdiv(n_el, 256),)](x, out, n_el, BLOCK_SIZE=256)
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
        evict_first = (SPEC_V2_USE_EVICT_LARGE != 0) and (ws_bytes > SPEC_V2_EVICT_THRESHOLD_MB * 1024 * 1024)

        if M <= 4:
            bn = SPEC_V2_SMALL_BLOCK_N
            nw = SPEC_V2_SMALL_NUM_WARPS
        else:
            bn = SPEC_V2_BLOCK_N
            if N % bn != 0:
                if N % 512 == 0 and bn > 512:
                    bn = 512
                elif N % 256 == 0:
                    bn = 256
            if SPEC_V2_VEC_8 != 0:
                nw = max(1, bn // 256)
            else:
                nw = SPEC_V2_NUM_WARPS

        even_n = (N % bn == 0)
        n_tiles = (N + bn - 1) // bn

        if SPEC_V2_USE_PERSIST != 0 and M > 96 * SPEC_V2_PERSIST_FACTOR and n_tiles <= 4:
            grid = (96 * SPEC_V2_PERSIST_FACTOR,)
            spec_v2_silu_mul_persist_kernel[grid](
                x_2d,
                out.view(M, N),
                M,
                N,
                x_2d.stride(0),
                N,
                n_tiles=n_tiles,
                SPEC_V2_BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                num_warps=nw,
                num_stages=SPEC_V2_NUM_STAGES,
            )
        else:
            spec_v2_silu_mul_2d_kernel[(M, n_tiles)](
                x_2d,
                out.view(M, N),
                N,
                x_2d.stride(0),
                N,
                SPEC_V2_BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                num_warps=nw,
                num_stages=SPEC_V2_NUM_STAGES,
            )
        return out

# --- Specialist v3 (silu-r2-s0006) ---
# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM).

# --- Specialist v0 (silu-r2-s0005) ---
SPEC_V3_SPEC_V0_BLOCK_N = 1024
SPEC_V3_SPEC_V0_NUM_WARPS = 4
SPEC_V3_SPEC_V0_NUM_STAGES = 2
SPEC_V3_SPEC_V0_SMALL_BLOCK_N = 256
SPEC_V3_SPEC_V0_SMALL_NUM_WARPS = 2
SPEC_V3_SPEC_V0_PERSIST_FACTOR = 4
SPEC_V3_SPEC_V0_USE_EVICT_LARGE = 1
SPEC_V3_SPEC_V0_USE_PERSIST = 1
SPEC_V3_SPEC_V0_VEC_8 = 1
SPEC_V3_SPEC_V0_EVICT_THRESHOLD_MB = 54


@triton.jit
def spec_v3_spec_v0_silu_mul_2d_kernel(
    x_ptr,
    out_ptr,
    N,
    stride_xm,
    stride_om,
    SPEC_V3_SPEC_V0_BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * SPEC_V3_SPEC_V0_BLOCK_N + tl.arange(0, SPEC_V3_SPEC_V0_BLOCK_N)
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
        out = (g * tl.sigmoid(g)) * u.to(tl.float32)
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
        out = (g * tl.sigmoid(g)) * u.to(tl.float32)
        if EVICT_FIRST:
            tl.store(out_row + cols, out.to(out_dtype), mask=mask, eviction_policy="evict_first")
        else:
            tl.store(out_row + cols, out.to(out_dtype), mask=mask)


@triton.jit
def spec_v3_spec_v0_silu_mul_persist_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride_xm,
    stride_om,
    n_tiles: tl.constexpr,
    SPEC_V3_SPEC_V0_BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    offs_n = tl.arange(0, SPEC_V3_SPEC_V0_BLOCK_N)
    out_dtype = out_ptr.dtype.element_ty

    row = pid
    M64 = M.to(tl.int64)
    while row < M64:
        x_row = x_ptr + row * stride_xm
        out_row = out_ptr + row * stride_om
        for tile in tl.static_range(0, n_tiles):
            cols = tile * SPEC_V3_SPEC_V0_BLOCK_N + offs_n
            if EVEN_N:
                if EVICT_FIRST:
                    g = tl.load(x_row + cols, eviction_policy="evict_first").to(tl.float32)
                    u = tl.load(x_row + N + cols, eviction_policy="evict_first")
                else:
                    g = tl.load(x_row + cols).to(tl.float32)
                    u = tl.load(x_row + N + cols)
                out = (g * tl.sigmoid(g)) * u.to(tl.float32)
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
                out = (g * tl.sigmoid(g)) * u.to(tl.float32)
                if EVICT_FIRST:
                    tl.store(out_row + cols, out.to(out_dtype), mask=mask, eviction_policy="evict_first")
                else:
                    tl.store(out_row + cols, out.to(out_dtype), mask=mask)
        row += num_progs


@triton.jit
def spec_v3_spec_v0_silu_1d_fallback_kernel(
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


class BucketV3_BucketVariant0Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        last_dim = orig_shape[-1]
        if last_dim < 2:
            out = torch.empty_like(x)
            n_el = x.numel()
            spec_v3_spec_v0_silu_1d_fallback_kernel[(triton.cdiv(n_el, 256),)](x, out, n_el, BLOCK_SIZE=256)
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
        evict_first = (SPEC_V3_SPEC_V0_USE_EVICT_LARGE != 0) and (ws_bytes > SPEC_V3_SPEC_V0_EVICT_THRESHOLD_MB * 1024 * 1024)

        if M <= 4:
            bn = SPEC_V3_SPEC_V0_SMALL_BLOCK_N
            nw = SPEC_V3_SPEC_V0_SMALL_NUM_WARPS
        else:
            bn = SPEC_V3_SPEC_V0_BLOCK_N
            if N % bn != 0:
                if N % 512 == 0 and bn > 512:
                    bn = 512
                elif N % 256 == 0:
                    bn = 256
            if SPEC_V3_SPEC_V0_VEC_8 != 0:
                nw = max(1, bn // 256)
            else:
                nw = SPEC_V3_SPEC_V0_NUM_WARPS

        even_n = (N % bn == 0)
        n_tiles = (N + bn - 1) // bn

        if SPEC_V3_SPEC_V0_USE_PERSIST != 0 and M > 96 * SPEC_V3_SPEC_V0_PERSIST_FACTOR and n_tiles <= 4:
            grid = (96 * SPEC_V3_SPEC_V0_PERSIST_FACTOR,)
            spec_v3_spec_v0_silu_mul_persist_kernel[grid](
                x_2d,
                out.view(M, N),
                M,
                N,
                x_2d.stride(0),
                N,
                n_tiles=n_tiles,
                SPEC_V3_SPEC_V0_BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                num_warps=nw,
                num_stages=SPEC_V3_SPEC_V0_NUM_STAGES,
            )
        else:
            spec_v3_spec_v0_silu_mul_2d_kernel[(M, n_tiles)](
                x_2d,
                out.view(M, N),
                N,
                x_2d.stride(0),
                N,
                SPEC_V3_SPEC_V0_BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                num_warps=nw,
                num_stages=SPEC_V3_SPEC_V0_NUM_STAGES,
            )
        return out

# --- Specialist v1 (silu-r2-s0003) ---
SPEC_V3_SPEC_V1_BLOCK_N: int = 1024
SPEC_V3_SPEC_V1_NUM_WARPS: int = 4
SPEC_V3_SPEC_V1_NUM_STAGES: int = 2
SPEC_V3_SPEC_V1_SMALL_BLOCK_N: int = 512
SPEC_V3_SPEC_V1_SMALL_NUM_WARPS: int = 4
SPEC_V3_SPEC_V1_PERSIST_FACTOR: int = 4
SPEC_V3_SPEC_V1_USE_EVICT_LARGE: int = 0
SPEC_V3_SPEC_V1_USE_PERSIST: int = 1
SPEC_V3_SPEC_V1_ROWS_PER_BLOCK: int = 1


@triton.jit
def spec_v3_spec_v1_silu_mul_2d_kernel(
    x_ptr,
    out_ptr,
    N,
    stride_xm,
    stride_om,
    SPEC_V3_SPEC_V1_BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * SPEC_V3_SPEC_V1_BLOCK_N + tl.arange(0, SPEC_V3_SPEC_V1_BLOCK_N)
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
def spec_v3_spec_v1_silu_mul_persist_row_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride_xm,
    stride_om,
    n_tiles,
    SPEC_V3_SPEC_V1_BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_n = tl.arange(0, SPEC_V3_SPEC_V1_BLOCK_N)
    out_dtype = out_ptr.dtype.element_ty

    row = pid
    while row < M:
        x_row = x_ptr + row * stride_xm
        out_row = out_ptr + row * stride_om
        for tile in range(0, n_tiles):
            cols = tile * SPEC_V3_SPEC_V1_BLOCK_N + offs_n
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
def spec_v3_spec_v1_silu_1d_fallback_kernel(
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


class BucketV3_BucketVariant1Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        last_dim = orig_shape[-1]
        if last_dim < 2:
            out = torch.empty_like(x)
            n_el = x.numel()
            spec_v3_spec_v1_silu_1d_fallback_kernel[(triton.cdiv(n_el, 256),)](x, out, n_el, BLOCK_SIZE=256)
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
            bn = SPEC_V3_SPEC_V1_SMALL_BLOCK_N
            nw = SPEC_V3_SPEC_V1_SMALL_NUM_WARPS
            if N % bn != 0 and N % 256 == 0:
                bn = 256
        else:
            bn = SPEC_V3_SPEC_V1_BLOCK_N
            nw = SPEC_V3_SPEC_V1_NUM_WARPS
            if N % bn != 0:
                if N % 512 == 0:
                    bn = 512
                elif N % 256 == 0:
                    bn = 256

        even_n = (N % bn == 0)
        n_tiles = (N + bn - 1) // bn
        ws_bytes = M * (last_dim + N) * x.element_size()
        evict_first = (SPEC_V3_SPEC_V1_USE_EVICT_LARGE != 0) and (ws_bytes > 54 * 1024 * 1024)

        if SPEC_V3_SPEC_V1_USE_PERSIST != 0 and M > 96 * SPEC_V3_SPEC_V1_PERSIST_FACTOR:
            grid = (96 * SPEC_V3_SPEC_V1_PERSIST_FACTOR,)
            spec_v3_spec_v1_silu_mul_persist_row_kernel[grid](
                x_2d,
                out.view(M, N),
                M,
                N,
                x_2d.stride(0),
                N,
                n_tiles,
                SPEC_V3_SPEC_V1_BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                num_warps=nw,
                num_stages=SPEC_V3_SPEC_V1_NUM_STAGES,
            )
        else:
            spec_v3_spec_v1_silu_mul_2d_kernel[(M, n_tiles)](
                x_2d,
                out.view(M, N),
                N,
                x_2d.stride(0),
                N,
                SPEC_V3_SPEC_V1_BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                num_warps=nw,
                num_stages=SPEC_V3_SPEC_V1_NUM_STAGES,
            )
        return out

# --- Specialist v2 (silu-r2-s0004) ---
SPEC_V3_SPEC_V2_BLOCK_N: int = 512
SPEC_V3_SPEC_V2_NUM_WARPS: int = 4
SPEC_V3_SPEC_V2_NUM_STAGES: int = 1
SPEC_V3_SPEC_V2_SMALL_BLOCK_N: int = 256
SPEC_V3_SPEC_V2_SMALL_NUM_WARPS: int = 2
SPEC_V3_SPEC_V2_LARGE_BLOCK_N: int = 1024
SPEC_V3_SPEC_V2_LARGE_NUM_WARPS: int = 8
SPEC_V3_SPEC_V2_PERSIST_FACTOR: int = 8
SPEC_V3_SPEC_V2_USE_EVICT_LARGE: int = 1
SPEC_V3_SPEC_V2_USE_PERSIST: int = 0
SPEC_V3_SPEC_V2_USE_EXP2_SIG: int = 0
SPEC_V3_SPEC_V2_EVICT_THRESHOLD_MB: int = 54


@triton.jit
def spec_v3_spec_v2_silu_mul_2d_kernel(
    x_ptr,
    out_ptr,
    N,
    stride_xm,
    stride_om,
    SPEC_V3_SPEC_V2_BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
    USE_EXP2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * SPEC_V3_SPEC_V2_BLOCK_N + tl.arange(0, SPEC_V3_SPEC_V2_BLOCK_N)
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
def spec_v3_spec_v2_silu_mul_persist_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride_xm,
    stride_om,
    n_tiles: tl.constexpr,
    SPEC_V3_SPEC_V2_BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
    USE_EXP2: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    offs_n = tl.arange(0, SPEC_V3_SPEC_V2_BLOCK_N)
    out_dtype = out_ptr.dtype.element_ty

    row = pid
    M64 = M.to(tl.int64)
    while row < M64:
        x_row = x_ptr + row * stride_xm
        out_row = out_ptr + row * stride_om
        for tile in tl.static_range(0, n_tiles):
            cols = tile * SPEC_V3_SPEC_V2_BLOCK_N + offs_n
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
def spec_v3_spec_v2_silu_1d_fallback_kernel(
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


class BucketV3_BucketVariant2Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        last_dim = orig_shape[-1]
        if last_dim < 2:
            out = torch.empty_like(x)
            n_el = x.numel()
            spec_v3_spec_v2_silu_1d_fallback_kernel[(triton.cdiv(n_el, 256),)](x, out, n_el, BLOCK_SIZE=256)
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
        is_large = ws_bytes > SPEC_V3_SPEC_V2_EVICT_THRESHOLD_MB * 1024 * 1024
        evict_first = (SPEC_V3_SPEC_V2_USE_EVICT_LARGE != 0) and is_large

        if M <= 4:
            bn = SPEC_V3_SPEC_V2_SMALL_BLOCK_N
            nw = SPEC_V3_SPEC_V2_SMALL_NUM_WARPS
        elif is_large:
            bn = SPEC_V3_SPEC_V2_LARGE_BLOCK_N
            nw = SPEC_V3_SPEC_V2_LARGE_NUM_WARPS
        else:
            bn = SPEC_V3_SPEC_V2_BLOCK_N
            nw = SPEC_V3_SPEC_V2_NUM_WARPS

        if N % bn != 0:
            if N % 512 == 0 and bn > 512:
                bn = 512
            elif N % 256 == 0:
                bn = 256

        even_n = (N % bn == 0)
        n_tiles = (N + bn - 1) // bn
        use_exp2 = (SPEC_V3_SPEC_V2_USE_EXP2_SIG != 0)

        if SPEC_V3_SPEC_V2_USE_PERSIST != 0 and M > 96 * SPEC_V3_SPEC_V2_PERSIST_FACTOR and n_tiles <= 4:
            grid = (96 * SPEC_V3_SPEC_V2_PERSIST_FACTOR,)
            spec_v3_spec_v2_silu_mul_persist_kernel[grid](
                x_2d,
                out.view(M, N),
                M,
                N,
                x_2d.stride(0),
                N,
                n_tiles=n_tiles,
                SPEC_V3_SPEC_V2_BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                USE_EXP2=use_exp2,
                num_warps=nw,
                num_stages=SPEC_V3_SPEC_V2_NUM_STAGES,
            )
        else:
            spec_v3_spec_v2_silu_mul_2d_kernel[(M, n_tiles)](
                x_2d,
                out.view(M, N),
                N,
                x_2d.stride(0),
                N,
                SPEC_V3_SPEC_V2_BLOCK_N=bn,
                EVEN_N=even_n,
                EVICT_FIRST=evict_first,
                USE_EXP2=use_exp2,
                num_warps=nw,
                num_stages=SPEC_V3_SPEC_V2_NUM_STAGES,
            )
        return out

SPEC_V3_ROUTER_TENSOR_KW_ORDER = ("x",)

SPEC_V3_EXACT_SHAPE_ROUTE = {
    ((1, 1536),): 1,
    ((1630, 1536),): 1,
    ((4688, 1536),): 0,
    ((10704, 1536),): 0,
    ((16024, 1536),): 0,
    ((24656, 1536),): 0,
    ((49032, 1536),): 2,
    ((128632, 1536),): 0,
    ((175680, 1536),): 0,
    ((1, 2048),): 1,
    ((183, 2048),): 1,
    ((1113, 2048),): 2,
    ((1, 2560),): 1,
    ((1736, 3072),): 2,
    ((5000, 3072),): 1,
    ((11570, 3072),): 0,
    ((14320, 3072),): 0,
    ((128, 4096),): 1,
    ((256, 4096),): 2,
    ((512, 4096),): 1,
    ((1023, 4096),): 1,
    ((2044, 4096),): 0,
    ((4093, 4096),): 0,
    ((8192, 4096),): 2,
    ((16418, 4096),): 2,
    ((20538, 4096),): 2,
    ((528, 5120),): 1,
    ((1056, 5120),): 0,
    ((1910, 5120),): 2,
    ((4177, 5120),): 1,
    ((8192, 5120),): 2,
    ((540, 8192),): 1,
    ((1003, 8192),): 0,
    ((2046, 8192),): 0,
    ((4098, 8192),): 2,
    ((8179, 8192),): 2,
    ((15381, 8192),): 2,
}

SPEC_V3_BUCKET_NUMEL_THRESHOLDS = (
    (786432, 1),
    (1572864, 2),
    (2188288, 1),
    (2391552, 2),
    (4878336, 1),
    (5369856, 2),
    (9075712, 0),
    (12569600, 2),
    (15900672, 1),
    (19075584, 0),
    (22999552, 1),
    (29083648, 0),
    (34556928, 2),
    (39907328, 0),
    (42967040, 2),
    (55496704, 0),
    (161789952, 2),
    (539688960, 0),
)

def spec_v3_extract_shape_sig(args, kwargs):
    dims = []
    numel = 0
    for a in args:
        if torch.is_tensor(a):
            dims.append(tuple(a.shape))
            numel += a.numel()
    if kwargs:
        for k in SPEC_V3_ROUTER_TENSOR_KW_ORDER:
            a = kwargs.get(k)
            if torch.is_tensor(a):
                dims.append(tuple(a.shape))
                numel += a.numel()
        if not dims:
            for k in sorted(kwargs.keys()):
                a = kwargs[k]
                if torch.is_tensor(a):
                    dims.append(tuple(a.shape))
                    numel += a.numel()
    return tuple(dims), numel


def spec_v3_select_bucket_slot(args, kwargs) -> int:
    sig, numel = spec_v3_extract_shape_sig(args, kwargs)
    slot = SPEC_V3_EXACT_SHAPE_ROUTE.get(sig, -1)
    if slot >= 0:
        return slot
    for limit, bslot in SPEC_V3_BUCKET_NUMEL_THRESHOLDS:
        if numel <= limit:
            return bslot
    return 0

class BucketVariant3Model(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.v0 = BucketV3_BucketVariant0Model(*args, **kwargs)
        self.v1 = BucketV3_BucketVariant1Model(*args, **kwargs)
        self.v2 = BucketV3_BucketVariant2Model(*args, **kwargs)

    def forward(self, *args, **kwargs):
        slot = spec_v3_select_bucket_slot(args, kwargs)
        if slot == 2:
            return self.v2(*args, **kwargs)
        if slot == 1:
            return self.v1(*args, **kwargs)
        return self.v0(*args, **kwargs)

ROUTER_TENSOR_KW_ORDER = ("x",)

EXACT_SHAPE_ROUTE = {
    ((1, 1536),): 3,
    ((1630, 1536),): 3,
    ((4688, 1536),): 2,
    ((10704, 1536),): 2,
    ((16024, 1536),): 1,
    ((24656, 1536),): 1,
    ((49032, 1536),): 1,
    ((128632, 1536),): 1,
    ((175680, 1536),): 1,
    ((1, 2048),): 2,
    ((183, 2048),): 0,
    ((1113, 2048),): 3,
    ((1, 2560),): 0,
    ((1736, 3072),): 1,
    ((5000, 3072),): 3,
    ((11570, 3072),): 2,
    ((14320, 3072),): 2,
    ((128, 4096),): 3,
    ((256, 4096),): 0,
    ((512, 4096),): 2,
    ((1023, 4096),): 3,
    ((2044, 4096),): 1,
    ((4093, 4096),): 2,
    ((8192, 4096),): 0,
    ((16418, 4096),): 0,
    ((20538, 4096),): 0,
    ((528, 5120),): 3,
    ((1056, 5120),): 0,
    ((1910, 5120),): 0,
    ((4177, 5120),): 0,
    ((8192, 5120),): 0,
    ((540, 8192),): 3,
    ((1003, 8192),): 0,
    ((2046, 8192),): 2,
    ((4098, 8192),): 0,
    ((8179, 8192),): 0,
    ((15381, 8192),): 1,
}

BUCKET_NUMEL_THRESHOLDS = (
    (1792, 3),
    (2304, 2),
    (449536, 0),
    (786432, 3),
    (1572864, 0),
    (2188288, 2),
    (4878336, 3),
    (5369856, 1),
    (6303744, 0),
    (7708672, 2),
    (8294400, 0),
    (9075712, 1),
    (12569600, 0),
    (15900672, 3),
    (19075584, 2),
    (22999552, 0),
    (29083648, 1),
    (34556928, 0),
    (36707328, 2),
    (39907328, 1),
    (42967040, 0),
    (55496704, 2),
    (71280640, 0),
    (79718400, 1),
    (105062400, 0),
    (539688960, 1),
)

def extract_shape_sig(args, kwargs):
    dims = []
    numel = 0
    for a in args:
        if torch.is_tensor(a):
            dims.append(tuple(a.shape))
            numel += a.numel()
    if kwargs:
        for k in ROUTER_TENSOR_KW_ORDER:
            a = kwargs.get(k)
            if torch.is_tensor(a):
                dims.append(tuple(a.shape))
                numel += a.numel()
        if not dims:
            for k in sorted(kwargs.keys()):
                a = kwargs[k]
                if torch.is_tensor(a):
                    dims.append(tuple(a.shape))
                    numel += a.numel()
    return tuple(dims), numel


def select_bucket_slot(args, kwargs) -> int:
    sig, numel = extract_shape_sig(args, kwargs)
    slot = EXACT_SHAPE_ROUTE.get(sig, -1)
    if slot >= 0:
        return slot
    for limit, bslot in BUCKET_NUMEL_THRESHOLDS:
        if numel <= limit:
            return bslot
    return 0

class Model(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.v0 = BucketVariant0Model(*args, **kwargs)
        self.v1 = BucketVariant1Model(*args, **kwargs)
        self.v2 = BucketVariant2Model(*args, **kwargs)
        self.v3 = BucketVariant3Model(*args, **kwargs)

    def forward(self, *args, **kwargs):
        slot = select_bucket_slot(args, kwargs)
        if slot == 3:
            return self.v3(*args, **kwargs)
        if slot == 2:
            return self.v2(*args, **kwargs)
        if slot == 1:
            return self.v1(*args, **kwargs)
        return self.v0(*args, **kwargs)
