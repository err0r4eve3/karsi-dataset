import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.runtime import driver

_get_current_stream = driver.active.get_current_stream
_KERNEL_CACHE = {}
_BF16_DEV0_CACHE = [None, None, None, None, None]

# Modes:
# 0: nomask, BLOCK=2048, warps=8, .cs   (DRAM-bound, split % 2048 == 0)
# 1: nomask, BLOCK=2048, warps=8, default (L2-resident, split % 2048 == 0)
# 2: mask,   BLOCK=2048, warps=8, .cs   (DRAM-bound, split >= 2048, not 2048-aligned)
# 3: mask,   BLOCK=1024, warps=4, default (L2-resident, not 2048-aligned)
# 4: mask,   BLOCK=1024, warps=8, default (DRAM-bound, split < 2048)


@triton.jit(do_not_specialize=["blocks_per_row"])
def _silu_and_mul_nomask_cs_kernel(
    x_ptr,
    out_ptr,
    split,
    blocks_per_row,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = (pid // blocks_per_row).to(tl.int64)
    col_blk = pid % blocks_per_row
    offs = col_blk * BLOCK + tl.arange(0, BLOCK)
    row_base = row * (split * 2)
    gate = tl.load(x_ptr + row_base + offs, cache_modifier=".cs")
    up = tl.load(x_ptr + row_base + split + offs, cache_modifier=".cs")
    g = gate.to(tl.float32)
    act = (g * tl.sigmoid(g)).to(gate.dtype)
    tl.store(out_ptr + row * split + offs, act * up, cache_modifier=".cs")


@triton.jit(do_not_specialize=["blocks_per_row"])
def _silu_and_mul_nomask_kernel(
    x_ptr,
    out_ptr,
    split,
    blocks_per_row,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = (pid // blocks_per_row).to(tl.int64)
    col_blk = pid % blocks_per_row
    offs = col_blk * BLOCK + tl.arange(0, BLOCK)
    row_base = row * (split * 2)
    gate = tl.load(x_ptr + row_base + offs)
    up = tl.load(x_ptr + row_base + split + offs)
    g = gate.to(tl.float32)
    act = (g * tl.sigmoid(g)).to(gate.dtype)
    tl.store(out_ptr + row * split + offs, act * up)


@triton.jit(do_not_specialize=["blocks_per_row"])
def _silu_and_mul_mask_cs_kernel(
    x_ptr,
    out_ptr,
    split,
    blocks_per_row,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = (pid // blocks_per_row).to(tl.int64)
    col_blk = pid % blocks_per_row
    offs = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < split
    row_base = row * (split * 2)
    gate = tl.load(x_ptr + row_base + offs, mask=mask, cache_modifier=".cs")
    up = tl.load(x_ptr + row_base + split + offs, mask=mask, cache_modifier=".cs")
    g = gate.to(tl.float32)
    act = (g * tl.sigmoid(g)).to(gate.dtype)
    tl.store(out_ptr + row * split + offs, act * up, mask=mask, cache_modifier=".cs")


@triton.jit(do_not_specialize=["blocks_per_row"])
def _silu_and_mul_mask_kernel(
    x_ptr,
    out_ptr,
    split,
    blocks_per_row,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = (pid // blocks_per_row).to(tl.int64)
    col_blk = pid % blocks_per_row
    offs = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < split
    row_base = row * (split * 2)
    gate = tl.load(x_ptr + row_base + offs, mask=mask)
    up = tl.load(x_ptr + row_base + split + offs, mask=mask)
    g = gate.to(tl.float32)
    act = (g * tl.sigmoid(g)).to(gate.dtype)
    tl.store(out_ptr + row * split + offs, act * up, mask=mask)


def _compile_mode(mode: int, dtype: torch.dtype, device: torch.device):
    if mode == 0:
        dx = torch.empty((1, 8192), dtype=dtype, device=device)
        do = torch.empty((1, 4096), dtype=dtype, device=device)
        ck = _silu_and_mul_nomask_cs_kernel[(2, 1, 1)](
            dx, do, 4096, 2, BLOCK=2048, num_warps=8
        )
    elif mode == 1:
        dx = torch.empty((1, 8192), dtype=dtype, device=device)
        do = torch.empty((1, 4096), dtype=dtype, device=device)
        ck = _silu_and_mul_nomask_kernel[(2, 1, 1)](
            dx, do, 4096, 2, BLOCK=2048, num_warps=8
        )
    elif mode == 2:
        dx = torch.empty((2, 32), dtype=dtype, device=device)
        do = torch.empty((2, 16), dtype=dtype, device=device)
        ck = _silu_and_mul_mask_cs_kernel[(4, 1, 1)](
            dx, do, 16, 2, BLOCK=2048, num_warps=8
        )
    elif mode == 3:
        dx = torch.empty((2, 32), dtype=dtype, device=device)
        do = torch.empty((2, 16), dtype=dtype, device=device)
        ck = _silu_and_mul_mask_kernel[(4, 1, 1)](
            dx, do, 16, 2, BLOCK=1024, num_warps=4
        )
    else:
        dx = torch.empty((2, 32), dtype=dtype, device=device)
        do = torch.empty((2, 16), dtype=dtype, device=device)
        ck = _silu_and_mul_mask_kernel[(4, 1, 1)](
            dx, do, 16, 2, BLOCK=1024, num_warps=8
        )
    entry = (ck.run, ck.function, ck.packed_metadata)
    dev_idx = device.index
    _KERNEL_CACHE[(mode, dtype, dev_idx)] = entry
    if dtype is torch.bfloat16 and dev_idx == 0:
        _BF16_DEV0_CACHE[mode] = entry
    return entry


class Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sh = x.shape
        ndim = len(sh)
        if ndim == 0 or sh[-1] < 2:
            return F.silu(x.float()).to(x.dtype)
        last_dim = sh[-1]
        split = last_dim >> 1
        x_ptr = x.data_ptr()
        if (
            x.is_cuda
            and x.is_contiguous()
            and (last_dim & 1) == 0
            and (split & 15) == 0
            and (x_ptr & 15) == 0
        ):
            dtype = x.dtype
            dev = x.device
            if ndim == 2:
                rows = sh[0]
                out = torch.empty((rows, split), dtype=dtype, device=dev)
            else:
                out = torch.empty((*sh[:-1], split), dtype=dtype, device=dev)
                rows = x.numel() // last_dim
            if rows == 0:
                return out
            # L2-aware streaming gate: >32 MB working set (rows*split*6B > 33MB -> >5.5M elems)
            dram_bound = (rows * split) > 5500000
            if (split & 2047) == 0:
                mode = 0 if dram_bound else 1
                bpr = split >> 11
            elif dram_bound:
                if split >= 2048:
                    mode = 2
                    bpr = (split + 2047) >> 11
                else:
                    mode = 4
                    bpr = (split + 1023) >> 10
            else:
                mode = 3
                bpr = (split + 1023) >> 10
            dev_idx = dev.index
            if dtype is torch.bfloat16 and dev_idx == 0:
                entry = _BF16_DEV0_CACHE[mode]
                if entry is None:
                    entry = _compile_mode(mode, dtype, dev)
            else:
                entry = _KERNEL_CACHE.get((mode, dtype, dev_idx))
                if entry is None:
                    entry = _compile_mode(mode, dtype, dev)
            k_run, k_fn, k_meta = entry
            k_run(
                rows * bpr,
                1,
                1,
                _get_current_stream(dev_idx),
                k_fn,
                k_meta,
                None,
                None,
                None,
                x_ptr,
                out.data_ptr(),
                split,
                bpr,
            )
            return out
        gate = x[..., :split]
        up = x[..., split : split + split]
        activated = F.silu(gate.float()).to(x.dtype)
        return (activated * up).to(x.dtype)
