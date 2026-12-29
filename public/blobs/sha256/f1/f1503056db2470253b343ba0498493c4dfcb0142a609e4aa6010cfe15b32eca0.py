import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.runtime import driver

_get_current_stream = driver.active.get_current_stream
_KERNEL_CACHE = {}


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


def _get_compiled(mode: int, dtype: torch.dtype, device: torch.device):
    key = (mode, dtype, device.index)
    entry = _KERNEL_CACHE.get(key)
    if entry is not None:
        return entry
    if mode == 0:
        dummy_x = torch.empty((1, 8192), dtype=dtype, device=device)
        dummy_out = torch.empty((1, 4096), dtype=dtype, device=device)
        ck = _silu_and_mul_nomask_cs_kernel[(2, 1, 1)](
            dummy_x, dummy_out, 4096, 2, BLOCK=2048, num_warps=8
        )
    elif mode == 1:
        dummy_x = torch.empty((2, 32), dtype=dtype, device=device)
        dummy_out = torch.empty((2, 16), dtype=dtype, device=device)
        ck = _silu_and_mul_mask_cs_kernel[(4, 1, 1)](
            dummy_x, dummy_out, 16, 2, BLOCK=1024, num_warps=4
        )
    else:
        dummy_x = torch.empty((2, 32), dtype=dtype, device=device)
        dummy_out = torch.empty((2, 16), dtype=dtype, device=device)
        ck = _silu_and_mul_mask_kernel[(4, 1, 1)](
            dummy_x, dummy_out, 16, 2, BLOCK=1024, num_warps=8
        )
    entry = (ck.run, ck.function, ck.packed_metadata)
    _KERNEL_CACHE[key] = entry
    return entry


class Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ndim = x.ndim
        if ndim == 0 or x.shape[-1] < 2:
            return F.silu(x.float()).to(x.dtype)
        last_dim = x.shape[-1]
        split = last_dim >> 1
        if (
            x.is_cuda
            and x.is_contiguous()
            and (last_dim & 1) == 0
            and (split & 15) == 0
            and (x.data_ptr() & 15) == 0
        ):
            if ndim == 2:
                rows = x.shape[0]
                out = torch.empty((rows, split), dtype=x.dtype, device=x.device)
            else:
                out = torch.empty((*x.shape[:-1], split), dtype=x.dtype, device=x.device)
                rows = x.numel() // last_dim
            if rows == 0:
                return out
            if (split & 2047) == 0:
                mode = 0
                bpr = split >> 11
            elif split >= 2048:
                mode = 1
                bpr = (split + 1023) >> 10
            else:
                mode = 2
                bpr = (split + 1023) >> 10
            dev_idx = x.device.index
            entry = _KERNEL_CACHE.get((mode, x.dtype, dev_idx))
            if entry is None:
                entry = _get_compiled(mode, x.dtype, x.device)
            k_run, k_fn, k_meta = entry
            stream = _get_current_stream(dev_idx)
            k_run(
                rows * bpr,
                1,
                1,
                stream,
                k_fn,
                k_meta,
                None,
                None,
                None,
                x.data_ptr(),
                out.data_ptr(),
                split,
                bpr,
            )
            return out
        gate = x[..., :split]
        up = x[..., split : split + split]
        activated = F.silu(gate.float()).to(x.dtype)
        return (activated * up).to(x.dtype)
