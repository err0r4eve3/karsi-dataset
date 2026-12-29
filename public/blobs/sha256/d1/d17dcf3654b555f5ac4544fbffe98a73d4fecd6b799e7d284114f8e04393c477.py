import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.runtime import driver

_get_current_stream = driver.active.get_current_stream
_KERNEL_CACHE = {}


@triton.jit(do_not_specialize=["blocks_per_row"])
def _silu_and_mul_1d_kernel(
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
    out = act * up
    tl.store(out_ptr + row * split + offs, out, mask=mask)


def _get_compiled(dtype: torch.dtype, device: torch.device, block: int, num_warps: int):
    key = (dtype, device.index, block, num_warps)
    entry = _KERNEL_CACHE.get(key)
    if entry is not None:
        return entry
    dummy_x = torch.empty((2, 32), dtype=dtype, device=device)
    dummy_out = torch.empty((2, 16), dtype=dtype, device=device)
    ck = _silu_and_mul_1d_kernel[(4, 1, 1)](
        dummy_x, dummy_out, 16, 2, BLOCK=block, num_warps=num_warps
    )
    ck._init_handles()
    entry = (ck.run, ck.function, ck.packed_metadata)
    _KERNEL_CACHE[key] = entry
    return entry


class Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0 or x.shape[-1] < 2:
            return F.silu(x.float()).to(x.dtype)
        last_dim = x.shape[-1]
        split = last_dim // 2
        if (
            x.is_cuda
            and x.is_contiguous()
            and (last_dim & 1) == 0
            and (split & 15) == 0
            and (x.data_ptr() & 15) == 0
        ):
            out_shape = (*x.shape[:-1], split)
            out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
            rows = x.numel() // last_dim
            if rows == 0:
                return out
            block = 1024
            bpr = (split + block - 1) >> 10
            k_run, k_fn, k_meta = _get_compiled(x.dtype, x.device, block, 8)
            stream = _get_current_stream(x.device.index)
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
