import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_mul_kernel(
    x_ptr, out_ptr,
    D, split,
    blocks_per_row: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // blocks_per_row
    blk = pid - row * blocks_per_row
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < split
    base = row * D
    g = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + base + split + cols, mask=mask, other=0.0).to(tl.float32)
    a = g * tl.sigmoid(g)
    out = a * u
    tl.store(out_ptr + row * split + cols, out, mask=mask)


class Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] >= 2:
            split = x.shape[-1] // 2
            if not x.is_contiguous():
                x = x.contiguous()
            D = x.shape[-1]
            rows = x.numel() // D
            out = torch.empty(x.shape[:-1] + (split,), dtype=x.dtype, device=x.device)
            BLOCK = 1024
            blocks_per_row = triton.cdiv(split, BLOCK)
            grid = (rows * blocks_per_row,)
            _silu_mul_kernel[grid](
                x, out, D, split,
                blocks_per_row=blocks_per_row,
                BLOCK=BLOCK,
                num_warps=4,
            )
            return out
        return F.silu(x.float()).to(x.dtype)
