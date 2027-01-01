import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_filter_kernel(
    x_ptr,
    out_ptr,
    n_cols,
    x_row_stride,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    SINGLE: tl.constexpr,
):
    # Fused top-k filter: per row, find the exact K-th largest value via a
    # 32-step binary search over a monotonic int32 bit-key transform of the
    # fp32 bits, then write -inf below the threshold in the same launch.
    row = tl.program_id(0)
    x_row = x_ptr + row.to(tl.int64) * x_row_stride
    o_row = out_ptr + row.to(tl.int64) * n_cols
    offs = tl.arange(0, BLOCK)
    lo = tl.sum(tl.zeros((16,), tl.int64), axis=0) - 2147483648
    hi = tl.sum(tl.zeros((16,), tl.int64), axis=0) + 2147483647
    if SINGLE:
        valid = offs < n_cols
        v = tl.load(x_row + offs, mask=valid, other=0.0)
        b = v.to(tl.int32, bitcast=True)
        keys = tl.where(b < 0, b ^ 2147483647, b)
        keys = tl.where(v != v, 2147483647, keys)
        keys = tl.where(valid, keys, -2147483648)
        for _ in range(32):
            mid = (lo + hi + 1) >> 1
            mid32 = mid.to(tl.int32)
            cnt = tl.sum((keys >= mid32).to(tl.int32), axis=0)
            step1 = (cnt >= K).to(tl.int64)
            step0 = (cnt < K).to(tl.int64)
            lo = lo + step1 * (mid - lo)
            hi = hi + step0 * (mid - 1 - hi)
        t32 = lo.to(tl.int32)
        keep = (keys >= t32) | (t32 == 2147483647)
        res = tl.where(keep, v, float('-inf'))
        tl.store(o_row + offs, res, mask=valid)
    else:
        n_chunks = tl.cdiv(n_cols, BLOCK)
        for _ in range(32):
            mid = (lo + hi + 1) >> 1
            mid32 = mid.to(tl.int32)
            acc = tl.zeros((BLOCK,), tl.int32)
            for c in range(n_chunks):
                offs_c = c * BLOCK + offs
                valid_c = offs_c < n_cols
                v = tl.load(x_row + offs_c, mask=valid_c, other=0.0)
                b = v.to(tl.int32, bitcast=True)
                kk = tl.where(b < 0, b ^ 2147483647, b)
                kk = tl.where(v != v, 2147483647, kk)
                kk = tl.where(valid_c, kk, -2147483648)
                acc += (kk >= mid32).to(tl.int32)
            cnt = tl.sum(acc, axis=0)
            step1 = (cnt >= K).to(tl.int64)
            step0 = (cnt < K).to(tl.int64)
            lo = lo + step1 * (mid - lo)
            hi = hi + step0 * (mid - 1 - hi)
        t32 = lo.to(tl.int32)
        for c in range(n_chunks):
            offs_c = c * BLOCK + offs
            valid_c = offs_c < n_cols
            v = tl.load(x_row + offs_c, mask=valid_c, other=0.0)
            b = v.to(tl.int32, bitcast=True)
            kk = tl.where(b < 0, b ^ 2147483647, b)
            kk = tl.where(v != v, 2147483647, kk)
            keep = (kk >= t32) | (t32 == 2147483647)
            res = tl.where(keep, v, float('-inf'))
            tl.store(o_row + offs_c, res, mask=valid_c)

class Model(nn.Module):

    def __init__(self, top_k: int=50) -> None:
        super().__init__()
        self.top_k = top_k

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        cols = int(logits.shape[-1])
        if cols == 0:
            return torch.empty_like(logits)
        rows = logits.numel() // cols
        out = torch.empty(logits.shape, dtype=logits.dtype, device=logits.device)
        if rows == 0:
            return out
        if logits.dim() == 2 and logits.stride(1) == 1:
            x = logits
            row_stride = int(logits.stride(0))
        else:
            x = logits.contiguous()
            row_stride = cols
        k = min(int(self.top_k), cols)
        block = triton.next_power_of_2(cols)
        single = block <= 8192
        if not single:
            block = 8192
        if block <= 1024:
            num_warps = 4
        elif block <= 4096:
            num_warps = 8
        else:
            num_warps = 16
        _topk_filter_kernel[(rows,)](
            x, out, cols, row_stride,
            K=k, BLOCK=block, SINGLE=single,
            num_warps=num_warps,
        )
        return out
