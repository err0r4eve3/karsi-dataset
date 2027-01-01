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

@triton.jit
def _topk_slice_select_kernel(
    x_ptr,
    cand_ptr,
    n_cols,
    x_row_stride,
    P,
    K: tl.constexpr,
    SLICE: tl.constexpr,
    SLOTS: tl.constexpr,
):
    # Long-row phase A: each program owns one SLICE of one row, binary-searches
    # its local k-th largest key, and emits candidate keys (strictly greater
    # elements, compacted via cumsum, plus threshold fill) into cand[row, s].
    row = tl.program_id(0)
    s = tl.program_id(1)
    base = x_ptr + row.to(tl.int64) * x_row_stride + s * SLICE
    offs = tl.arange(0, SLICE)
    gpos = s * SLICE + offs
    valid = gpos < n_cols
    v = tl.load(base + offs, mask=valid, other=0.0)
    b = v.to(tl.int32, bitcast=True)
    kk = tl.where(b < 0, b ^ 2147483647, b)
    kk = tl.where(v != v, 2147483647, kk)
    kk = tl.where(valid, kk, -2147483648)
    sl = tl.minimum(n_cols - s * SLICE, SLICE)
    kloc = tl.minimum(K, sl)
    lo = tl.sum(tl.zeros((16,), tl.int64), axis=0) - 2147483648
    hi = tl.sum(tl.zeros((16,), tl.int64), axis=0) + 2147483647
    for _ in range(32):
        mid = (lo + hi + 1) >> 1
        mid32 = mid.to(tl.int32)
        cnt = tl.sum((kk >= mid32).to(tl.int32), axis=0)
        step1 = (cnt >= kloc).to(tl.int64)
        step0 = (cnt < kloc).to(tl.int64)
        lo = lo + step1 * (mid - lo)
        hi = hi + step0 * (mid - 1 - hi)
    t32 = lo.to(tl.int32)
    ge = (kk > t32) & valid
    gi = ge.to(tl.int32)
    cpos = tl.cumsum(gi, axis=0) - 1
    ccount = tl.sum(gi, axis=0)
    crow = cand_ptr + (row.to(tl.int64) * P + s) * SLOTS
    tl.store(crow + cpos, kk, mask=ge)
    slot = tl.arange(0, SLOTS)
    tvec = tl.zeros((SLOTS,), tl.int32) + t32
    tl.store(crow + slot, tvec, mask=slot >= ccount)


@triton.jit
def _topk_merge_kernel(
    cand_ptr,
    tkey_ptr,
    P,
    K: tl.constexpr,
    MBLOCK: tl.constexpr,
    SLOTS: tl.constexpr,
):
    # Long-row phase B: one program per row finds the exact global k-th largest
    # key among the P*SLOTS candidates (superset of the row's global top-k that
    # only contains real values, so the k-th of the union equals the truth).
    row = tl.program_id(0)
    total = P * SLOTS
    offs = tl.arange(0, MBLOCK)
    valid = offs < total
    c = tl.load(cand_ptr + row.to(tl.int64) * total + offs, mask=valid, other=-2147483648)
    lo = tl.sum(tl.zeros((16,), tl.int64), axis=0) - 2147483648
    hi = tl.sum(tl.zeros((16,), tl.int64), axis=0) + 2147483647
    for _ in range(32):
        mid = (lo + hi + 1) >> 1
        mid32 = mid.to(tl.int32)
        cnt = tl.sum((c >= mid32).to(tl.int32), axis=0)
        step1 = (cnt >= K).to(tl.int64)
        step0 = (cnt < K).to(tl.int64)
        lo = lo + step1 * (mid - lo)
        hi = hi + step0 * (mid - 1 - hi)
    t32 = lo.to(tl.int32)
    tl.store(tkey_ptr + row, t32)


@triton.jit
def _topk_mask_kernel(
    x_ptr,
    out_ptr,
    tkey_ptr,
    n_cols,
    x_row_stride,
    BLOCK: tl.constexpr,
):
    # Long-row phase C: parallel masked fill using the per-row threshold key.
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    t = tl.load(tkey_ptr + row)
    base = x_ptr + row.to(tl.int64) * x_row_stride
    o_row = out_ptr + row.to(tl.int64) * n_cols
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = offs < n_cols
    v = tl.load(base + offs, mask=valid, other=0.0)
    b = v.to(tl.int32, bitcast=True)
    kk = tl.where(b < 0, b ^ 2147483647, b)
    kk = tl.where(v != v, 2147483647, kk)
    keep = (kk >= t) | (t == 2147483647)
    res = tl.where(keep, v, float('-inf'))
    tl.store(o_row + offs, res, mask=valid)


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
        if single:
            _topk_filter_kernel[(rows,)](
                x, out, cols, row_stride,
                K=k, BLOCK=block, SINGLE=single,
                num_warps=num_warps,
            )
            return out
        SLICE = 2048
        P = (cols + SLICE - 1) // SLICE
        while P * 64 > 8192:
            SLICE *= 2
            P = (cols + SLICE - 1) // SLICE
        cand = torch.empty((rows, P * 64), dtype=torch.int32, device=logits.device)
        tkey = torch.empty((rows,), dtype=torch.int32, device=logits.device)
        _topk_slice_select_kernel[(rows, P)](
            x, cand, cols, row_stride, P,
            K=k, SLICE=SLICE, SLOTS=64, num_warps=4,
        )
        _topk_merge_kernel[(rows,)](
            cand, tkey, P,
            K=k, MBLOCK=8192, SLOTS=64, num_warps=8,
        )
        nch = (cols + 4095) // 4096
        _topk_mask_kernel[(rows, nch)](
            x, out, tkey, cols, row_stride,
            BLOCK=4096, num_warps=8,
        )
        return out
