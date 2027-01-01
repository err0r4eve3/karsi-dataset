import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_filter_row_kernel(
    x_ptr, out_ptr,
    N, K,
    stride_x0, stride_x1,
    stride_o0, stride_o1,
    BLOCK: tl.constexpr,
    USE_X1: tl.constexpr,
    USE_O1: tl.constexpr,
    PACKED: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    valid = offs < N
    in_row = row.to(tl.int64) * stride_x0
    if USE_X1:
        x = tl.load(x_ptr + in_row + offs.to(tl.int64) * stride_x1, mask=valid, other=float('-inf'))
    else:
        x = tl.load(x_ptr + in_row + offs, mask=valid, other=float('-inf'))
    ui = x.to(tl.int32, bitcast=True)
    key = tl.where(ui < 0, -(ui & 0x7FFFFFFF) - 1, ui)
    z64 = K.to(tl.int64) * 0
    k64 = K.to(tl.int64)
    if PACKED:
        p = z64
        for j in tl.static_range(16):
            sh = 30 - 2 * j
            bH = 1 << (sh + 1)
            bL = 1 << sh
            v1 = p + bH
            v2 = p + bH + bL
            v3 = p + bL
            t1 = (v1 - 2147483648).to(tl.int32)
            t2 = (v2 - 2147483648).to(tl.int32)
            t3 = (v3 - 2147483648).to(tl.int32)
            pk = (key >= t1).to(tl.int64) + ((key >= t2).to(tl.int64) << 21) + ((key >= t3).to(tl.int64) << 42)
            s = tl.sum(pk)
            c1 = s & 2097151
            c2 = (s >> 21) & 2097151
            c3 = (s >> 42) & 2097151
            p = tl.where(c1 >= k64, tl.where(c2 >= k64, v2, v1), tl.where(c3 >= k64, v3, p))
        t_key = (p - 2147483648).to(tl.int32)
    else:
        lo = z64 - 2147483648
        hi = z64 + 2147483647
        for _ in tl.static_range(32):
            mid = lo + ((hi - lo + 1) >> 1)
            c32 = mid.to(tl.int32)
            cnt = tl.sum((key >= c32).to(tl.int32))
            take = cnt >= K
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid - 1)
        t_key = lo.to(tl.int32)
    bits = tl.where(key < 0, (-key - 1) - 2147483648, key)
    xr = bits.to(tl.float32, bitcast=True)
    tbits = tl.where(t_key < 0, (-t_key - 1) - 2147483648, t_key)
    thr = tbits.to(tl.float32, bitcast=True)
    y = tl.where(xr < thr, float('-inf'), xr)
    out_row = row.to(tl.int64) * stride_o0
    if USE_O1:
        tl.store(out_ptr + out_row + offs.to(tl.int64) * stride_o1, y, mask=valid)
    else:
        tl.store(out_ptr + out_row + offs, y, mask=valid)


@triton.jit
def _topk_filter_chunk_topk_kernel(
    x_ptr, cand_ptr,
    N, K,
    stride_x0, stride_x1,
    stride_c0,
    USE_X1: tl.constexpr,
    CHUNK: tl.constexpr,
    KC: tl.constexpr,
):
    row = tl.program_id(0)
    ch = tl.program_id(1)
    start = ch * CHUNK
    offs = start + tl.arange(0, CHUNK)
    valid = offs < N
    clen = N - start
    kk = tl.where(clen < K, clen, K)
    kk64 = kk.to(tl.int64)
    in_row = row.to(tl.int64) * stride_x0
    if USE_X1:
        x = tl.load(x_ptr + in_row + offs.to(tl.int64) * stride_x1, mask=valid, other=float('-inf'))
    else:
        x = tl.load(x_ptr + in_row + offs, mask=valid, other=float('-inf'))
    ui = x.to(tl.int32, bitcast=True)
    key = tl.where(ui < 0, -(ui & 0x7FFFFFFF) - 1, ui)
    p = kk.to(tl.int64) * 0
    for j in tl.static_range(16):
        sh = 30 - 2 * j
        bH = 1 << (sh + 1)
        bL = 1 << sh
        v1 = p + bH
        v2 = p + bH + bL
        v3 = p + bL
        t1 = (v1 - 2147483648).to(tl.int32)
        t2 = (v2 - 2147483648).to(tl.int32)
        t3 = (v3 - 2147483648).to(tl.int32)
        pk = (key >= t1).to(tl.int64) + ((key >= t2).to(tl.int64) << 21) + ((key >= t3).to(tl.int64) << 42)
        s = tl.sum(pk)
        c1 = s & 2097151
        c2 = (s >> 21) & 2097151
        c3 = (s >> 42) & 2097151
        p = tl.where(c1 >= kk64, tl.where(c2 >= kk64, v2, v1), tl.where(c3 >= kk64, v3, p))
    t_key = (p - 2147483648).to(tl.int32)
    gt = valid & (key > t_key)
    eq = valid & (key == t_key)
    n_gt = tl.sum(gt.to(tl.int32))
    n_eq = tl.sum(eq.to(tl.int32))
    gt_i = gt.to(tl.int32)
    eq_i = eq.to(tl.int32)
    pos_gt = tl.cumsum(gt_i, axis=0) - 1
    pos_eq = n_gt + tl.cumsum(eq_i, axis=0) - 1
    pos = tl.where(gt, pos_gt, pos_eq)
    active = (gt | eq) & (pos < KC)
    bits = tl.where(key < 0, (-key - 1) - 2147483648, key)
    xr = bits.to(tl.float32, bitcast=True)
    out_base = row.to(tl.int64) * stride_c0 + ch * KC
    tl.store(cand_ptr + out_base + pos, xr, mask=active)
    nkeep = tl.minimum(n_gt + n_eq, KC)
    cidx = tl.arange(0, KC)
    tl.store(cand_ptr + out_base + cidx, float('-inf'), mask=cidx >= nkeep)


@triton.jit
def _topk_filter_select_kernel(
    cand_ptr, thr_ptr,
    N, NCAND, K,
    stride_c0,
    CAND_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, CAND_BLOCK)
    valid = offs < NCAND
    c = tl.load(cand_ptr + row.to(tl.int64) * stride_c0 + offs, mask=valid, other=float('-inf'))
    ui = c.to(tl.int32, bitcast=True)
    key = tl.where(ui < 0, -(ui & 0x7FFFFFFF) - 1, ui)
    k64 = K.to(tl.int64)
    p = k64 * 0
    for j in tl.static_range(16):
        sh = 30 - 2 * j
        bH = 1 << (sh + 1)
        bL = 1 << sh
        v1 = p + bH
        v2 = p + bH + bL
        v3 = p + bL
        t1 = (v1 - 2147483648).to(tl.int32)
        t2 = (v2 - 2147483648).to(tl.int32)
        t3 = (v3 - 2147483648).to(tl.int32)
        pk = (key >= t1).to(tl.int64) + ((key >= t2).to(tl.int64) << 21) + ((key >= t3).to(tl.int64) << 42)
        s = tl.sum(pk)
        c1 = s & 2097151
        c2 = (s >> 21) & 2097151
        c3 = (s >> 42) & 2097151
        p = tl.where(c1 >= k64, tl.where(c2 >= k64, v2, v1), tl.where(c3 >= k64, v3, p))
    t_key = (p - 2147483648).to(tl.int32)
    tbits = tl.where(t_key < 0, (-t_key - 1) - 2147483648, t_key)
    thr = tbits.to(tl.float32, bitcast=True)
    tl.store(thr_ptr + row, thr)


@triton.jit
def _topk_filter_mask_kernel(
    x_ptr, out_ptr, thr_ptr,
    N,
    stride_x0, stride_x1,
    stride_o0, stride_o1,
    USE_X1: tl.constexpr,
    USE_O1: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    ch = tl.program_id(1)
    thr = tl.load(thr_ptr + row)
    offs = ch * CHUNK + tl.arange(0, CHUNK)
    valid = offs < N
    in_row = row.to(tl.int64) * stride_x0
    if USE_X1:
        x = tl.load(x_ptr + in_row + offs.to(tl.int64) * stride_x1, mask=valid, other=0.0)
    else:
        x = tl.load(x_ptr + in_row + offs, mask=valid, other=0.0)
    y = tl.where(x < thr, float('-inf'), x)
    out_row = row.to(tl.int64) * stride_o0
    if USE_O1:
        tl.store(out_ptr + out_row + offs.to(tl.int64) * stride_o1, y, mask=valid)
    else:
        tl.store(out_ptr + out_row + offs, y, mask=valid)


class Model(nn.Module):

    def __init__(self, top_k: int=50) -> None:
        super().__init__()
        self.top_k = top_k

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        orig_shape = logits.shape
        x = logits
        if x.dim() == 1:
            N = x.shape[0]
            M = 1
            sx0 = 0
            sx1 = x.stride(0)
        elif x.dim() == 2:
            M, N = x.shape
            sx0 = x.stride(0)
            sx1 = x.stride(1)
        else:
            N = x.shape[-1]
            M = x.numel() // N
            x = x.reshape(M, N)
            sx0 = x.stride(0)
            sx1 = x.stride(1)
        k = min(int(self.top_k), int(N))
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if M == 0 or N == 0:
            return out.view(orig_shape)
        use_x1 = sx1 == 1
        packed = M <= 512
        nw = 8 if (packed or M * N <= 24000000) else 4
        if N <= 4096:
            _topk_filter_row_kernel[(M,)](
                x, out, N, k, sx0, sx1, N, 1,
                BLOCK=4096, USE_X1=use_x1, USE_O1=True, PACKED=packed, num_warps=nw,
            )
        elif N <= 8192:
            _topk_filter_row_kernel[(M,)](
                x, out, N, k, sx0, sx1, N, 1,
                BLOCK=8192, USE_X1=use_x1, USE_O1=True, PACKED=packed, num_warps=nw,
            )
        else:
            CHUNK = 4096
            KC = triton.next_power_of_2(k)
            nchunk = (N + CHUNK - 1) // CHUNK
            cand = torch.empty((M, nchunk * KC), dtype=torch.float32, device=x.device)
            thr = torch.empty((M,), dtype=torch.float32, device=x.device)
            _topk_filter_chunk_topk_kernel[(M, nchunk)](
                x, cand, N, k, sx0, sx1, cand.stride(0),
                USE_X1=use_x1, CHUNK=CHUNK, KC=KC, num_warps=8,
            )
            cand_block = triton.next_power_of_2(nchunk * KC)
            _topk_filter_select_kernel[(M,)](
                cand, thr, N, nchunk * KC, k, cand.stride(0),
                CAND_BLOCK=cand_block, num_warps=8,
            )
            _topk_filter_mask_kernel[(M, nchunk)](
                x, out, thr, N, sx0, sx1, N, 1,
                USE_X1=use_x1, USE_O1=True, CHUNK=CHUNK, num_warps=8,
            )
        return out.view(orig_shape)
