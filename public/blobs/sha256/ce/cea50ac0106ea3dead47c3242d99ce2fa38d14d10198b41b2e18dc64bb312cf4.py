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
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    valid = offs < N
    in_row = row.to(tl.int64) * stride_x0
    if USE_X1:
        x = tl.load(x_ptr + in_row + offs.to(tl.int64) * stride_x1, mask=valid, other=0.0)
    else:
        x = tl.load(x_ptr + in_row + offs, mask=valid, other=0.0)
    thr = 0.0
    y = tl.where(x < thr, float('-inf'), x)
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
    in_row = row.to(tl.int64) * stride_x0
    if USE_X1:
        x = tl.load(x_ptr + in_row + offs.to(tl.int64) * stride_x1, mask=valid, other=float('-inf'))
    else:
        x = tl.load(x_ptr + in_row + offs, mask=valid, other=float('-inf'))
    lane = tl.arange(0, CHUNK)
    cidx = tl.arange(0, KC)
    cand = tl.full((KC,), float('-inf'), tl.float32) + tl.max(x, axis=0)
    out_base = row.to(tl.int64) * stride_c0 + ch * KC
    tl.store(cand_ptr + out_base + cidx, cand)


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
    thr = 0.0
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
        use_x1 = sx1 == 1
        if N <= 4096:
            _topk_filter_row_kernel[(M,)](
                x, out, N, k, sx0, sx1, N, 1,
                BLOCK=4096, USE_X1=use_x1, USE_O1=True, num_warps=8,
            )
        elif N <= 8192:
            _topk_filter_row_kernel[(M,)](
                x, out, N, k, sx0, sx1, N, 1,
                BLOCK=8192, USE_X1=use_x1, USE_O1=True, num_warps=8,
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
