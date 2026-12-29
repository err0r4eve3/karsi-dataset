import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(k_src, v_src, k_dst, v_dst, n_elements,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    tk = tl.load(k_src + offs, mask=m)
    tv = tl.load(v_src + offs, mask=m)
    tl.store(k_dst + offs, tk, mask=m)
    tl.store(v_dst + offs, tv, mask=m)


@triton.jit
def _zero_kernel(mask_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(mask_ptr + offs, 0, mask=offs < n)


@triton.jit
def _scatter_kernel(k_src, v_src, k_dst, v_dst, slot_ptr, mask_ptr,
                    ROW_ELEMS: tl.constexpr,
                    BLOCK: tl.constexpr,
                    WRITE_MASK: tl.constexpr):
    pid = tl.program_id(0)
    slot = tl.load(slot_ptr + pid)
    cols = tl.arange(0, BLOCK)
    valid = (slot >= 0) & (cols < ROW_ELEMS)
    src = pid * ROW_ELEMS + cols
    dst = slot * ROW_ELEMS + cols
    tk = tl.load(k_src + src, mask=valid)
    tv = tl.load(v_src + src, mask=valid)
    tl.store(k_dst + dst, tk, mask=valid)
    tl.store(v_dst + dst, tv, mask=valid)
    if WRITE_MASK:
        tl.store(mask_ptr + slot + cols, 1, mask=valid & (cols == 0))


@triton.jit
def _copy_rows_kernel(k_src, v_src, k_dst, v_dst, mask_ptr, n_rows,
                      ROW_ELEMS: tl.constexpr,
                      BLOCK: tl.constexpr,
                      ROWS_PER_PROG: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    for i in tl.static_range(ROWS_PER_PROG):
        row = pid * ROWS_PER_PROG + i
        row_ok = row < n_rows
        row_safe = tl.minimum(row, n_rows - 1)
        flag = tl.load(mask_ptr + row_safe)
        m = row_ok & (flag == 0) & (cols < ROW_ELEMS)
        offs = row * ROW_ELEMS + cols
        tk = tl.load(k_src + offs, mask=m)
        tv = tl.load(v_src + offs, mask=m)
        tl.store(k_dst + offs, tk, mask=m)
        tl.store(v_dst + offs, tv, mask=m)


class Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, key: torch.Tensor, value: torch.Tensor, key_cache: torch.Tensor,
                value_cache: torch.Tensor, slot_mapping: torch.Tensor) -> dict[str, torch.Tensor]:
        key_out = torch.empty(key_cache.shape, dtype=key_cache.dtype, device=key_cache.device)
        value_out = torch.empty(value_cache.shape, dtype=value_cache.dtype, device=value_cache.device)

        row_elems = key.shape[1] * key.shape[2]
        n_tokens = key.shape[0]
        n_rows = key_cache.numel() // row_elems
        n_elems = key_cache.numel()
        block_r = triton.next_power_of_2(row_elems)
        warps_r = 4 if block_r <= 512 else 8

        if n_tokens * 2 >= n_rows:
            # Dense: nearly all cache rows are overwritten by tokens.
            # Mark touched rows, scatter tokens, copy only untouched rows.
            mask = torch.empty(n_rows, dtype=torch.int32, device=key_cache.device)
            _zero_kernel[(triton.cdiv(n_rows, 1024),)](mask, n_rows, BLOCK=1024, num_warps=4)
            _scatter_kernel[(n_tokens,)](key, value, key_out, value_out, slot_mapping, mask,
                                         ROW_ELEMS=row_elems, BLOCK=block_r, WRITE_MASK=True,
                                         num_warps=warps_r)
            rows_per_prog = 4
            grid = (triton.cdiv(n_rows, rows_per_prog),)
            _copy_rows_kernel[grid](key_cache, value_cache, key_out, value_out, mask, n_rows,
                                    ROW_ELEMS=row_elems, BLOCK=block_r, ROWS_PER_PROG=rows_per_prog,
                                    num_warps=warps_r)
        else:
            block_c = 2048
            _copy_kernel[(triton.cdiv(n_elems, block_c),)](key_cache, value_cache, key_out, value_out,
                                                           n_elems, BLOCK=block_c, num_warps=8)
            _scatter_kernel[(n_tokens,)](key, value, key_out, value_out, slot_mapping, slot_mapping,
                                         ROW_ELEMS=row_elems, BLOCK=block_r, WRITE_MASK=False,
                                         num_warps=warps_r)
        return {'key_cache': key_out, 'value_cache': value_out}
