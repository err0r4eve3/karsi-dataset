import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dual_cache_copy_kernel(
    kc_in_ptr,
    vc_in_ptr,
    kc_out_ptr,
    vc_out_ptr,
    total_elems,
    BLOCK_COPY: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_COPY + tl.arange(0, BLOCK_COPY)
    mask = offs < total_elems
    tl.store(kc_out_ptr + offs, tl.load(kc_in_ptr + offs, mask=mask, other=0.0), mask=mask)
    tl.store(vc_out_ptr + offs, tl.load(vc_in_ptr + offs, mask=mask, other=0.0), mask=mask)


@triton.jit
def _reshape_and_cache_scatter_v2_kernel(
    k_ptr,
    v_ptr,
    k_out_ptr,
    v_out_ptr,
    slot_ptr,
    total_slots,
    ELEMS_PER_TOK: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_ptr + tok).to(tl.int64)
    if slot < 0 or slot >= total_slots:
        return
    offs = tl.arange(0, BLOCK_E)
    mask = offs < ELEMS_PER_TOK
    kv = tl.load(k_ptr + tok * ELEMS_PER_TOK + offs, mask=mask, other=0.0).to(k_out_ptr.dtype.element_ty)
    vv = tl.load(v_ptr + tok * ELEMS_PER_TOK + offs, mask=mask, other=0.0).to(v_out_ptr.dtype.element_ty)
    tl.store(k_out_ptr + slot * ELEMS_PER_TOK + offs, kv, mask=mask)
    tl.store(v_out_ptr + slot * ELEMS_PER_TOK + offs, vv, mask=mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if not (key_cache.is_contiguous() and value_cache.is_contiguous()):
            key_out = key_cache.clone()
            value_out = value_cache.clone()
        else:
            key_out = torch.empty_like(key_cache)
            value_out = torch.empty_like(value_cache)
            tot = key_cache.numel()
            if tot > 0:
                blk_c = 1024
                _dual_cache_copy_kernel[((tot + blk_c - 1) // blk_c,)](
                    key_cache, value_cache, key_out, value_out, tot, BLOCK_COPY=blk_c, num_warps=4
                )
        ntok = key.shape[0]
        if ntok == 0:
            return {"key_cache": key_out, "value_cache": value_out}
        k_src = key if key.is_contiguous() else key.contiguous()
        v_src = value if value.is_contiguous() else value.contiguous()
        elems = key.shape[1] * key.shape[2]
        block_e = _next_pow2(max(32, elems))
        total_slots = key_out.shape[0] * key_out.shape[1]
        _reshape_and_cache_scatter_v2_kernel[(ntok,)](
            k_src,
            v_src,
            key_out,
            value_out,
            slot_mapping,
            total_slots,
            ELEMS_PER_TOK=elems,
            BLOCK_E=block_e,
            num_warps=4 if block_e >= 512 else 2,
        )
        return {"key_cache": key_out, "value_cache": value_out}
