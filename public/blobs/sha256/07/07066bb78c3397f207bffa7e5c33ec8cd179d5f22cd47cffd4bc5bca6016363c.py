import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reshape_and_cache_scatter_kernel(
    k_ptr,
    v_ptr,
    k_out_ptr,
    v_out_ptr,
    slot_ptr,
    sk_t,
    sv_t,
    sko_s,
    svo_s,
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
    kv = tl.load(k_ptr + tok * sk_t + offs, mask=mask, other=0.0).to(k_out_ptr.dtype.element_ty)
    vv = tl.load(v_ptr + tok * sv_t + offs, mask=mask, other=0.0).to(v_out_ptr.dtype.element_ty)
    tl.store(k_out_ptr + slot * sko_s + offs, kv, mask=mask)
    tl.store(v_out_ptr + slot * svo_s + offs, vv, mask=mask)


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
        key_out = key_cache.clone()
        value_out = value_cache.clone()
        ntok = key.shape[0]
        if ntok == 0:
            return {"key_cache": key_out, "value_cache": value_out}
        k_src = key if key.is_contiguous() else key.contiguous()
        v_src = value if value.is_contiguous() else value.contiguous()
        elems = key.shape[1] * key.shape[2]
        block_e = _next_pow2(max(32, elems))
        total_slots = key_out.shape[0] * key_out.shape[1]
        _reshape_and_cache_scatter_kernel[(ntok,)](
            k_src,
            v_src,
            key_out,
            value_out,
            slot_mapping,
            elems,
            elems,
            elems,
            elems,
            total_slots,
            ELEMS_PER_TOK=elems,
            BLOCK_E=block_e,
            num_warps=4 if block_e >= 512 else 2,
        )
        return {"key_cache": key_out, "value_cache": value_out}
