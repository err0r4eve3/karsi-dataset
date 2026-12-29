import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _build_inv_kernel(
    slot_ptr, inv_ptr, num_tokens, num_slots,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = t < num_tokens
    s = tl.load(slot_ptr + t, mask=tmask, other=-1)
    valid = tmask & (s >= 0) & (s < num_slots)
    tl.store(inv_ptr + s.to(tl.int32), t, mask=valid)


@triton.jit
def _apply_kernel(
    key_ptr, value_ptr, kcache_ptr, vcache_ptr, kout_ptr, vout_ptr,
    slot_map_ptr, inv_ptr, num_slots, num_tokens,
    D: tl.constexpr, H: tl.constexpr, B: tl.constexpr,
    ks0: tl.constexpr, ks1: tl.constexpr, ks2: tl.constexpr,
    vs0: tl.constexpr, vs1: tl.constexpr, vs2: tl.constexpr,
    kc0: tl.constexpr, kc1: tl.constexpr, kc2: tl.constexpr, kc3: tl.constexpr,
    vc0: tl.constexpr, vc1: tl.constexpr, vc2: tl.constexpr, vc3: tl.constexpr,
    ok0: tl.constexpr, ok1: tl.constexpr, ok2: tl.constexpr, ok3: tl.constexpr,
    ov0: tl.constexpr, ov1: tl.constexpr, ov2: tl.constexpr, ov3: tl.constexpr,
    BLOCK_S: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    rmask = r < num_slots
    t = tl.load(inv_ptr + r, mask=rmask, other=-1)
    tvalid = rmask & (t >= 0) & (t < num_tokens)
    t_safe = tl.where(tvalid, t, 0)
    mapped_slot = tl.load(slot_map_ptr + t_safe, mask=tvalid, other=-2)
    mapped = tvalid & (mapped_slot == r.to(tl.int64))
    copy = rmask & (~mapped)

    h = tl.arange(0, BLOCK_H)
    d = tl.arange(0, BLOCK_D)
    hmask = h < H
    dmask = d < D
    shape_mask = hmask[None, :, None] & dmask[None, None, :]

    p = r // B
    b = r % B

    map3 = mapped[:, None, None] & shape_mask
    cpy3 = copy[:, None, None] & shape_mask

    # key cache output row offsets
    ko = p[:, None, None] * ok0 + b[:, None, None] * ok1 + h[None, :, None] * ok2 + d[None, None, :] * ok3
    kc = p[:, None, None] * kc0 + b[:, None, None] * kc1 + h[None, :, None] * kc2 + d[None, None, :] * kc3
    k_src = t_safe[:, None, None] * ks0 + h[None, :, None] * ks1 + d[None, None, :] * ks2
    k_new = tl.load(key_ptr + k_src, mask=map3, other=0.0)
    k_old = tl.load(kcache_ptr + kc, mask=cpy3, other=0.0)
    k_val = tl.where(map3, k_new, k_old)
    tl.store(kout_ptr + ko, k_val, mask=rmask[:, None, None] & shape_mask)

    # value cache output row offsets
    vo = p[:, None, None] * ov0 + b[:, None, None] * ov1 + h[None, :, None] * ov2 + d[None, None, :] * ov3
    vc = p[:, None, None] * vc0 + b[:, None, None] * vc1 + h[None, :, None] * vc2 + d[None, None, :] * vc3
    v_src = t_safe[:, None, None] * vs0 + h[None, :, None] * vs1 + d[None, None, :] * vs2
    v_new = tl.load(value_ptr + v_src, mask=map3, other=0.0)
    v_old = tl.load(vcache_ptr + vc, mask=cpy3, other=0.0)
    v_val = tl.where(map3, v_new, v_old)
    tl.store(vout_ptr + vo, v_val, mask=rmask[:, None, None] & shape_mask)


class Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, key: torch.Tensor, value: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor, slot_mapping: torch.Tensor) -> dict[str, torch.Tensor]:
        key_out = torch.empty_like(key_cache)
        value_out = torch.empty_like(value_cache)

        P, B, H, D = key_cache.shape
        num_slots = P * B
        total_rows = num_slots * H

        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_S = max(1, 2048 // (BLOCK_H * BLOCK_D))

        num_tokens = slot_mapping.shape[0]
        inv = torch.empty((num_slots,), dtype=torch.int32, device=key_cache.device)
        if num_tokens > 0:
            BLOCK_T = 256
            _build_inv_kernel[(triton.cdiv(num_tokens, BLOCK_T),)](
                slot_mapping, inv, num_tokens, num_slots,
                BLOCK_T=BLOCK_T, num_warps=4,
            )
        _apply_kernel[(triton.cdiv(num_slots, BLOCK_S),)](
            key, value, key_cache, value_cache, key_out, value_out,
            slot_mapping, inv, num_slots, num_tokens,
            D=D, H=H, B=B,
            ks0=key.stride(0), ks1=key.stride(1), ks2=key.stride(2),
            vs0=value.stride(0), vs1=value.stride(1), vs2=value.stride(2),
            kc0=key_cache.stride(0), kc1=key_cache.stride(1),
            kc2=key_cache.stride(2), kc3=key_cache.stride(3),
            vc0=value_cache.stride(0), vc1=value_cache.stride(1),
            vc2=value_cache.stride(2), vc3=value_cache.stride(3),
            ok0=key_out.stride(0), ok1=key_out.stride(1),
            ok2=key_out.stride(2), ok3=key_out.stride(3),
            ov0=value_out.stride(0), ov1=value_out.stride(1),
            ov2=value_out.stride(2), ov3=value_out.stride(3),
            BLOCK_S=BLOCK_S, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D, num_warps=4,
        )
        return {'key_cache': key_out, 'value_cache': value_out}
