import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy_cache_kernel(
    src0_ptr, dst0_ptr, src1_ptr, dst1_ptr, total_rows, nblocks,
    D: tl.constexpr, H: tl.constexpr, B: tl.constexpr,
    ss0: tl.constexpr, ss1: tl.constexpr, ss2: tl.constexpr, ss3: tl.constexpr,
    ds0: tl.constexpr, ds1: tl.constexpr, ds2: tl.constexpr, ds3: tl.constexpr,
    BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < nblocks:
        src_ptr = src0_ptr
        dst_ptr = dst0_ptr
        row_pid = pid
    else:
        src_ptr = src1_ptr
        dst_ptr = dst1_ptr
        row_pid = pid - nblocks
    rows = row_pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < total_rows
    slot = rows // H
    h = rows % H
    p = slot // B
    b = slot % B
    src_base = p * ss0 + b * ss1 + h * ss2
    dst_base = p * ds0 + b * ds1 + h * ds2
    d = tl.arange(0, BLOCK_D)
    dmask = d < D
    off_s = src_base[:, None] + d[None, :] * ss3
    off_d = dst_base[:, None] + d[None, :] * ds3
    mask = rmask[:, None] & dmask[None, :]
    v = tl.load(src_ptr + off_s, mask=mask)
    tl.store(dst_ptr + off_d, v, mask=mask)


@triton.jit
def _scatter_kernel(
    key_ptr, value_ptr, kcache_ptr, vcache_ptr, slot_ptr, num_tokens,
    D: tl.constexpr, H: tl.constexpr, B: tl.constexpr,
    ks0: tl.constexpr, ks1: tl.constexpr, ks2: tl.constexpr,
    vs0: tl.constexpr, vs1: tl.constexpr, vs2: tl.constexpr,
    dk0: tl.constexpr, dk1: tl.constexpr, dk2: tl.constexpr, dk3: tl.constexpr,
    dv0: tl.constexpr, dv1: tl.constexpr, dv2: tl.constexpr, dv3: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = t < num_tokens
    slot = tl.load(slot_ptr + t, mask=tmask, other=-1)
    valid = tmask & (slot >= 0)
    s = slot.to(tl.int32)
    p = s // B
    b = s % B
    h = tl.arange(0, BLOCK_H)
    d = tl.arange(0, BLOCK_D)
    hmask = h < H
    dmask = d < D
    mask = valid[:, None, None] & hmask[None, :, None] & dmask[None, None, :]
    k_src = t[:, None, None] * ks0 + h[None, :, None] * ks1 + d[None, None, :] * ks2
    k_dst = p[:, None, None] * dk0 + b[:, None, None] * dk1 + h[None, :, None] * dk2 + d[None, None, :] * dk3
    kv = tl.load(key_ptr + k_src, mask=mask)
    tl.store(kcache_ptr + k_dst, kv, mask=mask)
    v_src = t[:, None, None] * vs0 + h[None, :, None] * vs1 + d[None, None, :] * vs2
    v_dst = p[:, None, None] * dv0 + b[:, None, None] * dv1 + h[None, :, None] * dv2 + d[None, None, :] * dv3
    vv = tl.load(value_ptr + v_src, mask=mask)
    tl.store(vcache_ptr + v_dst, vv, mask=mask)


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
        BLOCK_R = max(1, 2048 // BLOCK_D)
        nblocks = triton.cdiv(total_rows, BLOCK_R)
        _copy_cache_kernel[(2 * nblocks,)](
            key_cache, key_out, value_cache, value_out, total_rows, nblocks,
            D=D, H=H, B=B,
            ss0=key_cache.stride(0), ss1=key_cache.stride(1),
            ss2=key_cache.stride(2), ss3=key_cache.stride(3),
            ds0=key_out.stride(0), ds1=key_out.stride(1),
            ds2=key_out.stride(2), ds3=key_out.stride(3),
            BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D, num_warps=4,
        )

        num_tokens = slot_mapping.shape[0]
        if num_tokens > 0:
            BLOCK_H = triton.next_power_of_2(H)
            BLOCK_T = max(1, 2048 // (BLOCK_H * BLOCK_D))
            _scatter_kernel[(triton.cdiv(num_tokens, BLOCK_T),)](
                key, value, key_out, value_out, slot_mapping, num_tokens,
                D=D, H=H, B=B,
                ks0=key.stride(0), ks1=key.stride(1), ks2=key.stride(2),
                vs0=value.stride(0), vs1=value.stride(1), vs2=value.stride(2),
                dk0=key_out.stride(0), dk1=key_out.stride(1),
                dk2=key_out.stride(2), dk3=key_out.stride(3),
                dv0=value_out.stride(0), dv1=value_out.stride(1),
                dv2=value_out.stride(2), dv3=value_out.stride(3),
                BLOCK_T=BLOCK_T, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D, num_warps=4,
            )
        return {'key_cache': key_out, 'value_cache': value_out}
