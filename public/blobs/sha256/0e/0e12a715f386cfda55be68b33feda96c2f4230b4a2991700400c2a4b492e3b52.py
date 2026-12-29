import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy_caches_kernel(
    kc_ptr, vc_ptr, ko_ptr, vo_ptr,
    rows_k, rows_v,
    kc0, kc1, kc2, kc3,
    vc0, vc1, vc2, vc3,
    ko0, ko1, ko2, ko3,
    vo0, vo1, vo2, vo3,
    BS: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    h = offs // D
    d = offs % D
    m = offs < (H * D)
    b = pid // BS
    bs = pid % BS

    mk = m & (pid < rows_k)
    src_k = b * kc0 + bs * kc1 + h * kc2 + d * kc3
    dst_k = b * ko0 + bs * ko1 + h * ko2 + d * ko3
    xk = tl.load(kc_ptr + src_k, mask=mk)
    tl.store(ko_ptr + dst_k, xk, mask=mk)

    mv = m & (pid < rows_v)
    src_v = b * vc0 + bs * vc1 + h * vc2 + d * vc3
    dst_v = b * vo0 + bs * vo1 + h * vo2 + d * vo3
    xv = tl.load(vc_ptr + src_v, mask=mv)
    tl.store(vo_ptr + dst_v, xv, mask=mv)


@triton.jit
def _scatter_kernel(
    k_ptr, v_ptr, ko_ptr, vo_ptr, slot_ptr,
    sk0, sk1, sk2,
    sv0, sv1, sv2,
    kc0, kc1, kc2, kc3,
    vc0, vc1, vc2, vc3,
    BS: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    slot = tl.load(slot_ptr + pid)
    valid = slot >= 0
    offs = tl.arange(0, BLOCK_E)
    h = offs // D
    d = offs % D
    m = (offs < (H * D)) & valid

    src_k = pid * sk0 + h * sk1 + d * sk2
    src_v = pid * sv0 + h * sv1 + d * sv2
    b = slot // BS
    bs = slot % BS
    dst_k = b * kc0 + bs * kc1 + h * kc2 + d * kc3
    dst_v = b * vc0 + bs * vc1 + h * vc2 + d * vc3
    xk = tl.load(k_ptr + src_k, mask=m)
    tl.store(ko_ptr + dst_k, xk.to(ko_ptr.dtype.element_ty), mask=m)
    xv = tl.load(v_ptr + src_v, mask=m)
    tl.store(vo_ptr + dst_v, xv.to(vo_ptr.dtype.element_ty), mask=m)


class Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, key: torch.Tensor, value: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor, slot_mapping: torch.Tensor) -> dict[str, torch.Tensor]:
        key_out = torch.empty_like(key_cache)
        value_out = torch.empty_like(value_cache)
        H = key.shape[1]
        D = key.shape[2]
        BS = key_cache.shape[1]
        rows_k = key_cache.shape[0] * key_cache.shape[1]
        rows_v = value_cache.shape[0] * value_cache.shape[1]
        BLOCK_E = triton.next_power_of_2(H * D)
        _copy_caches_kernel[(max(rows_k, rows_v),)](
            key_cache, value_cache, key_out, value_out,
            rows_k, rows_v,
            key_cache.stride(0), key_cache.stride(1), key_cache.stride(2), key_cache.stride(3),
            value_cache.stride(0), value_cache.stride(1), value_cache.stride(2), value_cache.stride(3),
            key_out.stride(0), key_out.stride(1), key_out.stride(2), key_out.stride(3),
            value_out.stride(0), value_out.stride(1), value_out.stride(2), value_out.stride(3),
            BS=BS, H=H, D=D, BLOCK_E=BLOCK_E, num_warps=4,
        )
        M = key.shape[0]
        if M > 0:
            _scatter_kernel[(M,)](
                key, value, key_out, value_out, slot_mapping,
                key.stride(0), key.stride(1), key.stride(2),
                value.stride(0), value.stride(1), value.stride(2),
                key_cache.stride(0), key_cache.stride(1), key_cache.stride(2), key_cache.stride(3),
                value_cache.stride(0), value_cache.stride(1), value_cache.stride(2), value_cache.stride(3),
                BS=BS, H=H, D=D, BLOCK_E=BLOCK_E, num_warps=4,
            )
        return {'key_cache': key_out, 'value_cache': value_out}
