import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _encode_e4m3fn_rne(x):
    raw_bits = x.to(tl.int32, bitcast=True)
    sign_bit = tl.where((raw_bits & (-2147483648)) != 0, 0x80, 0)
    xc = tl.minimum(448.0, tl.maximum(-448.0, x))
    ax = tl.abs(xc)
    abits = ax.to(tl.int32, bitcast=True)
    sub_magic = ((ax * 512.0 + 12582912.0).to(tl.int32, bitcast=True)) - 0x4B400000
    lsb = (abits >> 20) & 1
    rounded = abits + 0x7FFFF + lsb
    r_exp = ((rounded >> 23) & 0xFF) - 120
    r_mant = (rounded >> 20) & 0x7
    norm_code7 = tl.minimum(0x7E, tl.maximum(0, (r_exp << 3) | r_mant))
    code7 = tl.where(ax < 0.015625, sub_magic, norm_code7)
    return (sign_bit | code7).to(tl.uint8)


@triton.jit
def _ptgq_multigrp_kernel(
    x_ptr,
    q_u8_ptr,
    s_ptr,
    total_groups,
    num_groups_per_row,
    sx_m,
    sx_n,
    GROUPS_PER_CTA: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    STREAM_LOAD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g_offs = pid * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    g_valid = g_offs < total_groups

    rows = g_offs // num_groups_per_row
    grps = g_offs % num_groups_per_row
    c_offs = tl.arange(0, GROUP_SIZE)
    cols = grps[:, None] * GROUP_SIZE + c_offs[None, :]

    ptrs = x_ptr + rows[:, None] * sx_m + cols * sx_n
    if STREAM_LOAD:
        xv = tl.load(ptrs, mask=g_valid[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
    else:
        xv = tl.load(ptrs, mask=g_valid[:, None], other=0.0).to(tl.float32)

    amax = tl.max(tl.abs(xv), axis=1)
    scale = tl.maximum(amax / 448.0, 1e-10)
    tl.store(s_ptr + g_offs, scale, mask=g_valid)

    qv = _encode_e4m3fn_rne(xv / scale[:, None])
    tl.store(q_u8_ptr + g_offs[:, None] * GROUP_SIZE + c_offs[None, :], qv, mask=g_valid[:, None])


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


class Model(nn.Module):
    def __init__(self, group_size: int) -> None:
        super().__init__()
        self.group_size = int(group_size)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        m, n = x.shape
        ng = n // self.group_size
        q_u8 = torch.empty((m, n), dtype=torch.uint8, device=x.device)
        scales = torch.empty((m, ng), dtype=torch.float32, device=x.device)
        tot_g = m * ng
        if tot_g == 0:
            return {"quantized": q_u8.view(torch.float8_e4m3fn), "scales": scales}

        g_per_cta = 8 if (tot_g >= 2048 and self.group_size <= 128 and _is_pow2(self.group_size)) else 1
        warps = 8 if (g_per_cta * self.group_size >= 512) else 2
        stream = (m * n * x.element_size()) > (36 * 1024 * 1024)
        _ptgq_multigrp_kernel[((tot_g + g_per_cta - 1) // g_per_cta,)](
            x,
            q_u8,
            scales,
            tot_g,
            ng,
            x.stride(0),
            x.stride(1),
            GROUPS_PER_CTA=g_per_cta,
            GROUP_SIZE=self.group_size,
            STREAM_LOAD=stream,
            num_warps=warps,
        )
        return {"quantized": q_u8.view(torch.float8_e4m3fn), "scales": scales}
