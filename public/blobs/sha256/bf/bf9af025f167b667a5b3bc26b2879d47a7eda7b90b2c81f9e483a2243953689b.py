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
def _ptgq_1grp_kernel(
    x_ptr,
    q_u8_ptr,
    s_ptr,
    num_groups_per_row,
    sx_m,
    sx_n,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    gid = tl.program_id(0).to(tl.int64)
    row = gid // num_groups_per_row
    grp = gid % num_groups_per_row
    offs = tl.arange(0, BLOCK_G)
    mask = offs < GROUP_SIZE
    col = grp * GROUP_SIZE + offs

    xv = tl.load(x_ptr + row * sx_m + col * sx_n, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.where(mask, tl.abs(xv), 0.0), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-10)
    tl.store(s_ptr + gid, scale)

    qv = _encode_e4m3fn_rne(xv / scale)
    tl.store(q_u8_ptr + gid * GROUP_SIZE + offs, qv, mask=mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class Model(nn.Module):
    def __init__(self, group_size: int) -> None:
        super().__init__()
        self.group_size = int(group_size)
        self.block_g = _next_pow2(max(16, self.group_size))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        m, n = x.shape
        ng = n // self.group_size
        q_u8 = torch.empty((m, n), dtype=torch.uint8, device=x.device)
        scales = torch.empty((m, ng), dtype=torch.float32, device=x.device)
        tot_g = m * ng
        if tot_g > 0:
            _ptgq_1grp_kernel[(tot_g,)](
                x,
                q_u8,
                scales,
                ng,
                x.stride(0),
                x.stride(1),
                GROUP_SIZE=self.group_size,
                BLOCK_G=self.block_g,
                num_warps=2 if self.block_g <= 64 else 4,
            )
        return {"quantized": q_u8.view(torch.float8_e4m3fn), "scales": scales}
