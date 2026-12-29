import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _encode_e4m3fnuz_rne(x):
    xc = tl.minimum(240.0, tl.maximum(-240.0, x))
    ax = tl.abs(xc)
    sign_bit = tl.where(xc < 0.0, 0x80, 0)
    abits = ax.to(tl.int32, bitcast=True)
    sub_magic = ((ax * 1024.0 + 12582912.0).to(tl.int32, bitcast=True)) - 0x4B400000
    lsb = (abits >> 20) & 1
    rounded = abits + 0x7FFFF + lsb
    r_exp = ((rounded >> 23) & 0xFF) - 119
    r_mant = (rounded >> 20) & 0x7
    norm_code7 = tl.minimum(0x7F, tl.maximum(0, (r_exp << 3) | r_mant))
    code7 = tl.where(ax < 0.0078125, sub_magic, norm_code7)
    return tl.where(code7 == 0, 0, sign_bit | code7).to(tl.uint8)


@triton.jit
def _dyn_per_tok_quant_v2_kernel(
    x_ptr,
    q_u8_ptr,
    s_ptr,
    M,
    N,
    sx_m,
    sx_n,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STREAM_LOAD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    r_offs = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    r_valid = r_offs < M
    c_offs = tl.arange(0, BLOCK_N)
    c_valid = c_offs < N
    mask = r_valid[:, None] & c_valid[None, :]

    ptrs = x_ptr + r_offs[:, None] * sx_m + c_offs[None, :] * sx_n
    if STREAM_LOAD:
        xv = tl.load(ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    else:
        xv = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)

    amax = tl.maximum(tl.max(tl.where(mask, tl.abs(xv), 0.0), axis=1), 1e-12)
    scale = amax / 240.0
    inv_scale = 1.0 / scale
    tl.store(s_ptr + r_offs, scale, mask=r_valid)

    qv = _encode_e4m3fnuz_rne(xv * inv_scale[:, None])
    tl.store(q_u8_ptr + r_offs[:, None] * N + c_offs[None, :], qv, mask=mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m, n = x.shape
        q_u8 = torch.empty((m, n), dtype=torch.uint8, device=x.device)
        scale = torch.empty((m,), dtype=torch.float32, device=x.device)
        if m == 0 or n == 0:
            return q_u8.view(torch.float8_e4m3fnuz), scale

        block_n = _next_pow2(max(32, n))
        rows_per_cta = 2 if (m >= 1024 and block_n <= 2048) else 1
        warps = 4 if (rows_per_cta * block_n <= 2048) else 8
        stream = (m * n * x.element_size()) > (36 * 1024 * 1024)
        _dyn_per_tok_quant_v2_kernel[((m + rows_per_cta - 1) // rows_per_cta,)](
            x,
            q_u8,
            scale,
            m,
            n,
            x.stride(0),
            x.stride(1),
            ROWS_PER_CTA=rows_per_cta,
            BLOCK_N=block_n,
            STREAM_LOAD=stream,
            num_warps=warps,
        )
        return q_u8.view(torch.float8_e4m3fnuz), scale
