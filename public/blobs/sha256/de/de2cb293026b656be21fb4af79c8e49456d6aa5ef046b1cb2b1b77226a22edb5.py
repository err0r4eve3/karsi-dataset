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
def _fused_rmsnorm_quant_v2_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    q_u8_ptr,
    s_ptr,
    res_out_ptr,
    N,
    eps,
    sx_m,
    sx_n,
    sr_m,
    sr_n,
    BLOCK_N: tl.constexpr,
    STREAM_LOAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    if STREAM_LOAD:
        xv = tl.load(x_ptr + row * sx_m + offs * sx_n, mask=mask, other=0.0, eviction_policy="evict_first")
        rv = tl.load(res_ptr + row * sr_m + offs * sr_n, mask=mask, other=0.0, eviction_policy="evict_first")
    else:
        xv = tl.load(x_ptr + row * sx_m + offs * sx_n, mask=mask, other=0.0)
        rv = tl.load(res_ptr + row * sr_m + offs * sr_n, mask=mask, other=0.0)
    wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    in_dtype = x_ptr.dtype.element_ty
    res_out_bf16 = (xv.to(tl.float32) + rv.to(tl.float32)).to(in_dtype)
    tl.store(res_out_ptr + row * N + offs, res_out_bf16, mask=mask)

    rf = res_out_bf16.to(tl.float32)
    var = tl.sum(tl.where(mask, rf * rf, 0.0), axis=0) / N
    rrms = tl.rsqrt(var + eps)
    normed_f = (rf * rrms * wv).to(in_dtype).to(tl.float32)

    amax = tl.max(tl.where(mask, tl.abs(normed_f), 0.0), axis=0)
    raw_scale = amax / 240.0
    scale = tl.where(raw_scale == 0.0, 1.0, raw_scale)
    tl.store(s_ptr + row, scale)

    qv = _encode_e4m3fnuz_rne(normed_f / scale)
    tl.store(q_u8_ptr + row * N + offs, qv, mask=mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class Model(nn.Module):
    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m, n = x.shape
        q_u8 = torch.empty((m, n), dtype=torch.uint8, device=x.device)
        scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
        res_out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        if m == 0 or n == 0:
            return q_u8.view(torch.float8_e4m3fnuz), scale, res_out

        block_n = _next_pow2(max(32, n))
        warps = 4 if block_n <= 2048 else 8
        stream = (2 * m * n * x.element_size()) > (36 * 1024 * 1024)
        _fused_rmsnorm_quant_v2_kernel[(m,)](
            x,
            residual,
            weight,
            q_u8,
            scale,
            res_out,
            n,
            self.eps,
            x.stride(0),
            x.stride(1),
            residual.stride(0),
            residual.stride(1),
            BLOCK_N=block_n,
            STREAM_LOAD=stream,
            num_warps=warps,
        )
        return q_u8.view(torch.float8_e4m3fnuz), scale, res_out
