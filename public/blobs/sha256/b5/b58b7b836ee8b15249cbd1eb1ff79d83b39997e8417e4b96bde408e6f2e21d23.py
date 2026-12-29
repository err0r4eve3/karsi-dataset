import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaln_softcap_residual_kernel(
    x_ptr, residual_ptr, cond_ptr, out_ptr,
    n_cols: tl.constexpr,
    stride_xb: tl.constexpr, stride_xn: tl.constexpr, stride_xd: tl.constexpr,
    stride_rb: tl.constexpr, stride_rn: tl.constexpr, stride_rd: tl.constexpr,
    stride_cb: tl.constexpr, stride_cd: tl.constexpr,
    stride_ob: tl.constexpr, stride_on: tl.constexpr, stride_od: tl.constexpr,
    eps: tl.constexpr,
    softcap: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    b = tl.program_id(1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < n_cols

    x_ptrs = x_ptr + b * stride_xb + n * stride_xn + offs * stride_xd
    xf = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(xf, axis=0) / n_cols
    xc = tl.where(mask, xf - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / n_cols
    rstd = tl.rsqrt(var + eps)
    normed = xc * rstd

    cond_ptrs = cond_ptr + b * stride_cb + offs * stride_cd
    shift = tl.load(cond_ptrs, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(cond_ptrs + n_cols * stride_cd, mask=mask, other=0.0).to(tl.float32)
    y = normed * (1.0 + scale) + shift

    z = y / softcap
    a = tl.abs(z)
    e = tl.exp2(2.8853900817779268 * a)
    t = 1.0 - 2.0 / (e + 1.0)
    capped = tl.where(z < 0.0, -t, t) * softcap

    gate = tl.load(cond_ptrs + 2.0 * n_cols * stride_cd, mask=mask, other=0.0).to(tl.float32)
    resid = tl.load(
        residual_ptr + b * stride_rb + n * stride_rn + offs * stride_rd,
        mask=mask, other=0.0,
    ).to(tl.float32)
    result = resid + gate * capped
    tl.store(
        out_ptr + b * stride_ob + n * stride_on + offs * stride_od,
        result.to(tl.bfloat16), mask=mask,
    )


class Model(nn.Module):
    """Flux.1 / MM-DiT style weightless LayerNorm (mean + variance) with per-batch
    AdaLN-Zero (shift, scale, gate) modulation, tanh soft-capping, and gated residual addition.
    """
    def __init__(self, hidden_size: int = 3072, eps: float = 1e-6, softcap: float = 30.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.softcap = softcap

    def forward(
        self,
        x: torch.Tensor,         # [B, N, D] bf16
        residual: torch.Tensor,  # [B, N, D] bf16
        cond: torch.Tensor,      # [B, 3 * D] bf16 -> (shift, scale, gate)
    ) -> torch.Tensor:
        B, N, D = x.shape
        out = torch.empty((B, N, D), dtype=x.dtype, device=x.device)
        block_d = 1 << (D - 1).bit_length()
        _adaln_softcap_residual_kernel[(N, B)](
            x, residual, cond, out,
            n_cols=tl.constexpr(D),
            stride_xb=tl.constexpr(int(x.stride(0))),
            stride_xn=tl.constexpr(int(x.stride(1))),
            stride_xd=tl.constexpr(int(x.stride(2))),
            stride_rb=tl.constexpr(int(residual.stride(0))),
            stride_rn=tl.constexpr(int(residual.stride(1))),
            stride_rd=tl.constexpr(int(residual.stride(2))),
            stride_cb=tl.constexpr(int(cond.stride(0))),
            stride_cd=tl.constexpr(int(cond.stride(1))),
            stride_ob=tl.constexpr(int(out.stride(0))),
            stride_on=tl.constexpr(int(out.stride(1))),
            stride_od=tl.constexpr(int(out.stride(2))),
            eps=tl.constexpr(self.eps),
            softcap=tl.constexpr(self.softcap),
            BLOCK_D=tl.constexpr(block_d),
            num_warps=8,
        )
        return out
