import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl


@triton.jit
def _fused_adaln_kernel(
    x_ptr, res_ptr, cond_ptr, out_ptr,
    N,
    stride_xb, stride_xn, stride_xd,
    stride_rb, stride_rn, stride_rd,
    stride_cb, stride_cd,
    stride_ob, stride_on, stride_od,
    eps, softcap,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    x_base = pid_b * stride_xb + pid_n * stride_xn
    xv = tl.load(x_ptr + x_base + offs * stride_xd, mask=mask, other=0.0).to(tl.float32)

    inv_d = 1.0 / D
    mean = tl.sum(xv, axis=0) * inv_d
    diff = tl.where(mask, xv - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) * inv_d
    rstd = tl.rsqrt(var + eps)
    normed = diff * rstd

    c_base = pid_b * stride_cb
    shift = tl.load(cond_ptr + c_base + offs * stride_cd, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(cond_ptr + c_base + D * stride_cd + offs * stride_cd, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(cond_ptr + c_base + 2 * D * stride_cd + offs * stride_cd, mask=mask, other=0.0).to(tl.float32)

    y = normed * (1.0 + scale) + shift
    # tanh(y / softcap) via stable exp2 form
    z = -2.0 * (1.0 / softcap) * tl.abs(y) * 1.4426950408889634
    t = tl.exp2(z)
    tanh_v = tl.where(y >= 0.0, 1.0 - t, t - 1.0) / (1.0 + t)
    capped = softcap * tanh_v

    rv = tl.load(res_ptr + pid_b * stride_rb + pid_n * stride_rn + offs * stride_rd,
                 mask=mask, other=0.0).to(tl.float32)
    out = rv + gate * capped
    out_base = pid_b * stride_ob + pid_n * stride_on
    tl.store(out_ptr + out_base + offs * stride_od, out.to(tl.bfloat16), mask=mask)


class Model(nn.Module):
    """Fused weightless LayerNorm + AdaLN-Zero (shift, scale, gate) + tanh softcap + gated residual."""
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
        BLOCK_D = triton.next_power_of_2(D)
        grid = (N, B)
        _fused_adaln_kernel[grid](
            x, residual, cond, out,
            N,
            x.stride(0), x.stride(1), x.stride(2),
            residual.stride(0), residual.stride(1), residual.stride(2),
            cond.stride(0), cond.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            self.eps, self.softcap,
            D=D, BLOCK_D=BLOCK_D,
            num_warps=16,
            maxnreg=64,
        )
        return out
