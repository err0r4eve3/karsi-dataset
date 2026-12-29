import torch
import torch.nn as nn
import triton
import triton.language as tl

_LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _fused_adaln_softcap_kernel(
    x_ptr,
    residual_ptr,
    cond_ptr,
    out_ptr,
    N,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    SOFTCAP: tl.constexpr,
    INV_SOFTCAP: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    row_off = (pid_b * N + pid_n) * D

    x = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(residual_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / D
    d = tl.where(mask, x - mean, 0.0)
    var = tl.sum(d * d, axis=0) / D
    rstd = tl.rsqrt(var + EPS)
    normed = d * rstd

    cbase = pid_b * (3 * D)
    shift = tl.load(cond_ptr + cbase + offs, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(cond_ptr + cbase + D + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(cond_ptr + cbase + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)

    y = normed * (1.0 + scale) + shift
    z = y * INV_SOFTCAP
    az = tl.abs(z)
    e = tl.exp2(-2.0 * az * _LOG2E)
    t = (1.0 - e) / (1.0 + e)
    t = tl.where(z < 0.0, -t, t)
    capped = t * SOFTCAP
    out = res + gate * capped
    tl.store(out_ptr + row_off + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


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
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(D)
        num_warps = 8 if BLOCK >= 2048 else 4
        grid = (N, B)
        _fused_adaln_softcap_kernel[grid](
            x, residual, cond, out,
            N,
            D=D,
            BLOCK=BLOCK,
            EPS=self.eps,
            SOFTCAP=self.softcap,
            INV_SOFTCAP=1.0 / self.softcap,
            num_warps=num_warps,
        )
        return out
