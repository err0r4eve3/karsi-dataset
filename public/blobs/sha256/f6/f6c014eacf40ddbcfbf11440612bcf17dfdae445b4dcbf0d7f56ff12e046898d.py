import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaln_softcap_residual_kernel(
    x_ptr,
    res_ptr,
    cond_ptr,
    out_ptr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    eps: tl.constexpr,
    softcap: tl.constexpr,
):
    row = tl.program_id(0)
    b = tl.program_id(1)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    base = b * (N * D) + row * D

    x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)

    inv_d = 1.0 / D
    mean = tl.sum(x, axis=0) * inv_d
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) * inv_d
    rstd = 1.0 / tl.sqrt(var + eps)
    normed = diff * rstd

    cbase = b * (3 * D)
    scale = tl.load(cond_ptr + cbase + D + cols, mask=mask, other=0.0).to(tl.float32)
    y = normed * (1.0 + scale)
    shift = tl.load(cond_ptr + cbase + cols, mask=mask, other=0.0).to(tl.float32)
    y = y + shift

    z = y / softcap
    az = tl.minimum(tl.abs(z), 10.0)
    e = tl.exp2(az * 2.8853900817779268)  # exp(2 * |z|)
    t = (e - 1.0) / (e + 1.0)
    capped = softcap * tl.where(z < 0.0, -t, t)

    gate = tl.load(cond_ptr + cbase + 2 * D + cols, mask=mask, other=0.0).to(tl.float32)
    out = r + gate * capped
    tl.store(out_ptr + base + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


class Model(nn.Module):
    """Weightless LayerNorm + per-batch AdaLN-Zero modulation + tanh softcap +
    gated residual addition, fused into a single-pass Triton kernel.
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
        BLOCK_D = triton.next_power_of_2(D)
        grid = (N, B)
        _adaln_softcap_residual_kernel[grid](
            x,
            residual,
            cond,
            out,
            N=N,
            D=D,
            BLOCK_D=BLOCK_D,
            eps=self.eps,
            softcap=self.softcap,
            num_warps=8,
            num_stages=1,
        )
        return out
