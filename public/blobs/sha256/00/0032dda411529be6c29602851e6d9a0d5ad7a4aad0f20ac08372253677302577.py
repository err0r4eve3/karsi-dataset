import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _adaln_softcap_kernel(
    x_ptr, r_ptr, c_ptr, o_ptr,
    N,
    x_s0, x_s1,
    r_s0, r_s1,
    c_s0, c_s1,
    o_s0, o_s1,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // N
    row = pid - b * N
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    x = tl.load(x_ptr + b * x_s0 + row * x_s1 + offs * x_s1, mask=mask, other=0.0).to(tl.float32)
    inv_d = 1.0 / D
    mean = tl.sum(x, axis=0) * inv_d
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) * inv_d
    normed = xc * tl.rsqrt(var + EPS)

    c_base = b * c_s0 + offs * c_s1
    shift = tl.load(c_ptr + c_base, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(c_ptr + c_base + D * c_s1, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(c_ptr + c_base + 2 * D * c_s1, mask=mask, other=0.0).to(tl.float32)

    y = normed * (1.0 + scale) + shift
    e = tl.exp2((-2.0 * 1.4426950408889634 / SOFTCAP) * y)
    capped = SOFTCAP * (2.0 / (1.0 + e) - 1.0)

    res = tl.load(r_ptr + b * r_s0 + row * r_s1 + offs * r_s1, mask=mask, other=0.0).to(tl.float32)
    out = res + gate * capped
    tl.store(o_ptr + b * o_s0 + row * o_s1 + offs * o_s1, out.to(tl.bfloat16), mask=mask)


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
        orig_dtype = x.dtype
        B, N, D = x.shape
        out = torch.empty((B, N, D), device=x.device, dtype=orig_dtype)
        BLOCK_D = triton.next_power_of_2(D)
        grid = (B * N,)
        _adaln_softcap_kernel[grid](
            x, residual, cond, out,
            N,
            x.stride(0), x.stride(1),
            residual.stride(0), residual.stride(1),
            cond.stride(0), cond.stride(1),
            out.stride(0), out.stride(1),
            D=D, BLOCK_D=BLOCK_D,
            EPS=float(self.eps), SOFTCAP=float(self.softcap),
            num_warps=8,
        )
        return out
