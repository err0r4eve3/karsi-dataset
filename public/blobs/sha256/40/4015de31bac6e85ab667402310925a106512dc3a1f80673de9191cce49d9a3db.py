import torch
import torch.nn as nn
import triton
import triton.language as tl


_LOG2E = 1.4426950408889634


@triton.jit
def _dit_adaln_kernel(
    x_ptr,
    r_ptr,
    cond_ptr,
    out_ptr,
    n_rows,
    N,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    SOFTCAP: tl.constexpr,
    LOG2E: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // N
    offs = tl.arange(0, BLOCK)
    row_off = row * D
    cond_base = b * (3 * D)
    if D == BLOCK:
        x = tl.load(x_ptr + row_off + offs).to(tl.float32)
        shift = tl.load(cond_ptr + cond_base + offs).to(tl.float32)
        scale = tl.load(cond_ptr + cond_base + D + offs).to(tl.float32)
        gate = tl.load(cond_ptr + cond_base + 2 * D + offs).to(tl.float32)
    else:
        mask = offs < D
        x = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(cond_ptr + cond_base + offs, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(cond_ptr + cond_base + D + offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(cond_ptr + cond_base + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)

    sx = tl.sum(x, axis=0)
    sx2 = tl.sum(x * x, axis=0)
    mean = sx / D
    var = sx2 / D - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + EPS)
    normed = (x - mean) * rstd

    y = normed * (1.0 + scale) + shift
    z = y * (1.0 / SOFTCAP)
    az = tl.abs(z)
    t = tl.exp2(-2.0 * LOG2E * az)
    sgn = tl.where(z >= 0.0, 1.0, -1.0)
    capped = SOFTCAP * sgn * ((1.0 - t) / (1.0 + t))

    if D == BLOCK:
        r = tl.load(r_ptr + row_off + offs).to(tl.float32)
        out = r + gate * capped
        tl.store(out_ptr + row_off + offs, out.to(tl.bfloat16))
    else:
        r = tl.load(r_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        out = r + gate * capped
        tl.store(out_ptr + row_off + offs, out.to(tl.bfloat16), mask=mask)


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
        grid = (B * N,)
        _dit_adaln_kernel[grid](
            x,
            residual,
            cond,
            out,
            B * N,
            N,
            D=tl.constexpr(D),
            BLOCK=tl.constexpr(BLOCK),
            EPS=tl.constexpr(self.eps),
            SOFTCAP=tl.constexpr(self.softcap),
            LOG2E=tl.constexpr(_LOG2E),
            num_warps=8,
        )
        return out
