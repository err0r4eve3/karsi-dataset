import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaln_softcap_residual_kernel(
    x_ptr,
    residual_ptr,
    cond_ptr,
    out_ptr,
    N,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // N
    offs = tl.arange(0, BLOCK)
    mask = offs < D

    row_base = row.to(tl.int64) * D
    x = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
    res_bf = tl.load(residual_ptr + row_base + offs, mask=mask, other=0.0)
    cond_base = b.to(tl.int64) * (3 * D)
    shift_bf = tl.load(
        cond_ptr + cond_base + offs, mask=mask, other=0.0, eviction_policy="evict_last"
    )
    scale_bf = tl.load(
        cond_ptr + cond_base + D + offs, mask=mask, other=0.0, eviction_policy="evict_last"
    )
    gate_bf = tl.load(
        cond_ptr + cond_base + 2 * D + offs, mask=mask, other=0.0, eviction_policy="evict_last"
    )

    mean = tl.sum(x, axis=0) / D
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / D
    rstd = 1.0 / tl.sqrt(var + EPS)
    normed = xc * rstd

    shift = shift_bf.to(tl.float32)
    scale = scale_bf.to(tl.float32)
    gate = gate_bf.to(tl.float32)

    y = normed * (1.0 + scale) + shift
    capped = SOFTCAP * (2.0 * tl.sigmoid(2.0 * y / SOFTCAP) - 1.0)

    out = res_bf.to(tl.float32) + gate * capped
    tl.store(out_ptr + row_base + offs, out.to(tl.bfloat16), mask=mask)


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
        _adaln_softcap_residual_kernel[grid](
            x,
            residual,
            cond,
            out,
            N,
            D=D,
            BLOCK=BLOCK,
            EPS=self.eps,
            SOFTCAP=self.softcap,
            num_warps=8,
        )
        return out
