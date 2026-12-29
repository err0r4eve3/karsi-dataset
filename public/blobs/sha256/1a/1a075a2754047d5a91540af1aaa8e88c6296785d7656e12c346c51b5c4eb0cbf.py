import torch
import torch.nn as nn
import triton
import triton.language as tl


LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _dit_adaln_kernel(
    x_ptr,
    r_ptr,
    cond_ptr,
    out_ptr,
    N,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    EPS: tl.constexpr,
    SOFTCAP: tl.constexpr,
    LOG2E: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    rows_per_batch = N // ROWS
    b = pid // rows_per_batch
    n0 = (pid % rows_per_batch) * ROWS
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    cond_base = b * (3 * D)
    shift = tl.load(cond_ptr + cond_base + offs, mask=mask, other=0.0,
                    eviction_policy="evict_last").to(tl.float32)
    scale = tl.load(cond_ptr + cond_base + D + offs, mask=mask, other=0.0,
                    eviction_policy="evict_last").to(tl.float32)
    gate = tl.load(cond_ptr + cond_base + 2 * D + offs, mask=mask, other=0.0,
                   eviction_policy="evict_last").to(tl.float32)
    inv_softcap = 1.0 / SOFTCAP

    for i in tl.static_range(ROWS):
        row = b * N + n0 + i
        row_off = row * D
        if EVICT_FIRST:
            x = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0,
                        eviction_policy="evict_first").to(tl.float32)
        else:
            x = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        d = tl.where(mask, x - mean, 0.0)
        var = tl.sum(d * d, axis=0) / D
        rstd = 1.0 / tl.sqrt(var + EPS)
        normed = d * rstd

        y = normed * (1.0 + scale) + shift
        z = y * inv_softcap
        az = tl.abs(z)
        t = tl.exp2(-2.0 * LOG2E * az)
        sgn = tl.where(z >= 0.0, 1.0, -1.0)
        capped = SOFTCAP * sgn * ((1.0 - t) / (1.0 + t))

        if EVICT_FIRST:
            r = tl.load(r_ptr + row_off + offs, mask=mask, other=0.0,
                        eviction_policy="evict_first").to(tl.float32)
            out = r + gate * capped
            tl.store(out_ptr + row_off + offs, out.to(tl.bfloat16), mask=mask,
                     eviction_policy="evict_first")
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
        rows = 2 if (N % 2 == 0) else 1
        grid = (B * (N // rows),)
        working_bytes = 3 * B * N * D * 2
        evict_first = bool(working_bytes > 54 * 1024 * 1024)
        _dit_adaln_kernel[grid](
            x,
            residual,
            cond,
            out,
            N,
            D=tl.constexpr(D),
            BLOCK=tl.constexpr(BLOCK),
            ROWS=tl.constexpr(rows),
            EPS=tl.constexpr(self.eps),
            SOFTCAP=tl.constexpr(self.softcap),
            LOG2E=LOG2E,
            EVICT_FIRST=tl.constexpr(evict_first),
            num_warps=8,
        )
        return out
