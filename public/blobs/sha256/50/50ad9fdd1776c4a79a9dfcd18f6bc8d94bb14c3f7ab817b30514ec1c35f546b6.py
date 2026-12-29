# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM, monotonic physical thresholds).
import torch
import torch.nn as nn
import triton
import triton.language as tl

# --- Specialist v0 (dit_adaln_softcap_gate_residual-wave1b-s0003) ---
@triton.jit
def spec_v0_adaln_softcap_kernel(
    x_ptr, res_ptr, cond_ptr, out_ptr,
    N_TOKENS,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // N_TOKENS
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    row_off = row * D
    cond_base = b * (3 * D)

    x = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    rstd = 1.0 / tl.sqrt(var + EPS)
    normed = diff * rstd

    scale = tl.load(cond_ptr + cond_base + D + offs, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(cond_ptr + cond_base + offs, mask=mask, other=0.0).to(tl.float32)
    y = normed * (1.0 + scale) + shift

    z = y * (1.0 / SOFTCAP)
    az = tl.abs(z)
    t = tl.exp2(az * (-2.8853900817779268))
    th = (1.0 - t) / (1.0 + t)
    tanh_z = tl.where(z < 0.0, -th, th)
    capped = tanh_z * SOFTCAP

    gate = tl.load(cond_ptr + cond_base + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
    out = res + gate * capped
    tl.store(out_ptr + row_off + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


class BucketVariant0Model(nn.Module):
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
        BLOCK_D = triton.next_power_of_2(D)
        grid = (B * N,)
        spec_v0_adaln_softcap_kernel[grid](
            x, residual, cond, out,
            N,
            D=D,
            BLOCK_D=BLOCK_D,
            EPS=self.eps,
            SOFTCAP=self.softcap,
            num_warps=8,
        )
        return out

# --- Specialist v1 (dit_adaln_softcap_gate_residual-wave1b-s0006) ---
@triton.jit
def spec_v1_adaln_softcap_kernel(
    x_ptr, res_ptr, cond_ptr, out_ptr,
    N_TOKENS,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // N_TOKENS
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    row_off = row * D
    cond_base = b * (3 * D)

    x = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    rstd = 1.0 / tl.sqrt(var + EPS)
    normed = diff * rstd

    scale = tl.load(cond_ptr + cond_base + D + offs, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(cond_ptr + cond_base + offs, mask=mask, other=0.0).to(tl.float32)
    y = normed * (1.0 + scale) + shift

    z = y * (1.0 / SOFTCAP)
    az = tl.abs(z)
    t = tl.exp2(az * (-2.8853900817779268))
    th = (1.0 - t) / (1.0 + t)
    tanh_z = tl.where(z < 0.0, -th, th)
    capped = tanh_z * SOFTCAP

    gate = tl.load(cond_ptr + cond_base + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
    out = res + gate * capped
    tl.store(out_ptr + row_off + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


class BucketVariant1Model(nn.Module):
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
        BLOCK_D = triton.next_power_of_2(D)
        grid = (B * N,)
        spec_v1_adaln_softcap_kernel[grid](
            x, residual, cond, out,
            N,
            D=D,
            BLOCK_D=BLOCK_D,
            EPS=self.eps,
            SOFTCAP=self.softcap,
            num_warps=16,
        )
        return out

BUCKET_NUMEL_THRESHOLDS = (
    (51420160, 1),
)

def select_bucket_slot(args, kwargs) -> int:
    numel = 0
    for a in args:
        if torch.is_tensor(a):
            numel += a.numel()
    if numel == 0 and kwargs:
        for a in kwargs.values():
            if torch.is_tensor(a):
                numel += a.numel()
    if numel <= 51420160:
        return 1
    return 0

class Model(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.v0 = BucketVariant0Model(*args, **kwargs)
        self.v1 = BucketVariant1Model(*args, **kwargs)

    def forward(self, *args, **kwargs):
        slot = select_bucket_slot(args, kwargs)
        if slot == 1:
            return self.v1(*args, **kwargs)
        return self.v0(*args, **kwargs)
