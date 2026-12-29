import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _adaln_softcap_residual_kernel(
    x_ptr, res_ptr, cond_ptr, out_ptr,
    N, M_BLOCKS,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
    X_SB: tl.constexpr, X_SN: tl.constexpr, X_SD: tl.constexpr,
    R_SB: tl.constexpr, R_SN: tl.constexpr, R_SD: tl.constexpr,
    O_SB: tl.constexpr, O_SN: tl.constexpr, O_SD: tl.constexpr,
    C_SB: tl.constexpr, C_SD: tl.constexpr,
    EPS: tl.constexpr, SOFTCAP: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // M_BLOCKS
    m = pid - b * M_BLOCKS

    offs = tl.arange(0, BLOCK_D)
    mask_d = offs < D

    c_base = b * C_SB
    shift = tl.load(cond_ptr + c_base + offs * C_SD, mask=mask_d, other=0.0, eviction_policy="evict_last").to(tl.float32)
    scale = tl.load(cond_ptr + c_base + (D + offs) * C_SD, mask=mask_d, other=0.0, eviction_policy="evict_last").to(tl.float32)
    gate = tl.load(cond_ptr + c_base + (2 * D + offs) * C_SD, mask=mask_d, other=0.0, eviction_policy="evict_last").to(tl.float32)

    row0 = m * ROWS
    for i in range(ROWS):
        row = row0 + i
        mask = mask_d & (row < N)
        x_base = b * X_SB + row * X_SN
        if EVICT_FIRST:
            x = tl.load(x_ptr + x_base + offs * X_SD, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        else:
            x = tl.load(x_ptr + x_base + offs * X_SD, mask=mask, other=0.0).to(tl.float32)

        mean = tl.sum(x, axis=0) / D
        diff = tl.where(mask_d, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / D
        rstd = tl.rsqrt(var + EPS)
        normed = diff * rstd

        y = normed * (1.0 + scale) + shift
        z = y * (1.0 / SOFTCAP)
        az = tl.minimum(tl.abs(z), 20.0)
        e = tl.exp2(az * 2.8853900817779268)
        th = (e - 1.0) / (e + 1.0)
        capped = SOFTCAP * tl.where(z >= 0.0, th, -th)

        r_base = b * R_SB + row * R_SN
        if EVICT_FIRST:
            res = tl.load(res_ptr + r_base + offs * R_SD, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        else:
            res = tl.load(res_ptr + r_base + offs * R_SD, mask=mask, other=0.0).to(tl.float32)

        out = res + gate * capped
        o_base = b * O_SB + row * O_SN
        tl.store(out_ptr + o_base + offs * O_SD, out.to(out_ptr.dtype.element_ty), mask=mask)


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
        out = torch.empty(x.shape, dtype=orig_dtype, device=x.device)
        BLOCK_D = 1 << (D - 1).bit_length()
        ROWS = 2
        M_BLOCKS = (N + ROWS - 1) // ROWS
        EVICT_FIRST = (B * N * D * 6) > (54 * 1024 * 1024)
        _adaln_softcap_residual_kernel[(B * M_BLOCKS,)](
            x, residual, cond, out,
            N, M_BLOCKS,
            D=D,
            BLOCK_D=BLOCK_D,
            ROWS=ROWS,
            EVICT_FIRST=EVICT_FIRST,
            X_SB=x.stride(0), X_SN=x.stride(1), X_SD=x.stride(2),
            R_SB=residual.stride(0), R_SN=residual.stride(1), R_SD=residual.stride(2),
            O_SB=out.stride(0), O_SN=out.stride(1), O_SD=out.stride(2),
            C_SB=cond.stride(0), C_SD=cond.stride(1),
            EPS=float(self.eps), SOFTCAP=float(self.softcap),
            num_warps=16, num_stages=1,
        )
        return out
