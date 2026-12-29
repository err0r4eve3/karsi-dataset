import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _apply_chunk(normed, off, cond_ptr, c_base, D: tl.constexpr,
                 res_ptr, r_base, out_ptr, o_base,
                 C_SD: tl.constexpr, R_SD: tl.constexpr, O_SD: tl.constexpr,
                 SOFTCAP: tl.constexpr, MASKED: tl.constexpr, mask):
    if MASKED:
        shift = tl.load(cond_ptr + c_base + off * C_SD, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        scale = tl.load(cond_ptr + c_base + (D + off) * C_SD, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    else:
        shift = tl.load(cond_ptr + c_base + off * C_SD, eviction_policy="evict_last").to(tl.float32)
        scale = tl.load(cond_ptr + c_base + (D + off) * C_SD, eviction_policy="evict_last").to(tl.float32)
    y = normed * (1.0 + scale) + shift
    z = y * (1.0 / SOFTCAP)
    e = tl.exp2(z * 2.8853900817779268)
    capped = SOFTCAP * (1.0 - 2.0 / (e + 1.0))
    if MASKED:
        gate = tl.load(cond_ptr + c_base + (2 * D + off) * C_SD, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        res = tl.load(res_ptr + r_base + off * R_SD, mask=mask, other=0.0).to(tl.float32)
    else:
        gate = tl.load(cond_ptr + c_base + (2 * D + off) * C_SD, eviction_policy="evict_last").to(tl.float32)
        res = tl.load(res_ptr + r_base + off * R_SD).to(tl.float32)
    out = res + gate * capped
    if MASKED:
        tl.store(out_ptr + o_base + off * O_SD, out.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(out_ptr + o_base + off * O_SD, out.to(out_ptr.dtype.element_ty))


@triton.jit
def _adaln_softcap_residual_kernel(
    x_ptr, res_ptr, cond_ptr, out_ptr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    X_SB: tl.constexpr, X_SN: tl.constexpr, X_SD: tl.constexpr,
    R_SB: tl.constexpr, R_SN: tl.constexpr, R_SD: tl.constexpr,
    O_SB: tl.constexpr, O_SN: tl.constexpr, O_SD: tl.constexpr,
    C_SB: tl.constexpr, C_SD: tl.constexpr,
    EPS: tl.constexpr, SOFTCAP: tl.constexpr,
):
    n = tl.program_id(0)
    b = tl.program_id(1)
    x_base = b * X_SB + n * X_SN
    r_base = b * R_SB + n * R_SN
    o_base = b * O_SB + n * O_SN
    c_base = b * C_SB

    if D == 3072:
        offs = tl.arange(0, 1024)
        x0 = tl.load(x_ptr + x_base + offs * X_SD).to(tl.float32)
        x1 = tl.load(x_ptr + x_base + (1024 + offs) * X_SD).to(tl.float32)
        x2 = tl.load(x_ptr + x_base + (2048 + offs) * X_SD).to(tl.float32)
        mean = tl.sum(x0 + x1 + x2, axis=0) * (1.0 / 3072.0)
        d0 = x0 - mean
        d1 = x1 - mean
        d2 = x2 - mean
        var = tl.sum(d0 * d0 + d1 * d1 + d2 * d2, axis=0) * (1.0 / 3072.0)
        rstd = tl.rsqrt(var + EPS)
        _apply_chunk(d0 * rstd, offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, False, offs)
        _apply_chunk(d1 * rstd, 1024 + offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, False, offs)
        _apply_chunk(d2 * rstd, 2048 + offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, False, offs)
    elif D == 4096:
        offs = tl.arange(0, 1024)
        x0 = tl.load(x_ptr + x_base + offs * X_SD).to(tl.float32)
        x1 = tl.load(x_ptr + x_base + (1024 + offs) * X_SD).to(tl.float32)
        x2 = tl.load(x_ptr + x_base + (2048 + offs) * X_SD).to(tl.float32)
        x3 = tl.load(x_ptr + x_base + (3072 + offs) * X_SD).to(tl.float32)
        mean = tl.sum(x0 + x1 + x2 + x3, axis=0) * (1.0 / 4096.0)
        d0 = x0 - mean
        d1 = x1 - mean
        d2 = x2 - mean
        d3 = x3 - mean
        var = tl.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, axis=0) * (1.0 / 4096.0)
        rstd = tl.rsqrt(var + EPS)
        _apply_chunk(d0 * rstd, offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, False, offs)
        _apply_chunk(d1 * rstd, 1024 + offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, False, offs)
        _apply_chunk(d2 * rstd, 2048 + offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, False, offs)
        _apply_chunk(d3 * rstd, 3072 + offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, False, offs)
    elif D == 2560:
        offs = tl.arange(0, 512)
        x0 = tl.load(x_ptr + x_base + offs * X_SD).to(tl.float32)
        x1 = tl.load(x_ptr + x_base + (512 + offs) * X_SD).to(tl.float32)
        x2 = tl.load(x_ptr + x_base + (1024 + offs) * X_SD).to(tl.float32)
        x3 = tl.load(x_ptr + x_base + (1536 + offs) * X_SD).to(tl.float32)
        x4 = tl.load(x_ptr + x_base + (2048 + offs) * X_SD).to(tl.float32)
        mean = tl.sum(x0 + x1 + x2 + x3 + x4, axis=0) * (1.0 / 2560.0)
        d0 = x0 - mean
        d1 = x1 - mean
        d2 = x2 - mean
        d3 = x3 - mean
        d4 = x4 - mean
        var = tl.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4, axis=0) * (1.0 / 2560.0)
        rstd = tl.rsqrt(var + EPS)
        _apply_chunk(d0 * rstd, offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, False, offs)
        _apply_chunk(d1 * rstd, 512 + offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, False, offs)
        _apply_chunk(d2 * rstd, 1024 + offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, False, offs)
        _apply_chunk(d3 * rstd, 1536 + offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, False, offs)
        _apply_chunk(d4 * rstd, 2048 + offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, False, offs)
    else:
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + x_base + offs * X_SD, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / D
        rstd = tl.rsqrt(var + EPS)
        _apply_chunk(diff * rstd, offs, cond_ptr, c_base, D, res_ptr, r_base, out_ptr, o_base, C_SD, R_SD, O_SD, SOFTCAP, True, mask)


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
        _adaln_softcap_residual_kernel[(N, B)](
            x, residual, cond, out,
            D=D,
            BLOCK_D=BLOCK_D,
            X_SB=x.stride(0), X_SN=x.stride(1), X_SD=x.stride(2),
            R_SB=residual.stride(0), R_SN=residual.stride(1), R_SD=residual.stride(2),
            O_SB=out.stride(0), O_SN=out.stride(1), O_SD=out.stride(2),
            C_SB=cond.stride(0), C_SD=cond.stride(1),
            EPS=tl.constexpr(float(self.eps)), SOFTCAP=tl.constexpr(float(self.softcap)),
            num_warps=8, num_stages=1,
        )
        return out
