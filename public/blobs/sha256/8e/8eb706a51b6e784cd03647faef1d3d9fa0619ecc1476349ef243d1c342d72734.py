import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaln_softcap_kernel(
    x_ptr, res_ptr, cond_ptr, out_ptr,
    N_TOKENS,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    NCHUNK: tl.constexpr,
    EXACT: tl.constexpr,
    EPS: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // N_TOKENS
    lane = tl.arange(0, CHUNK)
    row_base = row * D
    cond_base = b * (3 * D)

    xs = []
    acc_s = tl.zeros([CHUNK], dtype=tl.float32)
    for i in tl.static_range(NCHUNK):
        c = i * CHUNK + lane
        if EXACT:
            xi = tl.load(x_ptr + row_base + c).to(tl.float32)
        else:
            xi = tl.load(x_ptr + row_base + c, mask=c < D, other=0.0).to(tl.float32)
        xs.append(xi)
        acc_s += xi
    mean = tl.sum(acc_s, axis=0) / D

    acc_q = tl.zeros([CHUNK], dtype=tl.float32)
    for i in tl.static_range(NCHUNK):
        d = xs[i] - mean
        if not EXACT:
            c = i * CHUNK + lane
            d = tl.where(c < D, d, 0.0)
        acc_q += d * d
    var = tl.sum(acc_q, axis=0) / D
    rstd = 1.0 / tl.sqrt(var + EPS)

    for i in tl.static_range(NCHUNK):
        c = i * CHUNK + lane
        if EXACT:
            scale = tl.load(cond_ptr + cond_base + D + c).to(tl.float32)
            shift = tl.load(cond_ptr + cond_base + c).to(tl.float32)
            gate = tl.load(cond_ptr + cond_base + 2 * D + c).to(tl.float32)
            res = tl.load(res_ptr + row_base + c).to(tl.float32)
        else:
            m = c < D
            scale = tl.load(cond_ptr + cond_base + D + c, mask=m, other=0.0).to(tl.float32)
            shift = tl.load(cond_ptr + cond_base + c, mask=m, other=0.0).to(tl.float32)
            gate = tl.load(cond_ptr + cond_base + 2 * D + c, mask=m, other=0.0).to(tl.float32)
            res = tl.load(res_ptr + row_base + c, mask=m, other=0.0).to(tl.float32)
        y = (xs[i] - mean) * rstd * (1.0 + scale) + shift
        z = y * (1.0 / SOFTCAP)
        az = tl.abs(z)
        t = tl.exp2(az * (-2.8853900817779268))
        th = (1.0 - t) / (1.0 + t)
        tanh_z = tl.where(z < 0.0, -th, th)
        capped = tanh_z * SOFTCAP
        out = res + gate * capped
        if EXACT:
            tl.store(out_ptr + row_base + c, out.to(out_ptr.dtype.element_ty))
        else:
            tl.store(out_ptr + row_base + c, out.to(out_ptr.dtype.element_ty), mask=c < D)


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
        max_c = min(4096, triton.next_power_of_2(D))
        c = max_c
        while c > 32 and D % c != 0:
            c //= 2
        if D % c == 0:
            CHUNK = c
            NCHUNK = D // c
            EXACT = True
        else:
            CHUNK = max_c
            NCHUNK = (D + CHUNK - 1) // CHUNK
            EXACT = False
        num_warps = max(1, min(8, CHUNK // 256))
        grid = (B * N,)
        _adaln_softcap_kernel[grid](
            x, residual, cond, out,
            N,
            D=D,
            CHUNK=CHUNK,
            NCHUNK=NCHUNK,
            EXACT=EXACT,
            EPS=self.eps,
            SOFTCAP=self.softcap,
            num_warps=num_warps,
        )
        return out
