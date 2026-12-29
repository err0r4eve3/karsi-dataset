import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_qkv_rope_kernel(
    qkv_ptr, bias_ptr, out_ptr, pos_ptr,
    n_q, n_kv, total,
    stride_qkv_b, stride_qkv_s,
    stride_bias_b, stride_bias_s,
    stride_pos_b,
    head_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    ln_base: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_c = tl.program_id(0)
    row = tl.program_id(1)
    cols = pid_c * BLOCK + tl.arange(0, BLOCK)
    mask = cols < total

    qkv_base = qkv_ptr + row * stride_qkv_b
    cur = tl.load(qkv_base + cols * stride_qkv_s, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias_base = bias_ptr + row * stride_bias_b
        cur = cur + tl.load(bias_base + cols * stride_bias_s, mask=mask, other=0.0).to(tl.float32)

    half = rope_dim // 2
    is_kv = cols < (n_q + n_kv)
    local = tl.where(cols < n_q, cols, cols - n_q)
    dd = local % head_dim

    shift = tl.where(dd < half, half, -half)
    pair_col = cols + shift
    rope_mask = is_kv & (dd < rope_dim)
    pair_mask = mask & rope_mask
    pair_col = tl.where(pair_mask, pair_col, 0)
    partner = tl.load(qkv_base + pair_col * stride_qkv_s, mask=pair_mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        partner = partner + tl.load(bias_base + pair_col * stride_bias_s, mask=pair_mask, other=0.0).to(tl.float32)

    is_first = dd < half
    x1 = tl.where(is_first, cur, partner)
    x2 = tl.where(is_first, partner, cur)
    f = (dd % half).to(tl.float32)
    inv_freq = tl.exp(-(2.0 * f / rope_dim) * ln_base)
    pos = tl.load(pos_ptr + row * stride_pos_b).to(tl.float32)
    theta = pos * inv_freq
    cos_v = tl.cos(theta)
    sin_v = tl.sin(theta)
    sign = tl.where(is_first, -1.0, 1.0)
    rope_val = x1 * cos_v + sign * x2 * sin_v
    out_val = tl.where(rope_mask, rope_val, cur)

    out_off = row * total + cols
    tl.store(out_ptr + out_off, out_val, mask=mask)

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)

class Model(nn.Module):

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        a = list(args)
        def pick(names, default=None):
            for nm in names:
                if nm in kwargs:
                    return kwargs.pop(nm)
            return default
        num_heads = pick(('num_heads', 'nhead', 'n_heads', 'num_head', 'nqhead', 'n_q_heads'))
        num_kv_heads = pick(('num_kv_heads', 'nkvhead', 'n_kv_heads', 'num_kv_head', 'kv_heads', 'nkv_heads'))
        head_dim = pick(('head_dim', 'headdim', 'd_head', 'hdim', 'dhead'))
        rope_dim = pick(('rope_dim', 'ropedim', 'rotary_dim', 'rot_dim'))
        rope_base = pick(('rope_base', 'ropebase'), 10000.0)
        if num_heads is None and len(a) > 0:
            num_heads = a.pop(0)
        if num_kv_heads is None and len(a) > 0:
            num_kv_heads = a.pop(0)
        if head_dim is None and len(a) > 0:
            head_dim = a.pop(0)
        if rope_dim is None and len(a) > 0:
            rope_dim = a.pop(0)
        if len(a) > 0:
            rope_base = a.pop(0)
        if num_heads is None or num_kv_heads is None or head_dim is None or rope_dim is None:
            raise ValueError('missing params args=%r kwargs=%r' % (args, kwargs))
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_base = rope_base

    def _apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        d = self.rope_dim
        x_rope = x[..., :d]
        x_pass = x[..., d:]
        rotated = x_rope.float() * cos + _rotate_half(x_rope.float()) * sin
        rotated = rotated.to(x.dtype)
        if d < self.head_dim:
            return torch.cat([rotated, x_pass], dim=-1)
        return rotated

    def forward(self, qkv: torch.Tensor, positions: torch.Tensor, qkv_bias: torch.Tensor | None=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = self.num_heads * self.head_dim
        kv_n = self.num_kv_heads * self.head_dim
        total = n + 2 * kv_n
        B = qkv.shape[0]
        out = torch.empty((B, total), dtype=qkv.dtype, device=qkv.device)
        has_bias = qkv_bias is not None
        if has_bias:
            bias = qkv_bias
            b0 = bias.stride(0) if bias.dim() >= 2 else 0
            b1 = bias.stride(-1)
        else:
            bias = out
            b0 = 0
            b1 = 0
        pos_flat = positions.reshape(-1)
        p0 = pos_flat.stride(0)
        BLOCK = 512
        grid = (triton.cdiv(total, BLOCK), B)
        _fused_qkv_rope_kernel[grid](
            qkv, bias, out, pos_flat,
            n, kv_n, total,
            qkv.stride(0), qkv.stride(1),
            b0, b1,
            p0,
            head_dim=self.head_dim,
            rope_dim=self.rope_dim,
            ln_base=math.log(self.rope_base),
            HAS_BIAS=has_bias,
            BLOCK=BLOCK,
            num_warps=4,
        )
        q = out[:, :n].reshape(-1, self.num_heads, self.head_dim)
        k = out[:, n:n + kv_n].reshape(-1, self.num_kv_heads, self.head_dim)
        v = out[:, n + kv_n:n + 2 * kv_n].reshape(-1, self.num_kv_heads, self.head_dim)
        return (q, k, v)
