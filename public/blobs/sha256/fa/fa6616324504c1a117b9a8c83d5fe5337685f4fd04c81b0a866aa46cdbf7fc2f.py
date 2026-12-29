import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _qkv_rope_kernel(
    qkv_ptr,
    bias_ptr,
    pos_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    qkv_s0,
    qkv_s1,
    bias_s0,
    bias_s1,
    pos_s,
    N: tl.constexpr,
    KV_N: tl.constexpr,
    TOTAL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF: tl.constexpr,
    LOG2_BASE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    t = tl.program_id(1)
    offs = pid_b * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL

    row = t * qkv_s0
    x = tl.load(qkv_ptr + row + offs * qkv_s1, mask=mask, other=0.0)
    if HAS_BIAS:
        b = tl.load(bias_ptr + t * bias_s0 + offs * bias_s1, mask=mask, other=0.0)
        x = x + b

    base = tl.where(offs < N, 0, N)
    local = offs - base
    hd = local % HEAD_DIM
    j = hd % HALF
    sign = tl.where(hd < HALF, -1.0, 1.0)
    partner_off = offs + tl.where(hd < HALF, HALF, -HALF)
    rope_mask = mask & (hd < ROPE_DIM)

    xp = tl.load(qkv_ptr + row + partner_off * qkv_s1, mask=rope_mask, other=0.0)
    if HAS_BIAS:
        bp = tl.load(bias_ptr + t * bias_s0 + partner_off * bias_s1, mask=rope_mask, other=0.0)
        xp = xp + bp

    xf = x.to(tl.float32)
    xpf = xp.to(tl.float32)
    pos = tl.load(pos_ptr + t * pos_s).to(tl.float32)
    inv_freq = tl.exp2(-2.0 * j.to(tl.float32) / ROPE_DIM * LOG2_BASE)
    ang = pos * inv_freq
    c = tl.cos(ang)
    s = tl.sin(ang)
    res = xf * c + sign * xpf * s
    res = tl.where(hd < ROPE_DIM, res, xf).to(qkv_ptr.dtype.element_ty)

    tl.store(q_ptr + t * N + offs, res, mask=mask & (offs < N))
    tl.store(k_ptr + t * KV_N + (offs - N), res, mask=mask & (offs >= N) & (offs < N + KV_N))
    tl.store(v_ptr + t * KV_N + (offs - N - KV_N), x, mask=mask & (offs >= N + KV_N))


class Model(nn.Module):

    def __init__(self, num_heads: int, num_kv_heads: int, head_dim: int, rope_dim: int, rope_base: float=10000.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_base = rope_base

    def forward(self, qkv: torch.Tensor, positions: torch.Tensor, qkv_bias: torch.Tensor | None=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        head_dim = self.head_dim
        num_heads = self.num_heads
        num_kv_heads = self.num_kv_heads
        rope_dim = self.rope_dim
        n = num_heads * head_dim
        kv_n = num_kv_heads * head_dim
        total = n + 2 * kv_n

        qkv2 = qkv if qkv.dim() == 2 else qkv.reshape(-1, total)
        T = qkv2.shape[0]
        pos = positions if positions.dim() == 1 else positions.reshape(-1)
        pos_s = pos.stride(0)

        q = torch.empty((T, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
        k = torch.empty((T, num_kv_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
        v = torch.empty((T, num_kv_heads, head_dim), device=qkv.device, dtype=qkv.dtype)

        if qkv_bias is not None:
            b = qkv_bias
            if b.dim() == 1:
                b = b.unsqueeze(0)
            b = torch.broadcast_to(b, (T, total))
            bias_ptr = b
            bs0, bs1 = b.stride(0), b.stride(1)
            has_bias = True
        else:
            bias_ptr = qkv2
            bs0 = 0
            bs1 = 0
            has_bias = False

        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK), T)
        _qkv_rope_kernel[grid](
            qkv2, bias_ptr, pos,
            q, k, v,
            qkv2.stride(0), qkv2.stride(1),
            bs0, bs1, pos_s,
            N=n, KV_N=kv_n, TOTAL=total,
            HEAD_DIM=head_dim, ROPE_DIM=rope_dim, HALF=rope_dim // 2,
            LOG2_BASE=math.log2(self.rope_base),
            HAS_BIAS=has_bias,
            BLOCK=BLOCK,
            num_warps=4,
            num_stages=1,
        )
        return (q, k, v)
