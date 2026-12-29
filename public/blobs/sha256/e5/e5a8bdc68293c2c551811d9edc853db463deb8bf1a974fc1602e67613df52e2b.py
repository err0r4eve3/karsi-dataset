import math

import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK_H = 2
NUM_WARPS = 4
NUM_STAGES = 1


@triton.jit
def _fused_qkv_rope_kernel(
    qkv_ptr,
    bias_ptr,
    pos_ptr,
    out_ptr,
    M,
    qkv_row_stride,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    half_rope: tl.constexpr,
    neg_log2_base_div_rope: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    PASS_BLOCK: tl.constexpr,
    BLOCK_H_C: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    EVEN_PASS: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)

    qk_heads = num_heads + num_kv_heads
    total_heads = num_heads + 2 * num_kv_heads

    h_start = pid_h * BLOCK_H_C
    h_offs = h_start + tl.arange(0, BLOCK_H_C)
    h_mask = h_offs < total_heads

    d_offs = tl.arange(0, HALF_BLOCK)
    if EVEN_HALF:
        d_mask = h_mask[:, None]
    else:
        d_mask = h_mask[:, None] & (d_offs[None, :] < half_rope)

    row_base = qkv_ptr + pid_m * qkv_row_stride
    base1 = h_offs[:, None] * head_dim + d_offs[None, :]
    base2 = base1 + half_rope

    x1 = tl.load(row_base + base1, mask=d_mask, other=0.0)
    x2 = tl.load(row_base + base2, mask=d_mask, other=0.0)
    if HAS_BIAS:
        b1 = tl.load(bias_ptr + base1, mask=d_mask, other=0.0)
        b2 = tl.load(bias_ptr + base2, mask=d_mask, other=0.0)
        x1 = x1 + b1
        x2 = x2 + b2

    if h_start < qk_heads:
        pos = tl.load(pos_ptr + pid_m).to(tl.float32)
        freq = tl.exp2(d_offs.to(tl.float32) * (2.0 * neg_log2_base_div_rope))
        angles = pos * freq
        cos = tl.cos(angles)[None, :]
        sin = tl.sin(angles)[None, :]

        x1_f = x1.to(tl.float32)
        x2_f = x2.to(tl.float32)
        r1 = (x1_f * cos - x2_f * sin).to(qkv_ptr.dtype.element_ty)
        r2 = (x2_f * cos + x1_f * sin).to(qkv_ptr.dtype.element_ty)

        is_qk = (h_offs < qk_heads)[:, None]
        o1 = tl.where(is_qk, r1, x1)
        o2 = tl.where(is_qk, r2, x2)
    else:
        o1 = x1
        o2 = x2

    # Compute integer offset into unified out_buf ([Q: M*H*D, K: M*KV*D, V: M*KV*D])
    is_q = h_offs < num_heads
    is_k = (h_offs >= num_heads) & (h_offs < qk_heads)

    q_off = pid_m * (num_heads * head_dim) + h_offs * head_dim
    k_off = M * (num_heads * head_dim) + pid_m * (num_kv_heads * head_dim) + (h_offs - num_heads) * head_dim
    v_off = M * (qk_heads * head_dim) + pid_m * (num_kv_heads * head_dim) + (h_offs - qk_heads) * head_dim

    out_row_off = tl.where(is_q, q_off, tl.where(is_k, k_off, v_off))[:, None]
    out_base = out_ptr + out_row_off
    tl.store(out_base + d_offs[None, :], o1, mask=d_mask)
    tl.store(out_base + d_offs[None, :] + half_rope, o2, mask=d_mask)

    if HAS_PASS:
        p_offs = tl.arange(0, PASS_BLOCK)
        if EVEN_PASS:
            p_mask = h_mask[:, None]
        else:
            p_mask = h_mask[:, None] & (p_offs[None, :] < (head_dim - rope_dim))
        p_idx = h_offs[:, None] * head_dim + rope_dim + p_offs[None, :]
        xp = tl.load(row_base + p_idx, mask=p_mask, other=0.0)
        if HAS_BIAS:
            xp = xp + tl.load(bias_ptr + p_idx, mask=p_mask, other=0.0)
        tl.store(out_base + rope_dim + p_offs[None, :], xp, mask=p_mask)


class Model(nn.Module):

    def __init__(self, num_heads: int, num_kv_heads: int, head_dim: int, rope_dim: int, rope_base: float = 10000.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_base = rope_base
        self._total_heads = num_heads + 2 * num_kv_heads
        self._total_dim = self._total_heads * head_dim
        self._half_rope = rope_dim // 2
        self._half_block = triton.next_power_of_2(max(self._half_rope, 1))
        self._pass_dim = head_dim - rope_dim
        self._has_pass = self._pass_dim > 0
        self._pass_block = triton.next_power_of_2(max(self._pass_dim, 1))
        self._even_half = self._half_rope == self._half_block
        self._even_pass = self._pass_dim == self._pass_block
        self._neg_log2_base_div_rope = -math.log2(float(rope_base)) / float(rope_dim)

    def forward(self, qkv: torch.Tensor, positions: torch.Tensor, qkv_bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total_dim = self._total_dim
        qkv_2d = qkv.reshape(-1, total_dim)
        if not qkv_2d.is_contiguous():
            qkv_2d = qkv_2d.contiguous()
        M = qkv_2d.shape[0]
        pos_1d = positions.reshape(-1)
        if not pos_1d.is_contiguous():
            pos_1d = pos_1d.contiguous()

        out_buf = torch.empty((M * total_dim,), dtype=qkv.dtype, device=qkv.device)
        n = M * self.num_heads * self.head_dim
        kv_n = M * self.num_kv_heads * self.head_dim
        q = out_buf[:n].view(M, self.num_heads, self.head_dim)
        k = out_buf[n:n + kv_n].view(M, self.num_kv_heads, self.head_dim)
        v = out_buf[n + kv_n:].view(M, self.num_kv_heads, self.head_dim)

        has_bias = qkv_bias is not None
        bias_ptr = qkv_bias.reshape(-1) if has_bias else qkv_2d

        grid = (triton.cdiv(self._total_heads, BLOCK_H), M)
        _fused_qkv_rope_kernel[grid](
            qkv_2d,
            bias_ptr,
            pos_1d,
            out_buf,
            M,
            qkv_2d.stride(0),
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            rope_dim=self.rope_dim,
            half_rope=self._half_rope,
            neg_log2_base_div_rope=self._neg_log2_base_div_rope,
            HAS_BIAS=has_bias,
            HAS_PASS=self._has_pass,
            HALF_BLOCK=self._half_block,
            PASS_BLOCK=self._pass_block,
            BLOCK_H_C=BLOCK_H,
            EVEN_HALF=self._even_half,
            EVEN_PASS=self._even_pass,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
        return (q, k, v)
