import math

import torch
import torch.nn as nn
import triton
import triton.language as tl

NUM_WARPS = 4
NUM_STAGES = 1


@triton.jit
def _fused_qkv_rope_1cta_kernel(
    qkv_ptr,
    pos_ptr,
    out_ptr,
    qk_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    half_rope: tl.constexpr,
    neg_log2_base_div_rope: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    PASS_BLOCK: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    EVEN_PASS: tl.constexpr,
):
    pos = tl.load(pos_ptr).to(tl.float32)
    d_offs = tl.arange(0, HALF_BLOCK)
    if EVEN_HALF:
        d_mask = d_offs < half_rope
    else:
        d_mask = d_offs < half_rope

    freq = tl.exp2(d_offs.to(tl.float32) * (2.0 * neg_log2_base_div_rope))
    angles = pos * freq
    cos = tl.cos(angles)
    sin = tl.sin(angles)

    for h in range(qk_heads):
        base1 = h * head_dim + d_offs
        base2 = base1 + half_rope
        if EVEN_HALF:
            x1 = tl.load(qkv_ptr + base1).to(tl.float32)
            x2 = tl.load(qkv_ptr + base2).to(tl.float32)
        else:
            x1 = tl.load(qkv_ptr + base1, mask=d_mask, other=0.0).to(tl.float32)
            x2 = tl.load(qkv_ptr + base2, mask=d_mask, other=0.0).to(tl.float32)
        o1 = (x1 * cos - x2 * sin).to(qkv_ptr.dtype.element_ty)
        o2 = (x2 * cos + x1 * sin).to(qkv_ptr.dtype.element_ty)
        if EVEN_HALF:
            tl.store(out_ptr + base1, o1)
            tl.store(out_ptr + base2, o2)
        else:
            tl.store(out_ptr + base1, o1, mask=d_mask)
            tl.store(out_ptr + base2, o2, mask=d_mask)

        if HAS_PASS:
            p_offs = tl.arange(0, PASS_BLOCK)
            p_idx = h * head_dim + rope_dim + p_offs
            if EVEN_PASS:
                xp = tl.load(qkv_ptr + p_idx)
                tl.store(out_ptr + p_idx, xp)
            else:
                p_mask = p_offs < (head_dim - rope_dim)
                xp = tl.load(qkv_ptr + p_idx, mask=p_mask, other=0.0)
                tl.store(out_ptr + p_idx, xp, mask=p_mask)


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
    EVEN_HALF: tl.constexpr,
    EVEN_PASS: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)

    qk_heads = num_heads + num_kv_heads
    d_offs = tl.arange(0, HALF_BLOCK)
    if EVEN_HALF:
        d_mask = d_offs < half_rope
    else:
        d_mask = d_offs < half_rope

    row_base = qkv_ptr + pid_m * qkv_row_stride
    base1 = pid_h * head_dim + d_offs
    base2 = base1 + half_rope

    x1 = tl.load(row_base + base1, mask=d_mask, other=0.0)
    x2 = tl.load(row_base + base2, mask=d_mask, other=0.0)
    if HAS_BIAS:
        x1 = x1 + tl.load(bias_ptr + base1, mask=d_mask, other=0.0)
        x2 = x2 + tl.load(bias_ptr + base2, mask=d_mask, other=0.0)

    if pid_h < qk_heads:
        pos = tl.load(pos_ptr + pid_m).to(tl.float32)
        freq = tl.exp2(d_offs.to(tl.float32) * (2.0 * neg_log2_base_div_rope))
        angles = pos * freq
        cos = tl.cos(angles)
        sin = tl.sin(angles)
        x1_f = x1.to(tl.float32)
        x2_f = x2.to(tl.float32)
        o1 = (x1_f * cos - x2_f * sin).to(qkv_ptr.dtype.element_ty)
        o2 = (x2_f * cos + x1_f * sin).to(qkv_ptr.dtype.element_ty)
    else:
        o1 = x1
        o2 = x2

    if pid_h < num_heads:
        out_off = pid_m * (num_heads * head_dim) + pid_h * head_dim
    elif pid_h < qk_heads:
        out_off = M * (num_heads * head_dim) + pid_m * (num_kv_heads * head_dim) + (pid_h - num_heads) * head_dim
    else:
        out_off = M * (qk_heads * head_dim) + pid_m * (num_kv_heads * head_dim) + (pid_h - qk_heads) * head_dim

    out_base = out_ptr + out_off
    tl.store(out_base + d_offs, o1, mask=d_mask)
    tl.store(out_base + d_offs + half_rope, o2, mask=d_mask)

    if HAS_PASS:
        p_offs = tl.arange(0, PASS_BLOCK)
        p_mask = p_offs < (head_dim - rope_dim)
        p_idx = pid_h * head_dim + rope_dim + p_offs
        xp = tl.load(row_base + p_idx, mask=p_mask, other=0.0)
        if HAS_BIAS:
            xp = xp + tl.load(bias_ptr + p_idx, mask=p_mask, other=0.0)
        tl.store(out_base + rope_dim + p_offs, xp, mask=p_mask)


class Model(nn.Module):

    def __init__(self, num_heads: int, num_kv_heads: int, head_dim: int, rope_dim: int, rope_base: float = 10000.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_base = rope_base
        self._qk_heads = num_heads + num_kv_heads
        self._total_heads = num_heads + 2 * num_kv_heads
        self._total_dim = self._total_heads * head_dim
        self._q_dim = num_heads * head_dim
        self._kv_dim = num_kv_heads * head_dim
        self._qk_dim = self._q_dim + self._kv_dim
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
        if qkv_bias is None and qkv.numel() == total_dim and qkv.is_contiguous() and positions.is_contiguous():
            qk_dim = self._qk_dim
            out_buf = torch.empty((qk_dim,), dtype=qkv.dtype, device=qkv.device)
            _fused_qkv_rope_1cta_kernel[(1,)](
                qkv,
                positions,
                out_buf,
                qk_heads=self._qk_heads,
                head_dim=self.head_dim,
                rope_dim=self.rope_dim,
                half_rope=self._half_rope,
                neg_log2_base_div_rope=self._neg_log2_base_div_rope,
                HAS_PASS=self._has_pass,
                HALF_BLOCK=self._half_block,
                PASS_BLOCK=self._pass_block,
                EVEN_HALF=self._even_half,
                EVEN_PASS=self._even_pass,
                num_warps=NUM_WARPS,
                num_stages=NUM_STAGES,
            )
            n = self._q_dim
            return (
                out_buf[:n].view(1, self.num_heads, self.head_dim),
                out_buf[n:].view(1, self.num_kv_heads, self.head_dim),
                qkv.view(total_dim)[qk_dim:].view(1, self.num_kv_heads, self.head_dim),
            )

        qkv_2d = qkv.reshape(-1, total_dim)
        if not qkv_2d.is_contiguous():
            qkv_2d = qkv_2d.contiguous()
        M = qkv_2d.shape[0]
        pos_1d = positions.reshape(-1)
        if not pos_1d.is_contiguous():
            pos_1d = pos_1d.contiguous()

        out_buf = torch.empty((M * total_dim,), dtype=qkv.dtype, device=qkv.device)
        n = M * self._q_dim
        kv_n = M * self._kv_dim
        q = out_buf[:n].view(M, self.num_heads, self.head_dim)
        k = out_buf[n:n + kv_n].view(M, self.num_kv_heads, self.head_dim)
        v = out_buf[n + kv_n:].view(M, self.num_kv_heads, self.head_dim)

        has_bias = qkv_bias is not None
        bias_ptr = qkv_bias.reshape(-1) if has_bias else qkv_2d

        _fused_qkv_rope_kernel[(self._total_heads, M)](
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
            EVEN_HALF=self._even_half,
            EVEN_PASS=self._even_pass,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
        return (q, k, v)
