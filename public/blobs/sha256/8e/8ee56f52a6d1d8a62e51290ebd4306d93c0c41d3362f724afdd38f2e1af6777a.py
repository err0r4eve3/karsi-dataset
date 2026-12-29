import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


BLOCK_H = 1
NUM_WARPS = 1
NUM_STAGES = 1


@triton.jit
def _fused_qkv_rope_kernel(
    qkv_ptr,
    pos_ptr,
    bias_ptr,
    out_ptr,
    stride_qkv_t,
    stride_out_t,
    NUM_QK_HEADS: tl.constexpr,
    NUM_OUT_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    HALF_ROPE_PAD: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    PASS_DIM: tl.constexpr,
    PASS_PAD: tl.constexpr,
    NEG_LOG2_BASE_OVER_D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_PASS: tl.constexpr,
    IS_SINGLE_TOKEN: tl.constexpr,
    EVEN_H: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_h = tl.program_id(0)

    if IS_SINGLE_TOKEN:
        pos = tl.load(pos_ptr).to(tl.float32)
        qkv_t_ptr = qkv_ptr
        out_t_ptr = out_ptr
    else:
        pid_t = tl.program_id(1)
        pos = tl.load(pos_ptr + pid_t).to(tl.float32)
        qkv_t_ptr = qkv_ptr + pid_t.to(tl.int64) * stride_qkv_t
        out_t_ptr = out_ptr + pid_t.to(tl.int64) * stride_out_t

    d_offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, HALF_ROPE_PAD), HALF_ROPE_PAD), HALF_ROPE_PAD)
    inv_freq = tl.exp2(d_offs.to(tl.float32) * NEG_LOG2_BASE_OVER_D)
    freqs = pos * inv_freq
    inv_2pi = 0.15915494309189535
    two_pi = 6.283185307179586
    k = tl.inline_asm_elementwise(
        "cvt.rni.f32.f32 $0, $1;",
        "=f,f",
        [freqs * inv_2pi],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    fr = freqs - k * two_pi
    cos = tl.inline_asm_elementwise(
        "cos.approx.ftz.f32 $0, $1;",
        "=f,f",
        [fr],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    sin = tl.inline_asm_elementwise(
        "sin.approx.ftz.f32 $0, $1;",
        "=f,f",
        [fr],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    head_base = h_offs[:, None] * HEAD_DIM
    offs1 = head_base + d_offs[None, :]
    offs2 = offs1 + HALF_ROPE

    if EVEN_H and EVEN_D:
        x1 = tl.load(qkv_t_ptr + offs1)
        x2 = tl.load(qkv_t_ptr + offs2)
        if HAS_BIAS:
            b1 = tl.load(bias_ptr + offs1)
            b2 = tl.load(bias_ptr + offs2)
            x1 = x1 + b1
            x2 = x2 + b2
    else:
        h_mask = h_offs < NUM_OUT_HEADS
        d_mask = d_offs < HALF_ROPE
        mask = h_mask[:, None] & d_mask[None, :]
        x1 = tl.load(qkv_t_ptr + offs1, mask=mask, other=0.0)
        x2 = tl.load(qkv_t_ptr + offs2, mask=mask, other=0.0)
        if HAS_BIAS:
            b1 = tl.load(bias_ptr + offs1, mask=mask, other=0.0)
            b2 = tl.load(bias_ptr + offs2, mask=mask, other=0.0)
            x1 = x1 + b1
            x2 = x2 + b2

    x1_f = x1.to(tl.float32)
    x2_f = x2.to(tl.float32)
    r1 = x1_f * cos[None, :] - x2_f * sin[None, :]
    r2 = x2_f * cos[None, :] + x1_f * sin[None, :]

    if HAS_BIAS:
        is_qk = h_offs[:, None] < NUM_QK_HEADS
        y1 = tl.where(is_qk, r1.to(out_ptr.dtype.element_ty), x1.to(out_ptr.dtype.element_ty))
        y2 = tl.where(is_qk, r2.to(out_ptr.dtype.element_ty), x2.to(out_ptr.dtype.element_ty))
    else:
        y1 = r1.to(out_ptr.dtype.element_ty)
        y2 = r2.to(out_ptr.dtype.element_ty)

    if EVEN_H and EVEN_D:
        tl.store(out_t_ptr + offs1, y1)
        tl.store(out_t_ptr + offs2, y2)
    else:
        h_mask = h_offs < NUM_OUT_HEADS
        d_mask = d_offs < HALF_ROPE
        mask = h_mask[:, None] & d_mask[None, :]
        tl.store(out_t_ptr + offs1, y1, mask=mask)
        tl.store(out_t_ptr + offs2, y2, mask=mask)

    if HAS_PASS:
        p_offs = tl.arange(0, PASS_PAD)
        p_mask = (h_offs[:, None] < NUM_OUT_HEADS) & (p_offs[None, :] < PASS_DIM)
        p_idx = head_base + ROPE_DIM + p_offs[None, :]
        xp = tl.load(qkv_t_ptr + p_idx, mask=p_mask, other=0.0)
        if HAS_BIAS:
            bp = tl.load(bias_ptr + p_idx, mask=p_mask, other=0.0)
            xp = xp + bp
        tl.store(out_t_ptr + p_idx, xp.to(out_ptr.dtype.element_ty), mask=p_mask)


class Model(nn.Module):

    def __init__(self, num_heads: int, num_kv_heads: int, head_dim: int, rope_dim: int, rope_base: float = 10000.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_base = float(rope_base)
        self._num_qk_heads = num_heads + num_kv_heads
        self._num_total_heads = num_heads + 2 * num_kv_heads
        self._qkv_dim = self._num_total_heads * head_dim
        self._v_offset = self._num_qk_heads * head_dim
        self._half_rope = rope_dim // 2
        self._half_rope_pad = triton.next_power_of_2(self._half_rope)
        self._even_d = self._half_rope == self._half_rope_pad
        self._pass_dim = head_dim - rope_dim
        self._pass_pad = triton.next_power_of_2(max(1, self._pass_dim))
        self._has_pass = self._pass_dim > 0
        self._neg_log2_base_over_d = -2.0 * math.log2(self.rope_base) / float(rope_dim)

    def forward(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        qkv_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if qkv.stride(-1) != 1:
            qkv = qkv.contiguous()
        qkv_2d = qkv if qkv.ndim == 2 else qkv.reshape(-1, self._qkv_dim)
        T = qkv_2d.shape[0]
        if positions.ndim != 1 or not positions.is_contiguous():
            positions = positions.reshape(-1).contiguous()

        has_bias = qkv_bias is not None
        if has_bias:
            if not qkv_bias.is_contiguous():
                qkv_bias = qkv_bias.contiguous()
            num_out_heads = self._num_total_heads
            out = torch.empty((T, num_out_heads, self.head_dim), dtype=qkv.dtype, device=qkv.device)
            bias_ptr = qkv_bias
        else:
            num_out_heads = self._num_qk_heads
            out = torch.empty((T, num_out_heads, self.head_dim), dtype=qkv.dtype, device=qkv.device)
            bias_ptr = qkv_2d

        is_single_token = T == 1
        even_h = (num_out_heads % BLOCK_H) == 0
        grid = (triton.cdiv(num_out_heads, BLOCK_H), 1 if is_single_token else T)
        _fused_qkv_rope_kernel[grid](
            qkv_2d,
            positions,
            bias_ptr,
            out,
            qkv_2d.stride(0),
            out.stride(0),
            NUM_QK_HEADS=self._num_qk_heads,
            NUM_OUT_HEADS=num_out_heads,
            HEAD_DIM=self.head_dim,
            HALF_ROPE=self._half_rope,
            HALF_ROPE_PAD=self._half_rope_pad,
            ROPE_DIM=self.rope_dim,
            PASS_DIM=self._pass_dim,
            PASS_PAD=self._pass_pad,
            NEG_LOG2_BASE_OVER_D=self._neg_log2_base_over_d,
            HAS_BIAS=has_bias,
            HAS_PASS=self._has_pass,
            IS_SINGLE_TOKEN=is_single_token,
            EVEN_H=even_h,
            EVEN_D=self._even_d,
            BLOCK_H=BLOCK_H,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )

        q = out[:, :self.num_heads, :]
        k = out[:, self.num_heads:self._num_qk_heads, :]
        if has_bias:
            v = out[:, self._num_qk_heads:, :]
        else:
            v = qkv_2d[:, self._v_offset:self._qkv_dim].view(T, self.num_kv_heads, self.head_dim)
        return (q, k, v)
