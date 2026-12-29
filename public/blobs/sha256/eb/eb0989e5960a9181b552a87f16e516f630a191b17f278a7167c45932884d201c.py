import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _qkv_rope_decode128_kernel(
    qkv_ptr,
    pos_ptr,
    out_qk_ptr,
    LOG2_INV_FREQ_SCALE: tl.constexpr,
    INV_TWO_PI: tl.constexpr,
):
    head_id = tl.program_id(0)
    base = head_id * 128
    offs = tl.arange(0, 64)

    x1 = tl.load(qkv_ptr + base + offs).to(tl.float32)
    x2 = tl.load(qkv_ptr + base + 64 + offs).to(tl.float32)

    pos = tl.load(pos_ptr).to(tl.float32)
    exp_arg = offs.to(tl.float32) * LOG2_INV_FREQ_SCALE
    inv_freq = tl.inline_asm_elementwise(
        "v_exp_f32 $0, $1",
        "=v,v",
        [exp_arg],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    turns = pos * inv_freq * INV_TWO_PI
    turns = turns - tl.floor(turns)
    c = tl.inline_asm_elementwise(
        "v_cos_f32 $0, $1",
        "=v,v",
        [turns],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    s = tl.inline_asm_elementwise(
        "v_sin_f32 $0, $1",
        "=v,v",
        [turns],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )

    y1 = x1 * c - x2 * s
    y2 = x2 * c + x1 * s

    out_dtype = out_qk_ptr.dtype.element_ty
    tl.store(out_qk_ptr + base + offs, y1.to(out_dtype))
    tl.store(out_qk_ptr + base + 64 + offs, y2.to(out_dtype))


@triton.jit
def _qkv_rope_general_kernel(
    qkv_ptr,
    bias_ptr,
    pos_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    stride_qkv_t,
    stride_q_t,
    stride_k_t,
    stride_v_t,
    total_tokens,
    NUM_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_PASS: tl.constexpr,
    LOG2_INV_FREQ_SCALE: tl.constexpr,
    INV_TWO_PI: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    if pid_t >= total_tokens:
        return

    qk_heads = NUM_HEADS + NUM_KV_HEADS
    qkv_row = pid_t.to(tl.int64) * stride_qkv_t

    if pid_h < qk_heads:
        is_q = pid_h < NUM_HEADS
        h_in = pid_h if is_q else (pid_h - NUM_HEADS)
        in_base = qkv_row + pid_h * HEAD_DIM
        out_base = (
            pid_t.to(tl.int64) * stride_q_t + h_in * HEAD_DIM
            if is_q
            else pid_t.to(tl.int64) * stride_k_t + h_in * HEAD_DIM
        )
        out_ptr = out_q_ptr if is_q else out_k_ptr

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_ROPE

        x1 = tl.load(qkv_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(qkv_ptr + in_base + HALF_ROPE + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            b1 = tl.load(bias_ptr + pid_h * HEAD_DIM + offs, mask=mask, other=0.0).to(tl.float32)
            b2 = tl.load(bias_ptr + pid_h * HEAD_DIM + HALF_ROPE + offs, mask=mask, other=0.0).to(tl.float32)
            x1 = x1 + b1
            x2 = x2 + b2

        pos = tl.load(pos_ptr + pid_t).to(tl.float32)
        exp_arg = offs.to(tl.float32) * LOG2_INV_FREQ_SCALE
        inv_freq = tl.inline_asm_elementwise(
            "v_exp_f32 $0, $1",
            "=v,v",
            [exp_arg],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        turns = pos * inv_freq * INV_TWO_PI
        turns = turns - tl.floor(turns)
        c = tl.inline_asm_elementwise(
            "v_cos_f32 $0, $1",
            "=v,v",
            [turns],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        s = tl.inline_asm_elementwise(
            "v_sin_f32 $0, $1",
            "=v,v",
            [turns],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

        y1 = x1 * c - x2 * s
        y2 = x2 * c + x1 * s
        out_dtype = out_ptr.dtype.element_ty
        tl.store(out_ptr + out_base + offs, y1.to(out_dtype), mask=mask)
        tl.store(out_ptr + out_base + HALF_ROPE + offs, y2.to(out_dtype), mask=mask)

        if HAS_PASS:
            poffs = tl.arange(0, BLOCK_PASS)
            pmask = (ROPE_DIM + poffs) < HEAD_DIM
            px = tl.load(qkv_ptr + in_base + ROPE_DIM + poffs, mask=pmask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                pb = tl.load(bias_ptr + pid_h * HEAD_DIM + ROPE_DIM + poffs, mask=pmask, other=0.0).to(tl.float32)
                px = px + pb
            tl.store(out_ptr + out_base + ROPE_DIM + poffs, px.to(out_dtype), mask=pmask)
    else:
        v_h = pid_h - qk_heads
        in_base = qkv_row + pid_h * HEAD_DIM
        out_base = pid_t.to(tl.int64) * stride_v_t + v_h * HEAD_DIM
        offs = tl.arange(0, BLOCK_HALF)
        mask1 = offs < HEAD_DIM
        x1 = tl.load(qkv_ptr + in_base + offs, mask=mask1, other=0.0).to(tl.float32)
        if HAS_BIAS:
            x1 = x1 + tl.load(bias_ptr + pid_h * HEAD_DIM + offs, mask=mask1, other=0.0).to(tl.float32)
        out_dtype = out_v_ptr.dtype.element_ty
        tl.store(out_v_ptr + out_base + offs, x1.to(out_dtype), mask=mask1)
        if BLOCK_HALF < HEAD_DIM:
            offs2 = offs + BLOCK_HALF
            mask2 = offs2 < HEAD_DIM
            x2 = tl.load(qkv_ptr + in_base + offs2, mask=mask2, other=0.0).to(tl.float32)
            if HAS_BIAS:
                x2 = x2 + tl.load(bias_ptr + pid_h * HEAD_DIM + offs2, mask=mask2, other=0.0).to(tl.float32)
            tl.store(out_v_ptr + out_base + offs2, x2.to(out_dtype), mask=mask2)


class Model(nn.Module):
    def __init__(
        self,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_dim: int,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_base = rope_base

        self._qk_heads = num_heads + num_kv_heads
        self._total_heads = num_heads + 2 * num_kv_heads
        self._n = num_heads * head_dim
        self._kv_n = num_kv_heads * head_dim
        self._qk_n = self._n + self._kv_n
        self._half_rope = rope_dim // 2
        self._block_half = max(16, triton.next_power_of_2(self._half_rope))
        self._pass_dim = head_dim - rope_dim
        self._block_pass = max(16, triton.next_power_of_2(self._pass_dim)) if self._pass_dim > 0 else 16
        self._log2_inv_freq_scale = -2.0 * math.log2(rope_base) / rope_dim
        self._inv_two_pi = 1.0 / (2.0 * math.pi)
        self._is_decode128 = (head_dim == 128 and rope_dim == 128)
        self._qk_shape_1 = (1, self._qk_heads, head_dim)
        self._v_shape_1 = (1, num_kv_heads, head_dim)
        self._grid_1 = (self._qk_heads,)

    def forward(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        qkv_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            self._is_decode128
            and qkv_bias is None
            and qkv.shape[0] == 1
            and qkv.ndim == 2
            and qkv.is_contiguous()
        ):
            qk = torch.empty(self._qk_shape_1, device=qkv.device, dtype=qkv.dtype)
            _qkv_rope_decode128_kernel[self._grid_1](
                qkv,
                positions,
                qk,
                LOG2_INV_FREQ_SCALE=self._log2_inv_freq_scale,
                INV_TWO_PI=self._inv_two_pi,
                num_warps=2,
            )
            return (
                qk[:, : self.num_heads, :],
                qk[:, self.num_heads :, :],
                qkv[:, self._qk_n :].view(self._v_shape_1),
            )

        qkv_2d = qkv.reshape(-1, self._total_heads * self.head_dim)
        if not qkv_2d.is_contiguous():
            qkv_2d = qkv_2d.contiguous()
        t = qkv_2d.shape[0]
        pos_1d = positions.reshape(-1)
        if not pos_1d.is_contiguous():
            pos_1d = pos_1d.contiguous()

        q = torch.empty((t, self.num_heads, self.head_dim), device=qkv.device, dtype=qkv.dtype)
        k = torch.empty((t, self.num_kv_heads, self.head_dim), device=qkv.device, dtype=qkv.dtype)
        if qkv_bias is None:
            v = qkv_2d[:, self._qk_n :].view(t, self.num_kv_heads, self.head_dim)
            grid = (t, self._qk_heads)
            _qkv_rope_general_kernel[grid](
                qkv_2d,
                qkv_2d,
                pos_1d,
                q,
                k,
                v,
                qkv_2d.stride(0),
                q.stride(0),
                k.stride(0),
                v.stride(0),
                t,
                NUM_HEADS=self.num_heads,
                NUM_KV_HEADS=self.num_kv_heads,
                HEAD_DIM=self.head_dim,
                ROPE_DIM=self.rope_dim,
                HALF_ROPE=self._half_rope,
                BLOCK_HALF=self._block_half,
                BLOCK_PASS=self._block_pass,
                HAS_BIAS=False,
                HAS_PASS=self._pass_dim > 0,
                LOG2_INV_FREQ_SCALE=self._log2_inv_freq_scale,
                INV_TWO_PI=self._inv_two_pi,
                num_warps=2,
            )
            return q, k, v

        bias_1d = qkv_bias.reshape(-1)
        if not bias_1d.is_contiguous():
            bias_1d = bias_1d.contiguous()
        v = torch.empty((t, self.num_kv_heads, self.head_dim), device=qkv.device, dtype=qkv.dtype)
        grid = (t, self._total_heads)
        _qkv_rope_general_kernel[grid](
            qkv_2d,
            bias_1d,
            pos_1d,
            q,
            k,
            v,
            qkv_2d.stride(0),
            q.stride(0),
            k.stride(0),
            v.stride(0),
            t,
            NUM_HEADS=self.num_heads,
            NUM_KV_HEADS=self.num_kv_heads,
            HEAD_DIM=self.head_dim,
            ROPE_DIM=self.rope_dim,
            HALF_ROPE=self._half_rope,
            BLOCK_HALF=self._block_half,
            BLOCK_PASS=self._block_pass,
            HAS_BIAS=True,
            HAS_PASS=self._pass_dim > 0,
            LOG2_INV_FREQ_SCALE=self._log2_inv_freq_scale,
            INV_TWO_PI=self._inv_two_pi,
            num_warps=2,
        )
        return q, k, v
