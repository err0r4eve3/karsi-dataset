import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_qkv_rope_kernel(
    qkv_ptr,
    pos_ptr,
    bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    stride_qkv_t,
    stride_qkv_d,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    num_heads,
    num_kv_heads,
    q_dim,
    k_end,
    head_dim: tl.constexpr,
    half_rope: tl.constexpr,
    rope_dim: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
    NEG_TWO_LOG2_BASE_OVER_D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    WRITE_V: tl.constexpr,
    HAS_PASS: tl.constexpr,
):
    pid = tl.program_id(0)
    total_h = num_heads + num_kv_heads + (num_kv_heads if WRITE_V else 0)
    t = pid // total_h
    h_idx = pid - t * total_h

    t64 = t.to(tl.int64)
    row_base = t64 * stride_qkv_t

    is_q = h_idx < num_heads
    is_qk = h_idx < (num_heads + num_kv_heads)

    if WRITE_V and (not is_qk):
        vh = h_idx - num_heads - num_kv_heads
        in_col = k_end + vh * head_dim
        offs_d = tl.arange(0, BLOCK_HEAD)
        mask_d = offs_d < head_dim
        v_val = tl.load(
            qkv_ptr + row_base + (in_col + offs_d) * stride_qkv_d,
            mask=mask_d,
            other=0.0,
        )
        if HAS_BIAS:
            v_bias = tl.load(bias_ptr + in_col + offs_d, mask=mask_d, other=0.0)
            v_val = v_val + v_bias
        out_base = t64 * stride_vt + vh.to(tl.int64) * stride_vh
        tl.store(v_ptr + out_base + offs_d, v_val, mask=mask_d)
    else:
        offs_half = tl.arange(0, BLOCK_HALF)
        mask_half = offs_half < half_rope

        pos = tl.load(pos_ptr + t64).to(tl.float32)
        inv_freq = tl.exp2(offs_half.to(tl.float32) * NEG_TWO_LOG2_BASE_OVER_D)
        freqs = pos * inv_freq
        cos = tl.cos(freqs)
        sin = tl.sin(freqs)

        if is_q:
            in_col = h_idx * head_dim
            out_ptr = q_ptr
            out_base = t64 * stride_qt + h_idx.to(tl.int64) * stride_qh
        else:
            kh = h_idx - num_heads
            in_col = q_dim + kh * head_dim
            out_ptr = k_ptr
            out_base = t64 * stride_kt + kh.to(tl.int64) * stride_kh

        col1 = in_col + offs_half
        col2 = col1 + half_rope

        x1 = tl.load(qkv_ptr + row_base + col1 * stride_qkv_d, mask=mask_half, other=0.0)
        x2 = tl.load(qkv_ptr + row_base + col2 * stride_qkv_d, mask=mask_half, other=0.0)
        if HAS_BIAS:
            b1 = tl.load(bias_ptr + col1, mask=mask_half, other=0.0)
            b2 = tl.load(bias_ptr + col2, mask=mask_half, other=0.0)
            x1 = x1 + b1
            x2 = x2 + b2

        x1_f = x1.to(tl.float32)
        x2_f = x2.to(tl.float32)
        o1 = (x1_f * cos - x2_f * sin).to(x1.dtype)
        o2 = (x2_f * cos + x1_f * sin).to(x2.dtype)

        tl.store(out_ptr + out_base + offs_half, o1, mask=mask_half)
        tl.store(out_ptr + out_base + half_rope + offs_half, o2, mask=mask_half)

        if HAS_PASS:
            offs_p = tl.arange(0, BLOCK_PASS)
            pass_dim = head_dim - rope_dim
            mask_p = offs_p < pass_dim
            col_p = in_col + rope_dim + offs_p
            xp = tl.load(qkv_ptr + row_base + col_p * stride_qkv_d, mask=mask_p, other=0.0)
            if HAS_BIAS:
                bp = tl.load(bias_ptr + col_p, mask=mask_p, other=0.0)
                xp = xp + bp
            tl.store(out_ptr + out_base + rope_dim + offs_p, xp, mask=mask_p)


class Model(nn.Module):

    def __init__(self, num_heads: int, num_kv_heads: int, head_dim: int, rope_dim: int, rope_base: float = 10000.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_base = rope_base
        self._neg_two_log2_base_over_d = -2.0 * math.log2(float(rope_base)) / float(rope_dim)
        self._half_rope = rope_dim // 2
        self._block_head = triton.next_power_of_2(head_dim)
        self._block_half = triton.next_power_of_2(self._half_rope)
        self._has_pass = rope_dim < head_dim
        self._block_pass = triton.next_power_of_2(max(1, head_dim - rope_dim)) if self._has_pass else 1

    def forward(self, qkv: torch.Tensor, positions: torch.Tensor, qkv_bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_2d = qkv.reshape(-1, qkv.shape[-1])
        pos_1d = positions.reshape(-1).contiguous()
        t = qkv_2d.shape[0]
        n = self.num_heads * self.head_dim
        kv_n = self.num_kv_heads * self.head_dim
        k_end = n + kv_n
        has_bias = qkv_bias is not None

        if (not has_bias) and t == 1 and qkv_2d.is_contiguous():
            write_v = False
            buf = torch.empty((t * (n + kv_n),), dtype=qkv.dtype, device=qkv.device)
            q = buf[:t * n].view(t, self.num_heads, self.head_dim)
            k = buf[t * n:].view(t, self.num_kv_heads, self.head_dim)
            v = qkv_2d[:, k_end:k_end + kv_n].view(1, self.num_kv_heads, self.head_dim)
            total_h = self.num_heads + self.num_kv_heads
        else:
            write_v = True
            buf = torch.empty((t * (n + 2 * kv_n),), dtype=qkv.dtype, device=qkv.device)
            q = buf[:t * n].view(t, self.num_heads, self.head_dim)
            k = buf[t * n:t * k_end].view(t, self.num_kv_heads, self.head_dim)
            v = buf[t * k_end:].view(t, self.num_kv_heads, self.head_dim)
            total_h = self.num_heads + 2 * self.num_kv_heads

        bias_arg = qkv_bias.contiguous() if has_bias else qkv_2d
        grid = (t * total_h,)
        _fused_qkv_rope_kernel[grid](
            qkv_2d,
            pos_1d,
            bias_arg,
            q,
            k,
            v,
            qkv_2d.stride(0),
            qkv_2d.stride(1),
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            self.num_heads,
            self.num_kv_heads,
            n,
            k_end,
            head_dim=self.head_dim,
            half_rope=self._half_rope,
            rope_dim=self.rope_dim,
            BLOCK_HEAD=self._block_head,
            BLOCK_HALF=self._block_half,
            BLOCK_PASS=self._block_pass,
            NEG_TWO_LOG2_BASE_OVER_D=self._neg_two_log2_base_over_d,
            HAS_BIAS=has_bias,
            WRITE_V=write_v,
            HAS_PASS=self._has_pass,
            num_warps=2,
        )
        return (q, k, v)
