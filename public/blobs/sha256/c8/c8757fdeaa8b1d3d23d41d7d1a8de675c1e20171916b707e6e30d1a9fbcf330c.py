import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# Tunable launch parameters (exposed at top-level for campaign sweep)
HEADS_PER_BLOCK = 1
NUM_WARPS = 1
NUM_STAGES = 1


@triton.jit
def _fused_qkv_rope_kernel(
    qkv_ptr,
    bias_ptr,
    pos_ptr,
    out_qk_ptr,
    out_v_ptr,
    stride_qkv_m,
    stride_qk_m,
    stride_v_m,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    WRITE_V: tl.constexpr,
    LOG2_INV_BASE_DIV_D: tl.constexpr,
    HEADS_PER_BLOCK: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)

    total_qk_heads: tl.constexpr = num_heads + num_kv_heads
    q_n: tl.constexpr = num_heads * head_dim
    kv_n: tl.constexpr = num_kv_heads * head_dim
    qk_n: tl.constexpr = q_n + kv_n

    # Issue position load immediately to overlap DRAM latency
    pos = tl.load(pos_ptr + pid_m).to(tl.float32)

    qkv_row = qkv_ptr + pid_m * stride_qkv_m
    qk_row = out_qk_ptr + pid_m * stride_qk_m

    offs_half = tl.arange(0, BLOCK_HALF)
    mask_half = offs_half < HALF_ROPE

    # Precompute inv_freq = 1 / rope_base^(2*i / rope_dim) = exp2(2*i * (-log2(base)/rope_dim))
    # Issue cos/sin computation in registers (zero DRAM round-trip on cold L2!)
    inv_freq = tl.exp2((offs_half.to(tl.float32) * 2.0) * LOG2_INV_BASE_DIV_D)
    freqs = pos * inv_freq
    cos = tl.cos(freqs)
    sin = tl.sin(freqs)

    if HEADS_PER_BLOCK == 1:
        h = pid_h
        if h < total_qk_heads:
            base = h * head_dim
            idx1 = base + offs_half
            idx2 = base + HALF_ROPE + offs_half

            x1 = tl.load(qkv_row + idx1, mask=mask_half, other=0.0)
            x2 = tl.load(qkv_row + idx2, mask=mask_half, other=0.0)
            if HAS_BIAS:
                b1 = tl.load(bias_ptr + idx1, mask=mask_half, other=0.0)
                b2 = tl.load(bias_ptr + idx2, mask=mask_half, other=0.0)
                x1 = x1 + b1
                x2 = x2 + b2

            x1_f = x1.to(tl.float32)
            x2_f = x2.to(tl.float32)
            o1 = x1_f * cos - x2_f * sin
            o2 = x2_f * cos + x1_f * sin

            tl.store(qk_row + idx1, o1.to(out_qk_ptr.dtype.element_ty), mask=mask_half)
            tl.store(qk_row + idx2, o2.to(out_qk_ptr.dtype.element_ty), mask=mask_half)

            if HAS_PASS:
                offs_p = tl.arange(0, BLOCK_PASS)
                mask_p = offs_p < (head_dim - rope_dim)
                idx_p = base + rope_dim + offs_p
                xp = tl.load(qkv_row + idx_p, mask=mask_p, other=0.0)
                if HAS_BIAS:
                    bp = tl.load(bias_ptr + idx_p, mask=mask_p, other=0.0)
                    xp = xp + bp
                tl.store(qk_row + idx_p, xp.to(out_qk_ptr.dtype.element_ty), mask=mask_p)

        if WRITE_V:
            v_h = h - total_qk_heads
            if v_h >= 0 and v_h < num_kv_heads:
                v_row = out_v_ptr + pid_m * stride_v_m
                v_base_in = qk_n + v_h * head_dim
                v_base_out = v_h * head_dim
                offs_d = tl.arange(0, BLOCK_HALF)
                # Copy V in chunks of BLOCK_HALF
                for start_d in tl.static_range(0, head_dim, BLOCK_HALF):
                    cur_d = start_d + offs_d
                    mask_d = cur_d < head_dim
                    xv = tl.load(qkv_row + v_base_in + cur_d, mask=mask_d, other=0.0)
                    if HAS_BIAS:
                        bv = tl.load(bias_ptr + v_base_in + cur_d, mask=mask_d, other=0.0)
                        xv = xv + bv
                    tl.store(v_row + v_base_out + cur_d, xv.to(out_v_ptr.dtype.element_ty), mask=mask_d)
    else:
        offs_h = pid_h * HEADS_PER_BLOCK + tl.arange(0, HEADS_PER_BLOCK)
        mask_h = offs_h < total_qk_heads
        mask_2d = mask_h[:, None] & mask_half[None, :]
        base = offs_h[:, None] * head_dim

        idx1 = base + offs_half[None, :]
        idx2 = base + HALF_ROPE + offs_half[None, :]

        x1 = tl.load(qkv_row + idx1, mask=mask_2d, other=0.0)
        x2 = tl.load(qkv_row + idx2, mask=mask_2d, other=0.0)
        if HAS_BIAS:
            b1 = tl.load(bias_ptr + idx1, mask=mask_2d, other=0.0)
            b2 = tl.load(bias_ptr + idx2, mask=mask_2d, other=0.0)
            x1 = x1 + b1
            x2 = x2 + b2

        x1_f = x1.to(tl.float32)
        x2_f = x2.to(tl.float32)
        cos_b = cos[None, :]
        sin_b = sin[None, :]
        o1 = x1_f * cos_b - x2_f * sin_b
        o2 = x2_f * cos_b + x1_f * sin_b

        tl.store(qk_row + idx1, o1.to(out_qk_ptr.dtype.element_ty), mask=mask_2d)
        tl.store(qk_row + idx2, o2.to(out_qk_ptr.dtype.element_ty), mask=mask_2d)

        if HAS_PASS:
            offs_p = tl.arange(0, BLOCK_PASS)
            mask_p = mask_h[:, None] & (offs_p[None, :] < (head_dim - rope_dim))
            idx_p = base + rope_dim + offs_p[None, :]
            xp = tl.load(qkv_row + idx_p, mask=mask_p, other=0.0)
            if HAS_BIAS:
                bp = tl.load(bias_ptr + idx_p, mask=mask_p, other=0.0)
                xp = xp + bp
            tl.store(qk_row + idx_p, xp.to(out_qk_ptr.dtype.element_ty), mask=mask_p)

        if WRITE_V:
            v_offs_h = pid_h * HEADS_PER_BLOCK + tl.arange(0, HEADS_PER_BLOCK) - total_qk_heads
            mask_vh = (v_offs_h >= 0) & (v_offs_h < num_kv_heads)
            v_row = out_v_ptr + pid_m * stride_v_m
            v_base_in = qk_n + v_offs_h[:, None] * head_dim
            v_base_out = v_offs_h[:, None] * head_dim
            offs_d = tl.arange(0, BLOCK_HALF)
            for start_d in tl.static_range(0, head_dim, BLOCK_HALF):
                cur_d = start_d + offs_d
                mask_d = mask_vh[:, None] & (cur_d[None, :] < head_dim)
                xv = tl.load(qkv_row + v_base_in + cur_d[None, :], mask=mask_d, other=0.0)
                if HAS_BIAS:
                    bv = tl.load(bias_ptr + v_base_in + cur_d[None, :], mask=mask_d, other=0.0)
                    xv = xv + bv
                tl.store(v_row + v_base_out + cur_d[None, :], xv.to(out_v_ptr.dtype.element_ty), mask=mask_d)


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

        self.half_rope = rope_dim // 2
        self.block_half = triton.next_power_of_2(max(1, self.half_rope))
        self.has_pass = rope_dim < head_dim
        self.block_pass = triton.next_power_of_2(max(1, head_dim - rope_dim)) if self.has_pass else 1
        self.log2_inv_base_div_d = -math.log2(float(rope_base)) / float(rope_dim)
        self.q_n = num_heads * head_dim
        self.kv_n = num_kv_heads * head_dim
        self.qk_n = self.q_n + self.kv_n
        self.total_qk_heads = num_heads + num_kv_heads
        self.total_heads = num_heads + 2 * num_kv_heads

    def forward(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        qkv_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_2d = qkv.reshape(-1, self.qk_n + self.kv_n)
        M = qkv_2d.shape[0]
        pos_1d = positions.reshape(-1)
        has_bias = qkv_bias is not None

        if M == 1 and not has_bias:
            qk = torch.empty((1, self.qk_n), dtype=qkv.dtype, device=qkv.device)
            v = qkv_2d[:, self.qk_n:].view(1, self.num_kv_heads, self.head_dim)
            write_v = False
            n_heads_grid = self.total_qk_heads
            bias_ptr = qkv_2d
            v_ptr = qkv_2d
            stride_v_m = 0
        else:
            qk = torch.empty((M, self.qk_n), dtype=qkv.dtype, device=qkv.device)
            v = torch.empty((M, self.num_kv_heads, self.head_dim), dtype=qkv.dtype, device=qkv.device)
            write_v = True
            n_heads_grid = self.total_heads
            bias_ptr = qkv_bias.reshape(-1) if has_bias else qkv_2d
            v_ptr = v
            stride_v_m = self.kv_n

        grid = (triton.cdiv(n_heads_grid, HEADS_PER_BLOCK), M)
        _fused_qkv_rope_kernel[grid](
            qkv_2d,
            bias_ptr,
            pos_1d,
            qk,
            v_ptr,
            qkv_2d.stride(0),
            self.qk_n,
            stride_v_m,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            rope_dim=self.rope_dim,
            HALF_ROPE=self.half_rope,
            BLOCK_HALF=self.block_half,
            BLOCK_PASS=self.block_pass,
            HAS_PASS=self.has_pass,
            HAS_BIAS=has_bias,
            WRITE_V=write_v,
            LOG2_INV_BASE_DIV_D=self.log2_inv_base_div_d,
            HEADS_PER_BLOCK=HEADS_PER_BLOCK,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )

        if M == 1:
            q = qk[:, :self.q_n].view(1, self.num_heads, self.head_dim)
            k = qk[:, self.q_n:].view(1, self.num_kv_heads, self.head_dim)
        else:
            q = qk[:, :self.q_n].contiguous().view(M, self.num_heads, self.head_dim)
            k = qk[:, self.q_n:].contiguous().view(M, self.num_kv_heads, self.head_dim)
        return (q, k, v)
