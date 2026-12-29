import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# Tunable launch parameters (exposed at top-level for campaign sweep)
HEADS_PER_BLOCK = 2
NUM_WARPS = 2
NUM_STAGES = 1


@triton.jit
def _fused_qkv_rope_m1_kernel(
    qkv_ptr,
    pos_ptr,
    out_qk_ptr,
    total_qk_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
    HAS_PASS: tl.constexpr,
    LOG2_INV_BASE_DIV_D: tl.constexpr,
    HEADS_PER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_half = tl.arange(0, BLOCK_HALF)
    mask_half = offs_half < HALF_ROPE

    # Issue position load first (1 int32 scalar load)
    pos = tl.load(pos_ptr).to(tl.float32)

    if HEADS_PER_BLOCK == 1:
        base = pid * head_dim
        idx1 = base + offs_half
        idx2 = base + HALF_ROPE + offs_half

        # Issue QKV loads BEFORE transcendentals to overlap DRAM latency
        x1 = tl.load(qkv_ptr + idx1, mask=mask_half, other=0.0).to(tl.float32)
        x2 = tl.load(qkv_ptr + idx2, mask=mask_half, other=0.0).to(tl.float32)

        inv_freq = tl.exp2((offs_half.to(tl.float32) * 2.0) * LOG2_INV_BASE_DIV_D)
        freqs = pos * inv_freq
        cos = tl.cos(freqs)
        sin = tl.sin(freqs)

        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin

        tl.store(out_qk_ptr + idx1, o1.to(out_qk_ptr.dtype.element_ty), mask=mask_half)
        tl.store(out_qk_ptr + idx2, o2.to(out_qk_ptr.dtype.element_ty), mask=mask_half)

        if HAS_PASS:
            offs_p = tl.arange(0, BLOCK_PASS)
            mask_p = offs_p < (head_dim - rope_dim)
            idx_p = base + rope_dim + offs_p
            xp = tl.load(qkv_ptr + idx_p, mask=mask_p, other=0.0)
            tl.store(out_qk_ptr + idx_p, xp.to(out_qk_ptr.dtype.element_ty), mask=mask_p)
    else:
        offs_h = pid * HEADS_PER_BLOCK + tl.arange(0, HEADS_PER_BLOCK)
        mask_h = offs_h < total_qk_heads
        mask_2d = mask_h[:, None] & mask_half[None, :]
        base = offs_h[:, None] * head_dim

        idx1 = base + offs_half[None, :]
        idx2 = base + HALF_ROPE + offs_half[None, :]

        # Issue QKV loads BEFORE transcendentals to overlap DRAM latency
        x1 = tl.load(qkv_ptr + idx1, mask=mask_2d, other=0.0).to(tl.float32)
        x2 = tl.load(qkv_ptr + idx2, mask=mask_2d, other=0.0).to(tl.float32)

        inv_freq = tl.exp2((offs_half.to(tl.float32) * 2.0) * LOG2_INV_BASE_DIV_D)
        freqs = pos * inv_freq
        cos = tl.cos(freqs)[None, :]
        sin = tl.sin(freqs)[None, :]

        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin

        tl.store(out_qk_ptr + idx1, o1.to(out_qk_ptr.dtype.element_ty), mask=mask_2d)
        tl.store(out_qk_ptr + idx2, o2.to(out_qk_ptr.dtype.element_ty), mask=mask_2d)

        if HAS_PASS:
            offs_p = tl.arange(0, BLOCK_PASS)
            mask_p = mask_h[:, None] & (offs_p[None, :] < (head_dim - rope_dim))
            idx_p = base + rope_dim + offs_p[None, :]
            xp = tl.load(qkv_ptr + idx_p, mask=mask_p, other=0.0)
            tl.store(out_qk_ptr + idx_p, xp.to(out_qk_ptr.dtype.element_ty), mask=mask_p)


@triton.jit
def _fused_qkv_rope_general_kernel(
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
    LOG2_INV_BASE_DIV_D: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)

    total_qk_heads: tl.constexpr = num_heads + num_kv_heads
    q_n: tl.constexpr = num_heads * head_dim
    kv_n: tl.constexpr = num_kv_heads * head_dim
    qk_n: tl.constexpr = q_n + kv_n

    pos = tl.load(pos_ptr + pid_m).to(tl.float32)
    qkv_row = qkv_ptr + pid_m * stride_qkv_m
    qk_row = out_qk_ptr + pid_m * stride_qk_m

    offs_half = tl.arange(0, BLOCK_HALF)
    mask_half = offs_half < HALF_ROPE

    if pid_h < total_qk_heads:
        base = pid_h * head_dim
        idx1 = base + offs_half
        idx2 = base + HALF_ROPE + offs_half

        x1 = tl.load(qkv_row + idx1, mask=mask_half, other=0.0)
        x2 = tl.load(qkv_row + idx2, mask=mask_half, other=0.0)
        if HAS_BIAS:
            x1 = x1 + tl.load(bias_ptr + idx1, mask=mask_half, other=0.0)
            x2 = x2 + tl.load(bias_ptr + idx2, mask=mask_half, other=0.0)

        inv_freq = tl.exp2((offs_half.to(tl.float32) * 2.0) * LOG2_INV_BASE_DIV_D)
        freqs = pos * inv_freq
        cos = tl.cos(freqs)
        sin = tl.sin(freqs)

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
                xp = xp + tl.load(bias_ptr + idx_p, mask=mask_p, other=0.0)
            tl.store(qk_row + idx_p, xp.to(out_qk_ptr.dtype.element_ty), mask=mask_p)
    else:
        v_h = pid_h - total_qk_heads
        v_row = out_v_ptr + pid_m * stride_v_m
        v_base_in = qk_n + v_h * head_dim
        v_base_out = v_h * head_dim
        for start_d in tl.static_range(0, head_dim, BLOCK_HALF):
            cur_d = start_d + offs_half
            mask_d = cur_d < head_dim
            xv = tl.load(qkv_row + v_base_in + cur_d, mask=mask_d, other=0.0)
            if HAS_BIAS:
                xv = xv + tl.load(bias_ptr + v_base_in + cur_d, mask=mask_d, other=0.0)
            tl.store(v_row + v_base_out + cur_d, xv.to(out_v_ptr.dtype.element_ty), mask=mask_d)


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
        self.total_n = self.qk_n + self.kv_n
        self.total_qk_heads = num_heads + num_kv_heads
        self.total_heads = num_heads + 2 * num_kv_heads

        # Precompute shape tuples to avoid per-call Python tuple construction
        self._qk_shape_m1 = (1, self.qk_n)
        self._q_shape_m1 = (1, num_heads, head_dim)
        self._k_shape_m1 = (1, num_kv_heads, head_dim)
        self._v_shape_m1 = (1, num_kv_heads, head_dim)
        self._grid_m1 = ((self.total_qk_heads + HEADS_PER_BLOCK - 1) // HEADS_PER_BLOCK,)

    def forward(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        qkv_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if qkv_bias is None and qkv.numel() == self.total_n and qkv.is_contiguous():
            qkv_2d = qkv if qkv.ndim == 2 else qkv.view(1, self.total_n)
            qk = qkv.new_empty(self._qk_shape_m1)
            _fused_qkv_rope_m1_kernel[self._grid_m1](
                qkv_2d,
                positions,
                qk,
                total_qk_heads=self.total_qk_heads,
                head_dim=self.head_dim,
                rope_dim=self.rope_dim,
                HALF_ROPE=self.half_rope,
                BLOCK_HALF=self.block_half,
                BLOCK_PASS=self.block_pass,
                HAS_PASS=self.has_pass,
                LOG2_INV_BASE_DIV_D=self.log2_inv_base_div_d,
                HEADS_PER_BLOCK=HEADS_PER_BLOCK,
                num_warps=NUM_WARPS,
                num_stages=NUM_STAGES,
            )
            return (
                qk[:, :self.q_n].view(self._q_shape_m1),
                qk[:, self.q_n:].view(self._k_shape_m1),
                qkv_2d[:, self.qk_n:].view(self._v_shape_m1),
            )

        qkv_2d = qkv.reshape(-1, self.total_n)
        M = qkv_2d.shape[0]
        pos_1d = positions.reshape(-1)
        has_bias = qkv_bias is not None
        qk = qkv.new_empty((M, self.qk_n))
        v = qkv.new_empty((M, self.num_kv_heads, self.head_dim))
        bias_ptr = qkv_bias.reshape(-1) if has_bias else qkv_2d

        _fused_qkv_rope_general_kernel[(self.total_heads, M)](
            qkv_2d,
            bias_ptr,
            pos_1d,
            qk,
            v,
            qkv_2d.stride(0),
            self.qk_n,
            self.kv_n,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            rope_dim=self.rope_dim,
            HALF_ROPE=self.half_rope,
            BLOCK_HALF=self.block_half,
            BLOCK_PASS=self.block_pass,
            HAS_PASS=self.has_pass,
            HAS_BIAS=has_bias,
            LOG2_INV_BASE_DIV_D=self.log2_inv_base_div_d,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
        return (
            qk[:, :self.q_n].contiguous().view(M, self.num_heads, self.head_dim),
            qk[:, self.q_n:].contiguous().view(M, self.num_kv_heads, self.head_dim),
            v,
        )
