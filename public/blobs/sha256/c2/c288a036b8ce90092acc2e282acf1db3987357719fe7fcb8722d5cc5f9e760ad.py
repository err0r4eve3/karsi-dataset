# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM, monotonic physical thresholds).
import torch
import torch.nn as nn
import math
import triton
import triton.language as tl

# --- Specialist v0 (fused_qkv_rope-off-batch_a_v2-s0005) ---
@triton.jit
def spec_v0_qkv_rope_kernel(
    qkv_ptr, bias_ptr, pos_ptr, q_ptr, k_ptr, v_ptr,
    stride_qkv_t, stride_qkv_d, stride_pos,
    NUM_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TWO_LOG2_BASE_OVER_ROPE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    total_heads: tl.constexpr = NUM_HEADS + 2 * NUM_KV_HEADS
    t = pid // total_heads
    h = pid % total_heads
    n_qk: tl.constexpr = NUM_HEADS * HEAD_DIM
    kv_n: tl.constexpr = NUM_KV_HEADS * HEAD_DIM

    is_q = h < NUM_HEADS
    is_k = (h >= NUM_HEADS) & (h < NUM_HEADS + NUM_KV_HEADS)
    is_v = h >= NUM_HEADS + NUM_KV_HEADS
    local_h = tl.where(is_q, h, tl.where(is_k, h - NUM_HEADS, h - NUM_HEADS - NUM_KV_HEADS))
    col_base = tl.where(is_q, 0, tl.where(is_k, n_qk, n_qk + kv_n)) + local_h * HEAD_DIM

    offs = tl.arange(0, BLOCK_D)
    mask = offs < HEAD_DIM
    src_base = t * stride_qkv_t + (col_base + offs) * stride_qkv_d
    x = tl.load(qkv_ptr + src_base, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(bias_ptr + (col_base + offs) * stride_qkv_d, mask=mask, other=0.0).to(tl.float32)
        x = x + b

    half: tl.constexpr = ROPE_DIM // 2
    pair = tl.where(offs < half, offs + half, offs - half)
    pmask = mask & (offs < ROPE_DIM)
    x_pair = tl.load(qkv_ptr + t * stride_qkv_t + (col_base + pair) * stride_qkv_d, mask=pmask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_pair = tl.load(bias_ptr + (col_base + pair) * stride_qkv_d, mask=pmask, other=0.0).to(tl.float32)
        x_pair = x_pair + b_pair

    m = offs % half
    inv_freq = tl.exp2(-m.to(tl.float32) * TWO_LOG2_BASE_OVER_ROPE)
    pos = tl.load(pos_ptr + t * stride_pos).to(tl.float32)
    theta = pos * inv_freq
    PIO2_HI: tl.constexpr = 1.5703125
    PIO2_LO: tl.constexpr = 0.00048382679489661923
    kf = tl.floor(theta * 0.6366197723675814 + 0.5)
    r = theta - kf * PIO2_HI - kf * PIO2_LO
    r2 = r * r
    sin_r = r * (1.0 + r2 * (-0.16666666666666666 + r2 * (0.008333333333333333 + r2 * (-0.0001984126984126984))))
    cos_r = 1.0 + r2 * (-0.5 + r2 * (0.041666666666666664 + r2 * (-0.001388888888888889 + r2 * 2.48015873015873e-05)))
    q = kf.to(tl.int32) & 3
    sin_sign = tl.where((q & 2) == 0, 1.0, -1.0)
    cos_sign = tl.where(((q + 1) & 2) == 0, 1.0, -1.0)
    s = sin_sign * tl.where((q & 1) == 0, sin_r, cos_r)
    c = cos_sign * tl.where((q & 1) == 0, cos_r, sin_r)
    x_rot = tl.where(offs < half, x * c - x_pair * s, x * c + x_pair * s)
    y = tl.where(offs < ROPE_DIM, x_rot, x)
    y = tl.where(is_v, x, y)
    y_cast = y.to(q_ptr.dtype.element_ty)

    q_addr = q_ptr + (t * NUM_HEADS + h) * HEAD_DIM + offs
    tl.store(q_addr, y_cast, mask=mask & is_q)
    k_addr = k_ptr + (t * NUM_KV_HEADS + (h - NUM_HEADS)) * HEAD_DIM + offs
    tl.store(k_addr, y_cast, mask=mask & is_k)
    v_addr = v_ptr + (t * NUM_KV_HEADS + (h - NUM_HEADS - NUM_KV_HEADS)) * HEAD_DIM + offs
    tl.store(v_addr, y_cast, mask=mask & is_v)

class BucketVariant0Model(nn.Module):

    def __init__(self, num_heads: int, num_kv_heads: int, head_dim: int, rope_dim: int, rope_base: float=10000.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_base = rope_base

    def forward(self, qkv: torch.Tensor, positions: torch.Tensor, qkv_bias: torch.Tensor | None=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = qkv.shape[0]
        H = self.num_heads
        KVH = self.num_kv_heads
        D = self.head_dim
        RD = self.rope_dim
        q = torch.empty((T, H, D), dtype=qkv.dtype, device=qkv.device)
        k = torch.empty((T, KVH, D), dtype=qkv.dtype, device=qkv.device)
        v = torch.empty((T, KVH, D), dtype=qkv.dtype, device=qkv.device)
        grid = (T * (H + 2 * KVH),)
        spec_v0_qkv_rope_kernel[grid](
            qkv, qkv_bias if qkv_bias is not None else qkv, positions, q, k, v,
            qkv.stride(0), qkv.stride(1), positions.stride(0),
            NUM_HEADS=H, NUM_KV_HEADS=KVH, HEAD_DIM=D, ROPE_DIM=RD,
            BLOCK_D=triton.next_power_of_2(D),
            TWO_LOG2_BASE_OVER_ROPE=2.0 * math.log2(self.rope_base) / RD,
            HAS_BIAS=qkv_bias is not None,
            num_warps=1,
        )
        return (q, k, v)

# --- Specialist v1 (fused_qkv_rope-off-batch_a_v2-s0002) ---
@triton.jit
def spec_v1_qkv_rope_kernel(
    qkv_ptr, bias_ptr, pos_ptr, q_ptr, k_ptr, v_ptr,
    stride_qkv_t, stride_qkv_d, stride_pos,
    NUM_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TWO_LOG2_BASE_OVER_ROPE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    total_heads: tl.constexpr = NUM_HEADS + 2 * NUM_KV_HEADS
    t = pid // total_heads
    h = pid % total_heads
    n_qk: tl.constexpr = NUM_HEADS * HEAD_DIM
    kv_n: tl.constexpr = NUM_KV_HEADS * HEAD_DIM

    is_q = h < NUM_HEADS
    is_k = (h >= NUM_HEADS) & (h < NUM_HEADS + NUM_KV_HEADS)
    is_v = h >= NUM_HEADS + NUM_KV_HEADS
    local_h = tl.where(is_q, h, tl.where(is_k, h - NUM_HEADS, h - NUM_HEADS - NUM_KV_HEADS))
    col_base = tl.where(is_q, 0, tl.where(is_k, n_qk, n_qk + kv_n)) + local_h * HEAD_DIM

    offs = tl.arange(0, BLOCK_D)
    mask = offs < HEAD_DIM
    src_base = t * stride_qkv_t + (col_base + offs) * stride_qkv_d
    x = tl.load(qkv_ptr + src_base, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(bias_ptr + (col_base + offs) * stride_qkv_d, mask=mask, other=0.0).to(tl.float32)
        x = x + b

    half: tl.constexpr = ROPE_DIM // 2
    pair = tl.where(offs < half, offs + half, offs - half)
    pmask = mask & (offs < ROPE_DIM)
    x_pair = tl.load(qkv_ptr + t * stride_qkv_t + (col_base + pair) * stride_qkv_d, mask=pmask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_pair = tl.load(bias_ptr + (col_base + pair) * stride_qkv_d, mask=pmask, other=0.0).to(tl.float32)
        x_pair = x_pair + b_pair

    m = offs % half
    inv_freq = tl.exp2(-m.to(tl.float32) * TWO_LOG2_BASE_OVER_ROPE)
    pos = tl.load(pos_ptr + t * stride_pos).to(tl.float32)
    theta = pos * inv_freq
    c = tl.cos(theta)
    s = tl.sin(theta)
    x_rot = tl.where(offs < half, x * c - x_pair * s, x * c + x_pair * s)
    y = tl.where(offs < ROPE_DIM, x_rot, x)
    y = tl.where(is_v, x, y)
    y_cast = y.to(q_ptr.dtype.element_ty)

    q_addr = q_ptr + (t * NUM_HEADS + h) * HEAD_DIM + offs
    tl.store(q_addr, y_cast, mask=mask & is_q)
    k_addr = k_ptr + (t * NUM_KV_HEADS + (h - NUM_HEADS)) * HEAD_DIM + offs
    tl.store(k_addr, y_cast, mask=mask & is_k)
    v_addr = v_ptr + (t * NUM_KV_HEADS + (h - NUM_HEADS - NUM_KV_HEADS)) * HEAD_DIM + offs
    tl.store(v_addr, y_cast, mask=mask & is_v)

class BucketVariant1Model(nn.Module):

    def __init__(self, num_heads: int, num_kv_heads: int, head_dim: int, rope_dim: int, rope_base: float=10000.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_base = rope_base

    def forward(self, qkv: torch.Tensor, positions: torch.Tensor, qkv_bias: torch.Tensor | None=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = qkv.shape[0]
        H = self.num_heads
        KVH = self.num_kv_heads
        D = self.head_dim
        RD = self.rope_dim
        q = torch.empty((T, H, D), dtype=qkv.dtype, device=qkv.device)
        k = torch.empty((T, KVH, D), dtype=qkv.dtype, device=qkv.device)
        v = torch.empty((T, KVH, D), dtype=qkv.dtype, device=qkv.device)
        grid = (T * (H + 2 * KVH),)
        spec_v1_qkv_rope_kernel[grid](
            qkv, qkv_bias if qkv_bias is not None else qkv, positions, q, k, v,
            qkv.stride(0), qkv.stride(1), positions.stride(0),
            NUM_HEADS=H, NUM_KV_HEADS=KVH, HEAD_DIM=D, ROPE_DIM=RD,
            BLOCK_D=triton.next_power_of_2(D),
            TWO_LOG2_BASE_OVER_ROPE=2.0 * math.log2(self.rope_base) / RD,
            HAS_BIAS=qkv_bias is not None,
            num_warps=1,
        )
        return (q, k, v)

BUCKET_NUMEL_THRESHOLDS = (
    (6657, 0),
    (8705, 1),
)

def select_bucket_slot(args, kwargs) -> int:
    numel = 0
    for a in args:
        if torch.is_tensor(a):
            numel += a.numel()
    if numel == 0 and kwargs:
        for a in kwargs.values():
            if torch.is_tensor(a):
                numel += a.numel()
    if numel <= 6657:
        return 0
    if numel <= 8705:
        return 1
    return 0

class Model(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.v0 = BucketVariant0Model(*args, **kwargs)
        self.v1 = BucketVariant1Model(*args, **kwargs)

    def forward(self, *args, **kwargs):
        slot = select_bucket_slot(args, kwargs)
        if slot == 1:
            return self.v1(*args, **kwargs)
        return self.v0(*args, **kwargs)
