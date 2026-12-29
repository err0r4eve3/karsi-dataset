import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mla_decode_fused_kernel(
    q_ptr,
    kv_ptr,
    seq_lens_ptr,
    out_ptr,
    stride_qb: tl.int64,
    stride_qh: tl.int64,
    stride_kvn: tl.int64,
    stride_ob: tl.int64,
    stride_oh: tl.int64,
    sm_scale_log2,
    NHEAD: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_b = tl.program_id(1)

    kv_start = tl.zeros([], dtype=tl.int64)
    for j in range(0, pid_b):
        kv_start += tl.load(seq_lens_ptr + j).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + pid_b).to(tl.int32)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < NHEAD
    offs_nope = tl.arange(0, BLOCK_NOPE)
    mask_nope = offs_nope < D_NOPE
    offs_rope = tl.arange(0, BLOCK_ROPE)
    mask_rope = offs_rope < D_ROPE

    q_base = q_ptr + pid_b.to(tl.int64) * stride_qb + offs_h[:, None].to(tl.int64) * stride_qh
    q_nope = tl.load(
        q_base + offs_nope[None, :],
        mask=mask_h[:, None] & mask_nope[None, :],
        other=0.0,
    )
    q_rope = tl.load(
        q_base + D_NOPE + offs_rope[None, :],
        mask=mask_h[:, None] & mask_rope[None, :],
        other=0.0,
    )

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_NOPE], dtype=tl.float32)

    for start_n in range(0, seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seq_len
        kv_row_ptrs = kv_ptr + (kv_start + offs_n[:, None].to(tl.int64)) * stride_kvn

        c_kv = tl.load(
            kv_row_ptrs + offs_nope[None, :],
            mask=mask_n[:, None] & mask_nope[None, :],
            other=0.0,
        )
        k_rope = tl.load(
            kv_row_ptrs + D_NOPE + offs_rope[None, :],
            mask=mask_n[:, None] & mask_rope[None, :],
            other=0.0,
        )

        qk = tl.dot(q_nope, tl.trans(c_kv))
        qk = tl.dot(q_rope, tl.trans(k_rope), qk)
        qk = qk * sm_scale_log2
        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_new == float("-inf"), 0.0, tl.math.exp2(m_i - m_new))
        p = tl.where(mask_n[None, :], tl.math.exp2(qk - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(q_nope.dtype), c_kv, acc)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = (acc * inv_l[:, None]).to(out_ptr.dtype.element_ty)

    out_base = out_ptr + pid_b.to(tl.int64) * stride_ob + offs_h[:, None].to(tl.int64) * stride_oh
    tl.store(
        out_base + offs_nope[None, :],
        out,
        mask=mask_h[:, None] & mask_nope[None, :],
    )


class Model(nn.Module):

    def __init__(self, nhead: int, kv_lora_rank: int, qk_rope_head_dim: int) -> None:
        super().__init__()
        self.nhead = nhead
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = kv_lora_rank + qk_rope_head_dim
        self.v_head_dim = kv_lora_rank
        self.sm_scale_log2 = (1.0 / math.sqrt(self.qk_head_dim)) * 1.4426950408889634
        self.block_nope = triton.next_power_of_2(kv_lora_rank)
        self.block_rope = triton.next_power_of_2(qk_rope_head_dim)

    def forward(self, q: torch.Tensor, kv_cache: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        if q.stride(-1) != 1:
            q = q.contiguous()
        if kv_cache.stride(-1) != 1:
            kv_cache = kv_cache.contiguous()
        if seq_lens.stride(0) != 1:
            seq_lens = seq_lens.contiguous()

        batch_size = seq_lens.shape[0]
        out = torch.empty(batch_size, self.nhead, self.v_head_dim, dtype=q.dtype, device=q.device)

        BLOCK_H = 16
        BLOCK_N = 32
        grid = (triton.cdiv(self.nhead, BLOCK_H), batch_size)

        _mla_decode_fused_kernel[grid](
            q,
            kv_cache,
            seq_lens,
            out,
            q.stride(0),
            q.stride(1),
            kv_cache.stride(0),
            out.stride(0),
            out.stride(1),
            self.sm_scale_log2,
            NHEAD=self.nhead,
            D_NOPE=self.kv_lora_rank,
            D_ROPE=self.qk_rope_head_dim,
            BLOCK_NOPE=self.block_nope,
            BLOCK_ROPE=self.block_rope,
            BLOCK_H=BLOCK_H,
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=2,
        )
        return out
