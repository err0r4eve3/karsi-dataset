# Fused Triton kernel for MLA decode attention (RX 7900 XTX / gfx1100).
# One program per (batch, head): streams the shared KV cache once, computes
# q.k scores, online softmax and weighted V (= first kv_lora_rank dims) in a
# single fused pass, keeping the latent K tile in registers so it is reused as V.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    q_ptr, kv_ptr, out_ptr,
    starts_ptr, lens_ptr,
    stride_qb, stride_qh, stride_kvt,
    stride_ob, stride_oh,
    kv_lora_rank: tl.constexpr,
    rope_dim: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_b = tl.program_id(1)
    seq_start = tl.load(starts_ptr + pid_b)
    seq_len = tl.load(lens_ptr + pid_b)

    offs_l = tl.arange(0, BLOCK_L)
    offs_r = tl.arange(0, BLOCK_R)
    mask_l = offs_l < kv_lora_rank
    mask_r = offs_r < rope_dim

    q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh
    q_l = tl.load(q_base + offs_l, mask=mask_l, other=0.0).to(tl.float32)
    q_r = tl.load(q_base + kv_lora_rank + offs_r, mask=mask_r, other=0.0).to(tl.float32)

    m_i = tl.full([1], float("-inf"), tl.float32)
    l_i = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([BLOCK_L], dtype=tl.float32)

    kv_batch = kv_ptr + seq_start * stride_kvt

    for start_n in range(0, seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seq_len
        row_off = offs_n[:, None] * stride_kvt
        k_l = tl.load(kv_batch + row_off + offs_l[None, :],
                      mask=mask_n[:, None] & mask_l[None, :], other=0.0).to(tl.float32)
        s = tl.sum(k_l * q_l[None, :], axis=1)
        k_r = tl.load(kv_batch + row_off + (kv_lora_rank + offs_r)[None, :],
                      mask=mask_n[:, None] & mask_r[None, :], other=0.0).to(tl.float32)
        s += tl.sum(k_r * q_r[None, :], axis=1)
        s = tl.where(mask_n, s * SCALE, float("-inf"))

        row_max = tl.max(s, axis=0, keep_dims=True)
        m_new = tl.maximum(m_i, row_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0, keep_dims=True)
        acc = acc * alpha + tl.sum(p[:, None] * k_l, axis=0)
        m_i = m_new

    out = acc / l_i
    out_base = out_ptr + pid_b * stride_ob + pid_h * stride_oh
    tl.store(out_base + offs_l, out.to(out_ptr.dtype.element_ty), mask=mask_l)


class Model(nn.Module):

    def __init__(self, nhead: int, kv_lora_rank: int, qk_rope_head_dim: int) -> None:
        super().__init__()
        self.nhead = nhead
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = kv_lora_rank + qk_rope_head_dim
        self.v_head_dim = kv_lora_rank

    def forward(self, q: torch.Tensor, kv_cache: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        batch_size = seq_lens.shape[0]
        out = torch.empty(batch_size, self.nhead, self.v_head_dim, dtype=q.dtype, device=q.device)
        if batch_size == 0:
            return out
        q = q.contiguous()
        kv_cache = kv_cache.contiguous()
        lens = seq_lens.to(device=q.device, dtype=torch.int64)
        starts = torch.zeros(batch_size + 1, dtype=torch.int64, device=q.device)
        starts[1:] = torch.cumsum(lens, 0)
        R = self.kv_lora_rank
        RO = self.qk_rope_head_dim
        BLOCK_L = triton.next_power_of_2(R)
        BLOCK_R = triton.next_power_of_2(max(RO, 1))
        scale = 1.0 / math.sqrt(R + RO)
        grid = (self.nhead, batch_size)
        _mla_decode_kernel[grid](
            q, kv_cache, out, starts, lens,
            q.stride(0), q.stride(1), kv_cache.stride(0),
            out.stride(0), out.stride(1),
            kv_lora_rank=R, rope_dim=RO,
            BLOCK_L=BLOCK_L, BLOCK_R=BLOCK_R, BLOCK_N=16,
            SCALE=scale, num_warps=8, num_stages=1,
        )
        return out
