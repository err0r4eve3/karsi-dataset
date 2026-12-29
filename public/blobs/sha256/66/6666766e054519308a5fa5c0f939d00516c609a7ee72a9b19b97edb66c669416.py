import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mla_decode_fwd(
    q_ptr, kv_ptr, seq_ptr, out_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kv, stride_kvd,
    stride_ob, stride_oh, stride_od,
    H,
    KV_LORA: tl.constexpr,
    ROPE: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    num_hb = tl.cdiv(H, BLOCK_H)
    b = pid // num_hb
    hb = pid % num_hb
    h0 = hb * BLOCK_H

    L = tl.load(seq_ptr + b)
    offs_b = tl.arange(0, BLOCK_B)
    prev = tl.load(seq_ptr + offs_b, mask=offs_b < b, other=0)
    start = tl.sum(prev, axis=0)

    offs_h = h0 + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    offs_dn = tl.arange(0, KV_LORA)
    offs_dr = tl.arange(0, ROPE)

    q_row = q_ptr + b * stride_qb + offs_h[:, None] * stride_qh
    qn = tl.load(q_row + offs_dn[None, :] * stride_qd, mask=h_mask[:, None], other=0.0)
    qr = tl.load(q_row + (KV_LORA + offs_dr)[None, :] * stride_qd, mask=h_mask[:, None], other=0.0)

    m_i = tl.zeros([BLOCK_H], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, KV_LORA], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    for n0 in range(0, L, BLOCK_N):
        n_idx = n0 + offs_n
        n_mask = n_idx < L
        kv_row = kv_ptr + (start + n_idx[:, None]) * stride_kv
        kn = tl.load(kv_row + offs_dn[None, :] * stride_kvd, mask=n_mask[:, None], other=0.0)
        kr = tl.load(kv_row + (KV_LORA + offs_dr)[None, :] * stride_kvd, mask=n_mask[:, None], other=0.0)

        s = tl.dot(qn, tl.trans(kn))
        s = tl.dot(qr, tl.trans(kr), s)
        s = tl.where(n_mask[None, :], s * SCALE, float("-inf"))

        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), kn, acc)
        m_i = m_new

    o = acc / l_i[:, None]
    o_row = out_ptr + b * stride_ob + offs_h[:, None] * stride_oh
    tl.store(o_row + offs_dn[None, :] * stride_od, o.to(out_ptr.dtype.element_ty), mask=h_mask[:, None])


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
        nhead = q.shape[1]
        out = torch.empty((batch_size, nhead, self.v_head_dim), dtype=q.dtype, device=q.device)
        BLOCK_H = 16
        BLOCK_N = 32
        grid = (batch_size * triton.cdiv(nhead, BLOCK_H),)
        scale = (self.qk_head_dim ** -0.5) * 1.4426950408889634
        _mla_decode_fwd[grid](
            q, kv_cache, seq_lens, out,
            q.stride(0), q.stride(1), q.stride(2),
            kv_cache.stride(0), kv_cache.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            nhead,
            KV_LORA=self.kv_lora_rank,
            ROPE=self.qk_rope_head_dim,
            SCALE=scale,
            BLOCK_H=BLOCK_H,
            BLOCK_N=BLOCK_N,
            BLOCK_B=32,
            num_warps=8,
            num_stages=1,
        )
        return out
