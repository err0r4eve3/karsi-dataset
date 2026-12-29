import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    q_ptr, kv_ptr, sl_ptr, out_ptr,
    part_ptr, partm_ptr, partl_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kvt, stride_kvd,
    stride_ob, stride_oh, stride_od,
    NH: tl.constexpr,
    D: tl.constexpr,
    DR: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLIT: tl.constexpr,
    LOG2E: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid = tl.program_id(0)
    n_hb = NH // BLOCK_H
    b = pid // n_hb
    hb = (pid % n_hb) * BLOCK_H

    # prefix sum of seq_lens to find kv start offset for batch b
    start = tl.zeros((), dtype=tl.int32)
    for i in range(BATCH):
        si = tl.load(sl_ptr + i)
        start += tl.where(i < b, si, 0)
    seq_len = tl.load(sl_ptr + b)

    sid = tl.program_id(1)
    chunk = tl.cdiv(tl.cdiv(seq_len, SPLIT), BLOCK_N) * BLOCK_N
    n0 = sid * chunk
    n1 = tl.minimum(seq_len, n0 + chunk)

    offs_h = hb + tl.arange(0, BLOCK_H)
    mask_h = offs_h < NH
    offs_d = tl.arange(0, D)
    offs_dr = tl.arange(0, DR)

    qbase = q_ptr + b * stride_qb + offs_h[:, None] * stride_qh
    q_pe = tl.load(qbase + (D + offs_dr)[None, :] * stride_qd, mask=mask_h[:, None], other=0.0)

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, D], dtype=tl.float32)

    for n in range(n0, n1, BLOCK_N):
        offs_n = n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n1
        kvbase = kv_ptr + (start + offs_n)[:, None] * stride_kvt

        s = tl.zeros([BLOCK_H, BLOCK_N], dtype=tl.float32)
        for d in range(0, D, BLOCK_D):
            offs_bd = d + tl.arange(0, BLOCK_D)
            q_c = tl.load(qbase + offs_bd[None, :] * stride_qd, mask=mask_h[:, None], other=0.0)
            k_c = tl.load(kvbase + offs_bd[None, :] * stride_kvd, mask=mask_n[:, None], other=0.0)
            s += tl.dot(q_c, tl.trans(k_c))
        k_pe = tl.load(kvbase + (D + offs_dr)[None, :] * stride_kvd, mask=mask_n[:, None], other=0.0)
        s += tl.dot(q_pe, tl.trans(k_pe))
        s = s * SCALE
        s = tl.where(mask_n[None, :], s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        p = tl.math.exp2((s - m_new[:, None]) * LOG2E)
        alpha = tl.math.exp2((m_i - m_new) * LOG2E)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        k_nope = tl.load(kvbase + offs_d[None, :] * stride_kvd, mask=mask_n[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k_nope)
        m_i = m_new

    if SPLIT == 1:
        o = acc / l_i[:, None]
        obase = out_ptr + b * stride_ob + offs_h[:, None] * stride_oh
        tl.store(obase + offs_d[None, :] * stride_od, o.to(tl.bfloat16), mask=mask_h[:, None])
    else:
        row = b * NH + offs_h
        pbase = part_ptr + (row[:, None] * SPLIT + sid) * D
        tl.store(pbase + offs_d[None, :], acc, mask=mask_h[:, None])
        ml_idx = row * SPLIT + sid
        tl.store(partm_ptr + ml_idx, m_i, mask=mask_h)
        tl.store(partl_ptr + ml_idx, l_i, mask=mask_h)


@triton.jit
def _mla_merge_kernel(
    part_ptr, partm_ptr, partl_ptr, out_ptr,
    stride_ob, stride_oh, stride_od,
    NH: tl.constexpr,
    D: tl.constexpr,
    SPLIT: tl.constexpr,
    LOG2E: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // NH
    h = pid % NH
    offs_s = tl.arange(0, SPLIT)
    offs_d = tl.arange(0, D)
    base = pid * SPLIT
    m_s = tl.load(partm_ptr + base + offs_s)
    l_s = tl.load(partl_ptr + base + offs_s)
    m_g = tl.max(m_s, axis=0)
    w = tl.math.exp2((m_s - m_g) * LOG2E)
    denom = tl.sum(w * l_s, axis=0)
    a = tl.load(part_ptr + (base + offs_s)[:, None] * D + offs_d[None, :])
    acc = tl.sum(w[:, None] * a, axis=0)
    o = acc / denom
    tl.store(out_ptr + b * stride_ob + h * stride_oh + offs_d * stride_od, o.to(tl.bfloat16))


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
        avg_seq = max(1, kv_cache.shape[0] // batch_size)
        BLOCK_H = 16 if (batch_size * (self.nhead // 16)) >= 8 else (8 if (batch_size * (self.nhead // 8)) >= 8 else 4)
        BLOCK_N = 32
        n_hb = self.nhead // BLOCK_H
        base_blocks = batch_size * n_hb
        need = max(1, min(8, (96 + base_blocks - 1) // base_blocks))
        SPLIT = max(1, min(need, max(1, avg_seq // 64)))
        SPLIT = 1 if SPLIT <= 1 else (2 if SPLIT <= 2 else (4 if SPLIT <= 4 else 8))
        if SPLIT > 1:
            part = torch.empty(batch_size * self.nhead * SPLIT * self.v_head_dim,
                               dtype=torch.float32, device=q.device)
            part_m = torch.empty(batch_size * self.nhead * SPLIT, dtype=torch.float32, device=q.device)
            part_l = torch.empty(batch_size * self.nhead * SPLIT, dtype=torch.float32, device=q.device)
        else:
            part = out
            part_m = out
            part_l = out
        _mla_decode_kernel[(base_blocks, SPLIT)](
            q, kv_cache, seq_lens, out,
            part, part_m, part_l,
            q.stride(0), q.stride(1), q.stride(2),
            kv_cache.stride(0), kv_cache.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            NH=self.nhead,
            D=self.kv_lora_rank,
            DR=self.qk_rope_head_dim,
            BATCH=batch_size,
            BLOCK_H=BLOCK_H,
            BLOCK_N=BLOCK_N,
            BLOCK_D=128,
            SPLIT=SPLIT,
            LOG2E=1.4426950408889634,
            SCALE=(self.qk_head_dim) ** -0.5,
            num_warps=8,
            num_stages=1,
        )
        if SPLIT > 1:
            _mla_merge_kernel[(batch_size * self.nhead,)](
                part, part_m, part_l, out,
                out.stride(0), out.stride(1), out.stride(2),
                NH=self.nhead,
                D=self.v_head_dim,
                SPLIT=SPLIT,
                LOG2E=1.4426950408889634,
                num_warps=4,
                num_stages=1,
            )
        return out
