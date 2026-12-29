import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _muse_splitkv_attn(
    q_ptr, k_ptr, v_ptr, lens_ptr, part_acc_ptr, part_ml_ptr,
    sqb, sqh, sqd,
    skb, sks, skh, skd,
    svb, svs, svh, svd,
    H_kv, G,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    EPS: tl.constexpr,
    D: tl.constexpr,
    GB: tl.constexpr,
    BN: tl.constexpr,
    SPLIT: tl.constexpr,
    NCH: tl.constexpr,
):
    pid = tl.program_id(0)
    split = pid % SPLIT
    t = pid // SPLIT
    chunk = t % NCH
    t2 = t // NCH
    hkv = t2 % H_kv
    b = t2 // H_kv

    offs_g = tl.arange(0, GB)
    offs_d = tl.arange(0, D)
    local_g = chunk * GB + offs_g
    g_mask = local_g < G
    head_ids = hkv * G + local_g

    L = tl.load(lens_ptr + b)
    win_start = tl.maximum(L - WINDOW, 0)
    n_keys = L - win_start
    total_blks = (n_keys + BN - 1) // BN
    blks_per_split = (total_blks + SPLIT - 1) // SPLIT
    blk_start = split * blks_per_split
    blk_end = tl.minimum(total_blks, blk_start + blks_per_split)

    q_ptrs = q_ptr + b * sqb + head_ids[:, None] * sqh + offs_d[None, :] * sqd
    q = tl.load(q_ptrs, mask=g_mask[:, None], other=0.0).to(tl.float32)
    qmean = tl.sum(q * q, axis=1) / D
    q = q * (tl.rsqrt(qmean + EPS) * SCALE)[:, None]
    qb = q.to(tl.bfloat16)

    m_i = tl.full([GB], float("-inf"), tl.float32)
    l_i = tl.zeros([GB], tl.float32)
    acc = tl.zeros([GB, D], tl.float32)

    for blk in range(blk_start, blk_end):
        offs_t = win_start + blk * BN + tl.arange(0, BN)
        t_mask = offs_t < L
        k_ptrs = k_ptr + b * skb + offs_t[:, None] * sks + hkv * skh + offs_d[None, :] * skd
        k = tl.load(k_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        kms = tl.sum(k * k, axis=1) / D
        kn = (k * tl.rsqrt(kms + EPS)[:, None]).to(tl.bfloat16)
        s = tl.dot(qb, tl.trans(kn))
        s = tl.where(t_mask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v_ptrs = v_ptr + b * svb + offs_t[:, None] * svs + hkv * svh + offs_d[None, :] * svd
        v = tl.load(v_ptrs, mask=t_mask[:, None], other=0.0)
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    p_acc = part_acc_ptr + pid * (GB * D) + offs_g[:, None] * D + offs_d[None, :]
    tl.store(p_acc, acc)
    p_ml = part_ml_ptr + pid * (GB * 2) + offs_g * 2
    tl.store(p_ml, m_i)
    tl.store(p_ml + 1, l_i)


@triton.jit
def _muse_combine_gate(
    part_acc_ptr, part_ml_ptr, gate_ptr, out_ptr,
    sgb, sgd, sob, sod,
    H_kv, G,
    D: tl.constexpr,
    GB: tl.constexpr,
    SPLIT: tl.constexpr,
    NCH: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk = pid % NCH
    t = pid // NCH
    hkv = t % H_kv
    b = t // H_kv

    offs_g = tl.arange(0, GB)
    offs_d = tl.arange(0, D)
    local_g = chunk * GB + offs_g
    g_mask = local_g < G
    head_ids = hkv * G + local_g

    acc_base = part_acc_ptr + pid * (SPLIT * GB * D)
    ml_base = part_ml_ptr + pid * (SPLIT * GB * 2)

    m_g = tl.full([GB], float("-inf"), tl.float32)
    for s in tl.static_range(SPLIT):
        m_s = tl.load(ml_base + s * (GB * 2) + offs_g * 2)
        m_g = tl.maximum(m_g, m_s)

    acc = tl.zeros([GB, D], tl.float32)
    l_tot = tl.zeros([GB], tl.float32)
    for s in tl.static_range(SPLIT):
        a_s = tl.load(acc_base + s * (GB * D) + offs_g[:, None] * D + offs_d[None, :])
        m_s = tl.load(ml_base + s * (GB * 2) + offs_g * 2)
        l_s = tl.load(ml_base + s * (GB * 2) + offs_g * 2 + 1)
        w = tl.where(m_s == float("-inf"), 0.0, tl.exp(m_s - m_g))
        acc += a_s * w[:, None]
        l_tot += l_s * w

    out = acc / l_tot[:, None]
    col = head_ids[:, None] * D + offs_d[None, :]
    gate = tl.load(gate_ptr + b * sgb + col * sgd, mask=g_mask[:, None], other=0.0).to(tl.float32)
    out = out / (1.0 + tl.exp(-gate))
    tl.store(out_ptr + b * sob + col * sod, out.to(tl.bfloat16), mask=g_mask[:, None])

class Model(nn.Module):
    """Meta Muse-Glimmer style 16:1 GQA sliding-window decode attention
    with weightless QK-RMSNorm, extra_query_scale, and sigmoid attention output gate.
    """
    def __init__(
        self,
        num_heads: int = 32,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        window_size: int = 2048,
        extra_query_scale: float = 1.15,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.window_size = window_size
        self.extra_query_scale = extra_query_scale
        self.rms_eps = rms_eps

    def forward(
        self,
        q: torch.Tensor,              # [B, H_q, D] bf16
        k_cache: torch.Tensor,        # [B, S, H_kv, D] bf16
        v_cache: torch.Tensor,        # [B, S, H_kv, D] bf16
        cache_seqlens: torch.Tensor,  # [B] int32, each in [1, S]
        attn_gate: torch.Tensor,      # [B, H_q * D] bf16
    ) -> torch.Tensor:
        orig_dtype = q.dtype
        bsz, h_q, d = q.shape
        _, max_s, h_kv, _ = k_cache.shape
        groups = h_q // h_kv
        out = torch.empty((bsz, h_q * d), device=q.device, dtype=orig_dtype)
        GB = 16
        BN = 64
        SPLIT = 8
        n_chunks = (groups + GB - 1) // GB
        n_prog = bsz * h_kv * n_chunks
        part_acc = torch.empty((n_prog * SPLIT, GB, d), device=q.device, dtype=torch.float32)
        part_ml = torch.empty((n_prog * SPLIT, GB, 2), device=q.device, dtype=torch.float32)
        _muse_splitkv_attn[(n_prog * SPLIT,)](
            q, k_cache, v_cache, cache_seqlens, part_acc, part_ml,
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            h_kv, groups,
            WINDOW=tl.constexpr(self.window_size),
            SCALE=tl.constexpr(self.extra_query_scale / math.sqrt(d)),
            EPS=tl.constexpr(self.rms_eps),
            D=tl.constexpr(d), GB=tl.constexpr(GB), BN=tl.constexpr(BN),
            SPLIT=tl.constexpr(SPLIT), NCH=tl.constexpr(n_chunks),
            num_warps=4, num_stages=2,
        )
        _muse_combine_gate[(n_prog,)](
            part_acc, part_ml, attn_gate, out,
            attn_gate.stride(0), attn_gate.stride(1),
            out.stride(0), out.stride(1),
            h_kv, groups,
            D=tl.constexpr(d), GB=tl.constexpr(GB),
            SPLIT=tl.constexpr(SPLIT), NCH=tl.constexpr(n_chunks),
            num_warps=4, num_stages=1,
        )
        return out
