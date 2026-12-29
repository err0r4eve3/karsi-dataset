import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _muse_swa_stage1_kernel(
    q_ptr, k_ptr, v_ptr, seq_ptr,
    part_acc_ptr, part_m_ptr, part_l_ptr,
    stride_qb, stride_qh,
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    QSCALE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid % SPLIT
    bh = pid // SPLIT
    b = bh // H_kv
    hk = bh % H_kv

    L = tl.load(seq_ptr + b)
    start = tl.maximum(L - WINDOW, 0).to(tl.int32)
    total_blks = tl.cdiv(L - start, BLOCK_N)
    blks_per_split = tl.cdiv(total_blks, SPLIT)
    blk_start = s * blks_per_split
    blk_end = tl.minimum(total_blks, blk_start + blks_per_split)

    offs_g = tl.arange(0, G)
    offs_d = tl.arange(0, D)
    h_q = hk * G + offs_g

    q = tl.load(q_ptr + b * stride_qb + h_q[:, None] * stride_qh + offs_d[None, :]).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=1) / D + EPS)[:, None]
    q = (q * QSCALE).to(tl.bfloat16)

    m_i = tl.full([G], float("-inf"), tl.float32)
    l_i = tl.zeros([G], tl.float32)
    acc = tl.zeros([G, D], tl.float32)

    k_base = k_ptr + b * stride_kb + hk * stride_kh
    v_base = v_ptr + b * stride_vb + hk * stride_vh
    LOG2E = 1.4426950408889634

    for blk in range(blk_start, blk_end):
        offs_n = start + blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < L
        k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :],
                    mask=mask_n[:, None], other=0.0).to(tl.float32)
        k = k * tl.rsqrt(tl.sum(k * k, axis=1) / D + EPS)[:, None]
        qk = tl.dot(q, tl.trans(k.to(tl.bfloat16)))
        qk = tl.where(mask_n[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp2((m_i - m_new) * LOG2E)
        p = tl.exp2((qk - m_new[:, None]) * LOG2E)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :],
                    mask=mask_n[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    part_off = pid * G
    tl.store(part_m_ptr + part_off + offs_g, m_i)
    tl.store(part_l_ptr + part_off + offs_g, l_i)
    tl.store(part_acc_ptr + part_off * D + offs_g[:, None] * D + offs_d[None, :], acc)


@triton.jit
def _muse_swa_combine_kernel(
    part_acc_ptr, part_m_ptr, part_l_ptr, gate_ptr, out_ptr,
    stride_gb, stride_ob,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    SPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (H_kv * G)
    rem = pid % (H_kv * G)
    hk = rem // G
    g = rem % G
    h = rem

    offs_s = tl.arange(0, SPLIT)
    offs_d = tl.arange(0, D)
    base_split = (b * H_kv + hk) * SPLIT
    LOG2E = 1.4426950408889634

    sp = base_split + offs_s
    m_all = tl.load(part_m_ptr + sp * G + g)
    l_all = tl.load(part_l_ptr + sp * G + g)
    a_all = tl.load(part_acc_ptr + (sp * G + g)[:, None] * D + offs_d[None, :])

    m_g = tl.max(m_all, axis=0)
    w = tl.exp2((m_all - m_g) * LOG2E)
    l_g = tl.sum(l_all * w, axis=0)
    acc = tl.sum(a_all * w[:, None], axis=0)
    out = acc / l_g

    gate = tl.load(gate_ptr + b * stride_gb + h * D + offs_d).to(tl.float32)
    out = out * (1.0 / (1.0 + tl.exp(-gate)))
    tl.store(out_ptr + b * stride_ob + h * D + offs_d, out.to(tl.bfloat16))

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
        bsz, h_q, d = q.shape
        _, max_s, h_kv, _ = k_cache.shape
        groups = h_q // h_kv
        bh = bsz * h_kv
        if bh <= 2:
            split = 32
        elif bh <= 8:
            split = 16
        else:
            split = 8
        part_acc = torch.empty((bh * split, groups, d), device=q.device, dtype=torch.float32)
        part_m = torch.empty((bh * split, groups), device=q.device, dtype=torch.float32)
        part_l = torch.empty((bh * split, groups), device=q.device, dtype=torch.float32)
        out = torch.empty((bsz, h_q * d), device=q.device, dtype=q.dtype)
        _muse_swa_stage1_kernel[(bh * split,)](
            q, k_cache, v_cache, cache_seqlens,
            part_acc, part_m, part_l,
            q.stride(0), q.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            H_kv=h_kv, G=groups, D=d,
            WINDOW=tl.constexpr(self.window_size),
            QSCALE=tl.constexpr(self.extra_query_scale / math.sqrt(d)),
            EPS=tl.constexpr(self.rms_eps),
            BLOCK_N=64, SPLIT=split,
            num_warps=4, num_stages=2,
        )
        _muse_swa_combine_kernel[(bsz * h_q,)](
            part_acc, part_m, part_l, attn_gate, out,
            attn_gate.stride(0), out.stride(0),
            H_kv=h_kv, G=groups, D=d, SPLIT=split,
            num_warps=1, num_stages=1,
        )
        return out
