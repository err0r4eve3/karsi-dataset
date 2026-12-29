import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _muse_sw_part(
    q_ptr, k_ptr, v_ptr, seqlens_ptr, m_ptr, l_ptr, acc_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_ks, stride_kh, stride_kd,
    stride_vb, stride_vs, stride_vh, stride_vd,
    stride_mb, stride_mh, stride_ms, stride_mg,
    stride_ab, stride_ah, stride_as, stride_ag, stride_ad,
    GROUPS: tl.constexpr, D: tl.constexpr, WINDOW: tl.constexpr,
    EPS: tl.constexpr, QSCALE: tl.constexpr,
    SLICE: tl.constexpr, BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    sp = tl.program_id(2)
    L = tl.load(seqlens_ptr + b)
    start = tl.maximum(L - WINDOW, 0)
    lo = start + sp * SLICE
    hi = tl.minimum(lo + SLICE, L)
    offs_g = tl.arange(0, GROUPS)
    offs_d = tl.arange(0, D)
    qh = kvh * GROUPS + offs_g
    q = tl.load(q_ptr + b * stride_qb + qh[:, None] * stride_qh + offs_d[None, :] * stride_qd).to(tl.float32)
    q = q * (QSCALE / tl.sqrt(tl.sum(q * q, axis=1) / D + EPS))[:, None]
    qb = q.to(tl.bfloat16)
    m_i = tl.full([GROUPS], float("-inf"), tl.float32)
    l_i = tl.zeros([GROUPS], tl.float32)
    acc = tl.zeros([GROUPS, D], tl.float32)
    k_base = k_ptr + b * stride_kb + kvh * stride_kh
    v_base = v_ptr + b * stride_vb + kvh * stride_vh
    for s0 in range(lo, hi, BLOCK_N):
        offs_n = s0 + tl.arange(0, BLOCK_N)
        nmask = offs_n < hi
        k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd,
                    mask=nmask[:, None], other=0.0).to(tl.float32)
        k = k * (1.0 / tl.sqrt(tl.sum(k * k, axis=1) / D + EPS))[:, None]
        sc = tl.dot(qb, tl.trans(k.to(tl.bfloat16)))
        sc = tl.where(nmask[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp2((m_i - m_new) * 1.4426950408889634)
        p = tl.exp2((sc - m_new[:, None]) * 1.4426950408889634)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd,
                    mask=nmask[:, None], other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_new
    tl.store(m_ptr + b * stride_mb + kvh * stride_mh + sp * stride_ms + offs_g * stride_mg, m_i)
    tl.store(l_ptr + b * stride_mb + kvh * stride_mh + sp * stride_ms + offs_g * stride_mg, l_i)
    tl.store(acc_ptr + b * stride_ab + kvh * stride_ah + sp * stride_as
             + offs_g[:, None] * stride_ag + offs_d[None, :] * stride_ad,
             acc.to(acc_ptr.dtype.element_ty))


@triton.jit
def _muse_sw_combine(
    m_ptr, l_ptr, acc_ptr, gate_ptr, out_ptr,
    stride_mb, stride_mh, stride_ms, stride_mg,
    stride_ab, stride_ah, stride_as, stride_ag, stride_ad,
    stride_gb, stride_gd,
    stride_ob, stride_oh, stride_od,
    GROUPS: tl.constexpr, D: tl.constexpr, SPLIT: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    kvh = h // GROUPS
    g = h % GROUPS
    offs_s = tl.arange(0, SPLIT)
    offs_d = tl.arange(0, D)
    m = tl.load(m_ptr + b * stride_mb + kvh * stride_mh + offs_s * stride_ms + g * stride_mg)
    l = tl.load(l_ptr + b * stride_mb + kvh * stride_mh + offs_s * stride_ms + g * stride_mg)
    M = tl.max(m, axis=0)
    w = tl.exp2((m - M) * 1.4426950408889634)
    ltot = tl.sum(l * w, axis=0)
    acc = tl.zeros([D], tl.float32)
    for s in range(SPLIT):
        wt = tl.sum(tl.where(offs_s == s, w, 0.0), axis=0)
        a = tl.load(acc_ptr + b * stride_ab + kvh * stride_ah + s * stride_as + g * stride_ag + offs_d * stride_ad).to(tl.float32)
        acc += a * wt
    ctx = acc / ltot
    gg = tl.load(gate_ptr + b * stride_gb + h * D + offs_d * stride_gd).to(tl.float32)
    o = ctx * (1.0 / (1.0 + tl.exp(-gg)))
    tl.store(out_ptr + b * stride_ob + h * stride_oh + offs_d * stride_od,
             o.to(out_ptr.dtype.element_ty))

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
        h_kv = k_cache.shape[2]
        max_s = k_cache.shape[1]
        groups = h_q // h_kv

        out = torch.empty((bsz, h_q, d), dtype=orig_dtype, device=q.device)
        bh = bsz * h_kv
        wlen = min(self.window_size, max_s)
        slice_w = 1 << max(6, min(8, (max(1, -(-wlen * bh // 384)) - 1).bit_length()))
        split = 1
        while split * slice_w < wlen:
            split *= 2
        m_scr = torch.empty((bsz, h_kv, split, groups), dtype=torch.float32, device=q.device)
        l_scr = torch.empty((bsz, h_kv, split, groups), dtype=torch.float32, device=q.device)
        acc_scr = torch.empty((bsz, h_kv, split, groups, d), dtype=torch.bfloat16, device=q.device)
        _muse_sw_part[(bsz, h_kv, split)](
            q, k_cache, v_cache, cache_seqlens, m_scr, l_scr, acc_scr,
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            m_scr.stride(0), m_scr.stride(1), m_scr.stride(2), m_scr.stride(3),
            acc_scr.stride(0), acc_scr.stride(1), acc_scr.stride(2), acc_scr.stride(3), acc_scr.stride(4),
            GROUPS=groups, D=d, WINDOW=self.window_size,
            EPS=self.rms_eps, QSCALE=self.extra_query_scale / math.sqrt(d),
            SLICE=slice_w, BLOCK_N=32, num_warps=4, num_stages=1,
        )
        _muse_sw_combine[(bsz, h_q)](
            m_scr, l_scr, acc_scr, attn_gate, out,
            m_scr.stride(0), m_scr.stride(1), m_scr.stride(2), m_scr.stride(3),
            acc_scr.stride(0), acc_scr.stride(1), acc_scr.stride(2), acc_scr.stride(3), acc_scr.stride(4),
            attn_gate.stride(0), attn_gate.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            GROUPS=groups, D=d, SPLIT=split, num_warps=4,
        )
        return out.reshape(bsz, h_q * d)
