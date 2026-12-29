import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _muse_gqa_sw_decode(
    q_ptr, k_ptr, v_ptr, seqlens_ptr, gate_ptr, out_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_ks, stride_kh, stride_kd,
    stride_vb, stride_vs, stride_vh, stride_vd,
    stride_gb, stride_gd,
    stride_ob, stride_oh, stride_od,
    GROUPS: tl.constexpr, D: tl.constexpr, WINDOW: tl.constexpr,
    EPS: tl.constexpr, QSCALE: tl.constexpr, BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    L = tl.load(seqlens_ptr + b)
    if L > 0:
        start = tl.maximum(L - WINDOW, 0)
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
        for s0 in range(start, L, BLOCK_N):
            offs_n = s0 + tl.arange(0, BLOCK_N)
            nmask = offs_n < L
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
        ctx = acc / l_i[:, None]
        g = tl.load(gate_ptr + b * stride_gb + qh[:, None] * D + offs_d[None, :] * stride_gd).to(tl.float32)
        o = ctx * (1.0 / (1.0 + tl.exp(-g)))
        tl.store(out_ptr + b * stride_ob + qh[:, None] * stride_oh + offs_d[None, :] * stride_od,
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
        groups = h_q // h_kv

        out = torch.empty((bsz, h_q, d), dtype=orig_dtype, device=q.device)
        grid = (bsz, h_kv)
        _muse_gqa_sw_decode[grid](
            q, k_cache, v_cache, cache_seqlens, attn_gate, out,
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            attn_gate.stride(0), attn_gate.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            GROUPS=groups, D=d, WINDOW=self.window_size,
            EPS=self.rms_eps, QSCALE=self.extra_query_scale / math.sqrt(d),
            BLOCK_N=64, num_warps=4, num_stages=1,
        )
        return out.reshape(bsz, h_q * d)
