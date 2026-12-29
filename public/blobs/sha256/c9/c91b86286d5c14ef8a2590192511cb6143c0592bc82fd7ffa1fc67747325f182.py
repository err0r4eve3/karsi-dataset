import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _muse_swa_decode_kernel(
    q_ptr, k_ptr, v_ptr, seq_ptr, gate_ptr, out_ptr,
    stride_qb, stride_qh,
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    stride_gb,
    stride_ob, stride_oh,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    QSCALE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H_kv
    hk = pid % H_kv

    L = tl.load(seq_ptr + b)
    start = tl.maximum(L - WINDOW, 0).to(tl.int32)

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

    for start_n in range(start, L, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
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

    out = acc / l_i[:, None]
    g = tl.load(gate_ptr + b * stride_gb + h_q[:, None] * D + offs_d[None, :]).to(tl.float32)
    out = out * (1.0 / (1.0 + tl.exp(-g)))
    tl.store(out_ptr + b * stride_ob + h_q[:, None] * stride_oh + offs_d[None, :],
             out.to(tl.bfloat16))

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
        out = torch.empty((bsz, h_q, d), device=q.device, dtype=q.dtype)
        grid = (bsz * h_kv,)
        _muse_swa_decode_kernel[grid](
            q, k_cache, v_cache, cache_seqlens, attn_gate, out,
            q.stride(0), q.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            attn_gate.stride(0),
            out.stride(0), out.stride(1),
            H_kv=h_kv, G=groups, D=d,
            WINDOW=tl.constexpr(self.window_size),
            QSCALE=tl.constexpr(self.extra_query_scale / math.sqrt(d)),
            EPS=tl.constexpr(self.rms_eps),
            BLOCK_N=64,
            num_warps=4,
            num_stages=2,
        )
        return out
