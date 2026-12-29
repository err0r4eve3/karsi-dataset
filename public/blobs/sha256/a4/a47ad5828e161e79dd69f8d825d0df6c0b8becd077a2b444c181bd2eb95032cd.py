import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _muse_decode_kernel(
    q_ptr, k_ptr, v_ptr, lens_ptr, gate_ptr, out_ptr,
    B, S, H_Q, H_KV,
    sq_b, sq_h, sq_d,
    sk_b, sk_s, sk_h, sk_d,
    sv_b, sv_s, sv_h, sv_d,
    sg_b, sg_c,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUPS: tl.constexpr,
    WINDOW: tl.constexpr,
    EPS: tl.constexpr,
    QSCALE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H_KV
    kv = pid % H_KV

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_valid = offs_m < GROUPS
    d_valid = offs_d < D
    h_idx = kv * GROUPS + offs_m

    q_ptrs = (
        q_ptr + b * sq_b
        + h_idx[:, None] * sq_h
        + offs_d[None, :] * sq_d
    )
    q_mask = m_valid[:, None] & d_valid[None, :]
    qf = tl.load(q_ptrs, mask=q_mask, other=0.0).to(tl.float32)
    q_inv = tl.rsqrt(tl.sum(qf * qf, axis=1) / D + EPS)
    qf = qf * (q_inv * QSCALE)[:, None]
    q_bf = qf.to(tl.bfloat16)

    L = tl.load(lens_ptr + b)
    lo = tl.maximum(L - WINDOW, 0)
    hi = tl.minimum(L, S)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    for t0 in range(lo, hi, BLOCK_N):
        offs_t = t0 + tl.arange(0, BLOCK_N)
        t_valid = (offs_t >= lo) & (offs_t < hi)
        kv_d_mask = t_valid[:, None] & d_valid[None, :]

        k_ptrs = (
            k_ptr + b * sk_b
            + offs_t[:, None] * sk_s
            + kv * sk_h
            + offs_d[None, :] * sk_d
        )
        k_bf = tl.load(k_ptrs, mask=kv_d_mask, other=0.0)
        k_f = k_bf.to(tl.float32)
        k_inv = tl.rsqrt(tl.sum(k_f * k_f, axis=1) / D + EPS)

        scores = tl.dot(q_bf, tl.trans(k_bf))
        scores = scores * k_inv[None, :]
        scores = tl.where(t_valid[None, :], scores, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_ptrs = (
            v_ptr + b * sv_b
            + offs_t[:, None] * sv_s
            + kv * sv_h
            + offs_d[None, :] * sv_d
        )
        v_bf = tl.load(v_ptrs, mask=kv_d_mask, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_bf)
        m_i = m_new

    out = acc / l_i[:, None]

    gate_off = (
        b * sg_b
        + (h_idx[:, None] * D + offs_d[None, :]) * sg_c
    )
    g = tl.load(gate_ptr + gate_off, mask=q_mask, other=0.0).to(tl.float32)
    out = out * (1.0 / (1.0 + tl.exp(-g)))

    out_ptrs = (
        out_ptr
        + b * (H_Q * D)
        + h_idx[:, None] * D
        + offs_d[None, :]
    )
    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=q_mask)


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
        out = torch.empty((bsz, h_q * d), device=q.device, dtype=q.dtype)

        block_m = max(16, triton.next_power_of_2(groups))
        block_d = triton.next_power_of_2(d)
        grid = (bsz * h_kv,)
        _muse_decode_kernel[grid](
            q, k_cache, v_cache, cache_seqlens, attn_gate, out,
            bsz, max_s, h_q, h_kv,
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            attn_gate.stride(0), attn_gate.stride(1),
            D=d,
            BLOCK_D=block_d,
            BLOCK_M=block_m,
            BLOCK_N=32,
            GROUPS=groups,
            WINDOW=int(self.window_size),
            EPS=float(self.rms_eps),
            QSCALE=float(self.extra_query_scale / math.sqrt(d)),
            num_warps=4,
            num_stages=1,
        )
        return out
