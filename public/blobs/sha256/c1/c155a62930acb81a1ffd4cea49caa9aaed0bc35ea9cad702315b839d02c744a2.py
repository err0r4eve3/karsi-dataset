import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

_LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _decode_partial(
    q_ptr, k_ptr, v_ptr, seqlens_ptr,
    acc_ptr, m_ptr, l_ptr,
    stride_qb: tl.constexpr, stride_qh: tl.constexpr, stride_qd: tl.constexpr,
    stride_kb: tl.constexpr, stride_ks: tl.constexpr, stride_kh: tl.constexpr, stride_kd: tl.constexpr,
    stride_vb: tl.constexpr, stride_vs: tl.constexpr, stride_vh: tl.constexpr, stride_vd: tl.constexpr,
    stride_sl: tl.constexpr,
    H_q: tl.constexpr,
    H_kv: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    WINDOW: tl.constexpr,
    GROUPS: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    BN: tl.constexpr,
    SPLITS: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid % SPLITS
    t = pid // SPLITS
    kvh = t % H_kv
    b = t // H_kv
    b64 = b.to(tl.int64)

    L = tl.load(seqlens_ptr + b64 * stride_sl).to(tl.int32)
    win_start = tl.maximum(0, L - WINDOW)
    nt = L - win_start
    n_blocks = (nt + BN - 1) // BN
    blk_start = (s * n_blocks) // SPLITS
    blk_end = ((s + 1) * n_blocks) // SPLITS

    offs_h = tl.arange(0, BH)
    offs_d = tl.arange(0, BD)
    h_mask = offs_h < GROUPS
    d_mask = offs_d < D
    q_mask = h_mask[:, None] & d_mask[None, :]

    h_base = kvh * GROUPS
    q_ptrs = (
        q_ptr
        + b64 * stride_qb
        + (h_base + offs_h)[:, None] * stride_qh
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=q_mask, other=0.0).to(tl.float32)
    q_rms = tl.rsqrt(tl.sum(q * q, axis=1) / D + EPS)
    q = q * q_rms[:, None] * SCALE
    q_bf = q.to(tl.bfloat16)

    m_i = tl.full([BH], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BH], dtype=tl.float32)
    acc = tl.zeros([BH, BD], dtype=tl.float32)

    kvh64 = kvh.to(tl.int64)
    k_base = k_ptr + b64 * stride_kb + kvh64 * stride_kh
    v_base = v_ptr + b64 * stride_vb + kvh64 * stride_vh

    for bi in range(blk_start, blk_end):
        t0 = win_start + bi * BN
        offs_n = t0 + tl.arange(0, BN)
        n_mask = offs_n < L
        k_ptrs = k_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        k_rms = tl.rsqrt(tl.sum(k * k, axis=1) / D + EPS)
        kb = (k * k_rms[:, None]).to(tl.bfloat16)
        s_mat = tl.dot(q_bf, tl.trans(kb), out_dtype=tl.float32)
        s_mat = tl.where(n_mask[None, :], s_mat, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s_mat, axis=1))
        alpha = tl.exp2((m_i - m_new) * _LOG2E)
        p = tl.exp2((s_mat - m_new[:, None]) * _LOG2E)
        p = tl.where(n_mask[None, :], p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v_ptrs = v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd
        vb = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vb, out_dtype=tl.float32)
        m_i = m_new

    row = (b * H_q + (h_base + offs_h)) * SPLITS + s
    acc_ptrs = acc_ptr + row[:, None] * D + offs_d[None, :]
    tl.store(acc_ptrs, acc, mask=h_mask[:, None] & d_mask[None, :])
    tl.store(m_ptr + row, m_i, mask=h_mask)
    tl.store(l_ptr + row, l_i, mask=h_mask)


@triton.jit
def _decode_combine(
    acc_ptr, m_ptr, l_ptr, gate_ptr, out_ptr,
    stride_gb: tl.constexpr, stride_gd: tl.constexpr, stride_ob: tl.constexpr,
    H_q: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid % H_q
    b = pid // H_q

    offs_d = tl.arange(0, BD)
    d_mask = offs_d < D
    offs_s = tl.arange(0, BLOCK_S)
    s_mask = offs_s < SPLITS

    row0 = (b * H_q + h) * SPLITS
    m_s = tl.load(m_ptr + row0 + offs_s, mask=s_mask, other=float("-inf"))
    l_s = tl.load(l_ptr + row0 + offs_s, mask=s_mask, other=0.0)
    m_tot = tl.max(m_s, axis=0)
    w = tl.exp2((m_s - m_tot) * _LOG2E)
    l_tot = tl.sum(l_s * w, axis=0)

    a_ptrs = acc_ptr + (row0 + offs_s)[:, None] * D + offs_d[None, :]
    acc2 = tl.load(a_ptrs, mask=s_mask[:, None] & d_mask[None, :], other=0.0)
    ctx = tl.sum(acc2 * w[:, None], axis=0) / l_tot

    g = tl.load(
        gate_ptr + b.to(tl.int64) * stride_gb + (h.to(tl.int64) * D + offs_d) * stride_gd,
        mask=d_mask, other=0.0,
    ).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    out = ctx * sig
    tl.store(
        out_ptr + b.to(tl.int64) * stride_ob + h.to(tl.int64) * D + offs_d,
        out.to(tl.bfloat16),
        mask=d_mask,
    )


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

        BN = 64
        groups_ctas = bsz * h_kv
        max_valid = min(int(max_s), int(self.window_size))
        max_blocks = max(1, (max_valid + BN - 1) // BN)
        splits = max(1, min(max_blocks, (192 + groups_ctas - 1) // groups_ctas))

        BD = max(16, triton.next_power_of_2(d))
        BH = max(16, triton.next_power_of_2(groups))
        BLOCK_S = max(1, triton.next_power_of_2(splits))

        n_acc = bsz * h_q * splits * d
        n_ml = bsz * h_q * splits
        ws = torch.empty(n_acc + 2 * n_ml, dtype=torch.float32, device=q.device)
        acc_ws = ws[:n_acc]
        m_ws = ws[n_acc:n_acc + n_ml]
        l_ws = ws[n_acc + n_ml:]

        out = torch.empty((bsz, h_q * d), dtype=orig_dtype, device=q.device)

        _decode_partial[(groups_ctas * splits,)](
            q, k_cache, v_cache, cache_seqlens,
            acc_ws, m_ws, l_ws,
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            cache_seqlens.stride(0),
            h_q, h_kv, d,
            EPS=float(self.rms_eps),
            SCALE=float(self.extra_query_scale) / math.sqrt(d),
            WINDOW=int(self.window_size),
            GROUPS=groups,
            BH=BH, BD=BD, BN=BN, SPLITS=splits,
            num_warps=4,
            num_stages=1,
        )

        _decode_combine[(bsz * h_q,)](
            acc_ws, m_ws, l_ws, attn_gate, out,
            attn_gate.stride(0), attn_gate.stride(1), h_q * d,
            h_q, d,
            BD=BD, SPLITS=splits, BLOCK_S=BLOCK_S,
            num_warps=2,
        )
        return out
