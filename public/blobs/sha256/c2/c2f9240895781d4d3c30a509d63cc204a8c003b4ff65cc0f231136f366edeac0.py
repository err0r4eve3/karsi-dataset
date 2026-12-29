import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _muse_swa_decode_kernel(
    q_ptr, k_ptr, v_ptr, lens_ptr, gate_ptr, out_ptr, acc_ptr, m_ptr, l_ptr,
    h_q, h_kv, G, window_size, q_scale, rms_eps,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_ks, stride_kh, stride_kd,
    stride_vb, stride_vs, stride_vh, stride_vd,
    stride_gb,
    stride_ob, stride_oh, stride_od,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    D: tl.constexpr, NUM_M: tl.constexpr, SPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    split = pid % SPLIT
    tmp = pid // SPLIT
    m_blk = tmp % NUM_M
    tmp = tmp // NUM_M
    kv = tmp % h_kv
    b = tmp // h_kv

    offs_d = tl.arange(0, D)
    offs_m = tl.arange(0, BLOCK_M)
    row_local = m_blk * BLOCK_M + offs_m
    row_mask = row_local < G
    rows = kv * G + row_local

    L = tl.load(lens_ptr + b)
    win_start = tl.maximum(0, L - window_size)
    valid_len = L - win_start
    total_blks = (valid_len + BLOCK_N - 1) // BLOCK_N
    blks_per_split = (total_blks + SPLIT - 1) // SPLIT
    blk_start = split * blks_per_split
    blk_end = tl.minimum(total_blks, blk_start + blks_per_split)

    q_ptrs = q_ptr + b * stride_qb + rows[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q_tile = tl.load(q_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    q_rstd = tl.rsqrt(tl.sum(q_tile * q_tile, axis=1) / D + rms_eps)
    qn = (q_tile * q_rstd[:, None] * q_scale).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    offs_n0 = tl.arange(0, BLOCK_N)
    for blk in range(blk_start, blk_end):
        t0 = win_start + blk * BLOCK_N
        offs_n = t0 + offs_n0
        kv_mask = offs_n < L

        k_ptrs = k_ptr + b * stride_kb + offs_n[:, None] * stride_ks \
            + kv * stride_kh + offs_d[None, :] * stride_kd
        k_tile = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)
        k_rstd = tl.rsqrt(tl.sum(k_tile * k_tile, axis=1) / D + rms_eps)
        kn = (k_tile * k_rstd[:, None]).to(tl.bfloat16)

        s = tl.dot(qn, tl.trans(kn))
        s = tl.where(kv_mask[None, :], s, float("-inf"))

        row_max = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, row_max)
        alpha = tl.math.exp2((m_i - m_new) * 1.4426950408889634)
        p = tl.math.exp2((s - m_new[:, None]) * 1.4426950408889634)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = v_ptr + b * stride_vb + offs_n[:, None] * stride_vs \
            + kv * stride_vh + offs_d[None, :] * stride_vd
        v_tile = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), v_tile, acc)
        m_i = m_new

    if SPLIT > 1:
        tl.store(acc_ptr + pid * (BLOCK_M * D) + offs_m[:, None] * D + offs_d[None, :], acc)
        tl.store(m_ptr + pid * BLOCK_M + offs_m, m_i)
        tl.store(l_ptr + pid * BLOCK_M + offs_m, l_i)
    else:
        ctx = acc / l_i[:, None]
        g_ptrs = gate_ptr + b * stride_gb + rows[:, None] * D + offs_d[None, :]
        g = tl.load(g_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)
        ctx = ctx / (1.0 + tl.math.exp(-g))
        o_ptrs = out_ptr + b * stride_ob + rows[:, None] * stride_oh \
            + offs_d[None, :] * stride_od
        tl.store(o_ptrs, ctx.to(tl.bfloat16), mask=row_mask[:, None])


@triton.jit
def _muse_swa_combine_kernel(
    acc_ptr, m_ptr, l_ptr, gate_ptr, out_ptr,
    h_q, h_kv, G,
    stride_gb, stride_ob, stride_oh, stride_od,
    D: tl.constexpr, BLOCK_M: tl.constexpr, NUM_M: tl.constexpr,
    SPLIT: tl.constexpr, BLOCK_D: tl.constexpr, D_TILES: tl.constexpr,
):
    pid = tl.program_id(0)
    d_tile = pid % D_TILES
    tmp = pid // D_TILES
    h = tmp % h_q
    b = tmp // h_q

    kv = h // G
    local = h % G
    m_blk = local // BLOCK_M
    row = local % BLOCK_M
    base = ((b * h_kv + kv) * NUM_M + m_blk) * SPLIT

    offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    offs_s = tl.arange(0, SPLIT)

    m_all = tl.load(m_ptr + (base + offs_s) * BLOCK_M + row)
    l_all = tl.load(l_ptr + (base + offs_s) * BLOCK_M + row)
    acc_tile = tl.load(
        acc_ptr + (base + offs_s[:, None]) * (BLOCK_M * D) + row * D + offs_d[None, :],
        mask=d_mask[None, :], other=0.0,
    )

    M = tl.max(m_all, axis=0)
    w = tl.math.exp2((m_all - M) * 1.4426950408889634)
    l_tot = tl.sum(w * l_all, axis=0)
    acc_tot = tl.sum(w[:, None] * acc_tile, axis=0)
    ctx = acc_tot / l_tot

    g = tl.load(gate_ptr + b * stride_gb + h * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    ctx = ctx / (1.0 + tl.math.exp(-g))
    tl.store(
        out_ptr + b * stride_ob + h * stride_oh + offs_d * stride_od,
        ctx.to(tl.bfloat16), mask=d_mask,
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
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_seqlens: torch.Tensor,
        attn_gate: torch.Tensor,
    ) -> torch.Tensor:
        bsz, h_q, d = q.shape
        _, max_s, h_kv, _ = k_cache.shape
        groups = h_q // h_kv

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_D = 64
        NUM_M = (groups + BLOCK_M - 1) // BLOCK_M
        D_TILES = (d + BLOCK_D - 1) // BLOCK_D

        base_ctas = bsz * h_kv * NUM_M
        max_blks = max(1, (int(self.window_size) + BLOCK_N - 1) // BLOCK_N)
        need = (128 + base_ctas - 1) // base_ctas
        split = 1
        while split < need and split * 2 <= max_blks:
            split *= 2

        q_scale = float(self.extra_query_scale) / math.sqrt(float(d))
        rms_eps = float(self.rms_eps)
        window_size = int(self.window_size)

        out = torch.empty((bsz, h_q, d), device=q.device, dtype=q.dtype)

        if split > 1:
            total = base_ctas * split
            acc = torch.empty((total, BLOCK_M, d), device=q.device, dtype=torch.float32)
            m_buf = torch.empty((total, BLOCK_M), device=q.device, dtype=torch.float32)
            l_buf = torch.empty((total, BLOCK_M), device=q.device, dtype=torch.float32)
        else:
            acc = out
            m_buf = out
            l_buf = out
            total = base_ctas

        _muse_swa_decode_kernel[(total,)](
            q, k_cache, v_cache, cache_seqlens, attn_gate, out, acc, m_buf, l_buf,
            h_q, h_kv, groups, window_size, q_scale, rms_eps,
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            attn_gate.stride(0),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, D=d, NUM_M=NUM_M, SPLIT=split,
            num_warps=4, num_stages=2,
        )

        if split > 1:
            _muse_swa_combine_kernel[(bsz * h_q * D_TILES,)](
                acc, m_buf, l_buf, attn_gate, out,
                h_q, h_kv, groups,
                attn_gate.stride(0), out.stride(0), out.stride(1), out.stride(2),
                D=d, BLOCK_M=BLOCK_M, NUM_M=NUM_M, SPLIT=split,
                BLOCK_D=BLOCK_D, D_TILES=D_TILES,
                num_warps=4, num_stages=2,
            )

        return out
