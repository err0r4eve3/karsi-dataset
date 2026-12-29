import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _muse_gqa_decode_split_kernel(
    q_ptr, k_ptr, v_ptr, seqlens_ptr,
    part_acc_ptr, part_m_ptr, part_l_ptr,
    stride_qb, stride_qh,
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    B, H_q, H_kv, S, splits, groups,
    WINDOW: tl.constexpr,
    EPS: tl.constexpr,
    QSCALE_LOG2E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    pid_g = tl.program_id(0)
    s = tl.program_id(1)
    b = pid_g // H_kv
    hkv = pid_g % H_kv
    head_base = hkv * groups

    L = tl.load(seqlens_ptr + b).to(tl.int32)
    start = tl.maximum(L - WINDOW, 0)
    end = L
    valid_len = end - start
    n_tiles = (valid_len + BLOCK_N - 1) // BLOCK_N

    if s < n_tiles:
        offs_d = tl.arange(0, D)
        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < groups
        q_heads = head_base + offs_m

        q_ptrs = q_ptr + b * stride_qb + q_heads[:, None] * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        q32 = q.to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q32 * q32, axis=1) / D + EPS) * QSCALE_LOG2E
        q_inv = tl.where(mask_m, q_inv, 0.0)

        k_base = k_ptr + b * stride_kb + hkv * stride_kh
        v_base = v_ptr + b * stride_vb + hkv * stride_vh

        m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)

        n_local = (n_tiles - s + splits - 1) // splits
        t_base = start + s * BLOCK_N
        t_step = splits * BLOCK_N
        for i in range(n_local):
            t0 = t_base + i * t_step
            offs_n = t0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end
            k_ptrs = k_base + offs_n[:, None] * stride_ks + offs_d[None, :]
            v_ptrs = v_base + offs_n[:, None] * stride_vs + offs_d[None, :]
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            k32 = k.to(tl.float32)
            inv_k = tl.rsqrt(tl.sum(k32 * k32, axis=1) / D + EPS)

            sc = tl.dot(q, tl.trans(k))
            sc = sc * (q_inv[:, None] * inv_k[None, :])
            sc = tl.where(mask_n[None, :], sc, -1.0e30)

            m_new = tl.maximum(m_i, tl.max(sc, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(sc - m_new[:, None])
            p_bf = p.to(tl.bfloat16)

            l_i = l_i * alpha + tl.sum(p_bf.to(tl.float32), axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_bf, v)
            m_i = m_new

        idx_m = (b * H_q + q_heads) * splits + s
        tl.store(part_m_ptr + idx_m, m_i, mask=mask_m)
        tl.store(part_l_ptr + idx_m, l_i, mask=mask_m)
        acc_ptrs = part_acc_ptr + idx_m[:, None] * D + offs_d[None, :]
        tl.store(acc_ptrs, acc, mask=mask_m[:, None])


@triton.jit
def _muse_gqa_decode_reduce_kernel(
    part_acc_ptr, part_m_ptr, part_l_ptr,
    gate_ptr, out_ptr, seqlens_ptr,
    H_q, splits,
    stride_gb, stride_ob,
    WINDOW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H_q
    hq = pid % H_q

    L = tl.load(seqlens_ptr + b).to(tl.int32)
    start = tl.maximum(L - WINDOW, 0)
    valid_len = L - start
    n_tiles = (valid_len + BLOCK_N - 1) // BLOCK_N
    n_active = tl.minimum(n_tiles, splits)

    offs_d = tl.arange(0, D)
    base = (b * H_q + hq) * splits
    m_run = tl.full([1], -1.0e30, tl.float32)
    l_run = tl.zeros([1], tl.float32)
    acc = tl.zeros([D], tl.float32)

    for s in range(n_active):
        idx = base + s
        m_s = tl.load(part_m_ptr + idx)
        l_s = tl.load(part_l_ptr + idx)
        a_s = tl.load(part_acc_ptr + idx * D + offs_d)
        m_new = tl.maximum(m_run, m_s)
        w_run = tl.exp2(m_run - m_new)
        w_s = tl.exp2(m_s - m_new)
        acc = acc * w_run + a_s * w_s
        l_run = l_run * w_run + l_s * w_s
        m_run = m_new

    inv_l = tl.where(l_run > 0.0, 1.0 / l_run, 0.0)
    ctx = acc * inv_l
    g = tl.load(gate_ptr + b * stride_gb + hq * D + offs_d).to(tl.float32)
    out = ctx * tl.sigmoid(g)
    tl.store(out_ptr + b * stride_ob + hq * D + offs_d, out.to(tl.bfloat16))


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
        W = int(self.window_size)
        eps = float(self.rms_eps)
        qscale_log2e = float(self.extra_query_scale) * 1.4426950408889634 / math.sqrt(d)

        BLOCK_M = max(16, triton.next_power_of_2(groups))
        BLOCK_N = 32

        base = bsz * h_kv
        max_tiles = (min(max_s, W) + BLOCK_N - 1) // BLOCK_N
        splits = max(1, (96 + base - 1) // base)
        splits = int(min(splits, max_tiles))

        device = q.device
        part_acc = torch.empty((bsz, h_q, splits, d), device=device, dtype=torch.float32)
        part_m = torch.empty((bsz, h_q, splits), device=device, dtype=torch.float32)
        part_l = torch.empty((bsz, h_q, splits), device=device, dtype=torch.float32)
        out = torch.empty((bsz, h_q * d), device=device, dtype=q.dtype)

        grid1 = (base, splits)
        _muse_gqa_decode_split_kernel[grid1](
            q, k_cache, v_cache, cache_seqlens,
            part_acc, part_m, part_l,
            q.stride(0), q.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            bsz, h_q, h_kv, max_s, splits, groups,
            WINDOW=W, EPS=eps, QSCALE_LOG2E=qscale_log2e,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, D=d,
            num_warps=4, num_stages=2,
        )
        grid2 = (bsz * h_q,)
        _muse_gqa_decode_reduce_kernel[grid2](
            part_acc, part_m, part_l, attn_gate, out, cache_seqlens,
            h_q, splits,
            attn_gate.stride(0), out.stride(0),
            WINDOW=W, BLOCK_N=BLOCK_N, D=d,
            num_warps=1, num_stages=1,
        )
        return out
