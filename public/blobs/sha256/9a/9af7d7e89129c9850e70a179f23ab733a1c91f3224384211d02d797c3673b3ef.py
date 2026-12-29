import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _swa_decode_fused(
    q_ptr, k_ptr, v_ptr, lens_ptr, gate_ptr, out_ptr, part_ptr, lse_ptr,
    stride_qb, stride_qh,
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    stride_gb,
    stride_pb, stride_ps, stride_ph,
    stride_lb, stride_ls, stride_lh,
    H_kv, G, H_q,
    chunk, q_scale, rms_eps,
    WINDOW: tl.constexpr,
    D: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_g = tl.program_id(2)

    b = pid_bh // H_kv
    hkv = pid_bh - b * H_kv

    g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
    mask_g = g < G
    hq = hkv * G + g

    offs_d = tl.arange(0, D)

    L = tl.load(lens_ptr + b).to(tl.int32)
    start = L - WINDOW
    start = tl.maximum(start, 0)
    s_start = start + pid_s * chunk
    s_end = tl.minimum(L, s_start + chunk)

    b64 = b.to(tl.int64)
    hkv64 = hkv.to(tl.int64)
    hq64 = hq.to(tl.int64)

    # Load + RMSNorm Q, apply extra_query_scale / sqrt(D)
    q_off = b64 * stride_qb + hq64[:, None] * stride_qh + offs_d[None, :]
    q_mask = mask_g[:, None]
    qf = tl.load(q_ptr + q_off, mask=q_mask, other=0.0).to(tl.float32)
    qss = tl.sum(qf * qf, axis=1) / D
    qn = qf * (tl.rsqrt(qss + rms_eps) * q_scale)[:, None]
    q_hi = qn.to(tl.bfloat16)
    q_lo = (qn - q_hi.to(tl.float32)).to(tl.bfloat16)

    m_i = tl.full([BLOCK_G], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_G], tl.float32)
    acc = tl.zeros([BLOCK_G, D], tl.float32)

    for n_off in range(0, chunk, BLOCK_N):
        offs_n = s_start + n_off + tl.arange(0, BLOCK_N)
        mask_n = offs_n < s_end

        k_off = (b64 * stride_kb + offs_n[:, None].to(tl.int64) * stride_ks
                 + hkv64 * stride_kh + offs_d[None, :])
        kf = tl.load(k_ptr + k_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
        kss = tl.sum(kf * kf, axis=1) / D
        kn = kf * tl.rsqrt(kss + rms_eps)[:, None]
        k_hi = kn.to(tl.bfloat16)
        k_lo = (kn - k_hi.to(tl.float32)).to(tl.bfloat16)
        k_hi_t = tl.trans(k_hi)

        # Dual-bf16 residual splitting for high-accuracy QK^T
        s = tl.dot(q_hi, k_hi_t)
        s += tl.dot(q_lo, k_hi_t)
        s += tl.dot(q_hi, tl.trans(k_lo))
        s = tl.where(mask_n[None, :], s, float("-inf"))

        row_max = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, row_max)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2((m_i - m_safe) * LOG2E)
        p = tl.exp2((s - m_safe[:, None]) * LOG2E) * mask_n[None, :].to(tl.float32)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        p_hi = p.to(tl.bfloat16)
        p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)

        v_off = (b64 * stride_vb + offs_n[:, None].to(tl.int64) * stride_vs
                 + hkv64 * stride_vh + offs_d[None, :])
        v_bf = tl.load(v_ptr + v_off, mask=mask_n[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p_hi, v_bf) + tl.dot(p_lo, v_bf)
        m_i = m_new

    if SPLIT == 1:
        inv = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        ctx = acc * inv[:, None]
        g_off = b64 * stride_gb + hq64[:, None] * D + offs_d[None, :]
        gv = tl.load(gate_ptr + g_off, mask=q_mask, other=0.0).to(tl.float32)
        out = (ctx * tl.sigmoid(gv)).to(out_ptr.dtype.element_ty)
        o_off = b64 * (H_q * D) + hq64[:, None] * D + offs_d[None, :]
        tl.store(out_ptr + o_off, out, mask=q_mask)
    else:
        lse = m_i * LOG2E + tl.log2(l_i)
        lse = tl.where(m_i == float("-inf"), float("-inf"), lse)
        inv = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        ctx = acc * inv[:, None]
        p_off = (b64 * stride_pb + pid_s.to(tl.int64) * stride_ps
                 + hq64[:, None] * stride_ph + offs_d[None, :])
        tl.store(part_ptr + p_off, ctx, mask=q_mask)
        l_off = b64 * stride_lb + pid_s.to(tl.int64) * stride_ls + hq64 * stride_lh
        tl.store(lse_ptr + l_off, lse, mask=mask_g)


@triton.jit
def _swa_combine(
    part_ptr, lse_ptr, gate_ptr, out_ptr,
    stride_pb, stride_ps, stride_ph,
    stride_lb, stride_ls, stride_lh,
    stride_gb,
    H_q,
    D: tl.constexpr,
    SPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H_q
    hq = pid - b * H_q
    offs_d = tl.arange(0, D)
    s_idx = tl.arange(0, SPLIT)

    b64 = b.to(tl.int64)
    hq64 = hq.to(tl.int64)

    lse = tl.load(lse_ptr + b64 * stride_lb + s_idx.to(tl.int64) * stride_ls
                  + hq64 * stride_lh)
    lse_max = tl.max(lse, axis=0)
    lse_safe = tl.where(lse_max == float("-inf"), 0.0, lse_max)
    w = tl.exp2(lse - lse_safe)
    wsum = tl.sum(w, axis=0)
    inv_w = tl.where(wsum > 0.0, 1.0 / wsum, 0.0)

    p_ptrs = (part_ptr + b64 * stride_pb
              + s_idx.to(tl.int64)[:, None] * stride_ps
              + hq64 * stride_ph + offs_d[None, :])
    valid = (lse > float("-inf"))[:, None]
    part = tl.load(p_ptrs, mask=valid, other=0.0)
    ctx = tl.sum(part * w[:, None], axis=0) * inv_w

    g_off = b64 * stride_gb + hq64 * D + offs_d
    gv = tl.load(gate_ptr + g_off).to(tl.float32)
    out = (ctx * tl.sigmoid(gv)).to(out_ptr.dtype.element_ty)
    o_off = (b64 * H_q + hq64) * D + offs_d
    tl.store(out_ptr + o_off, out)


class Model(nn.Module):
    """Fused Triton Muse Glimmer 16:1 GQA sliding-window decode attention
    with weightless QK-RMSNorm, extra_query_scale, and sigmoid output gate.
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

        BLOCK_G = 16
        BLOCK_N = 64
        nq = (groups + BLOCK_G - 1) // BLOCK_G
        nq = max(nq, 1)
        max_w = min(max_s, self.window_size)
        max_tiles = max(1, max_w // BLOCK_N)
        base = bsz * h_kv * nq
        want = (192 + base - 1) // base
        split = 1
        while split < 16 and split < want and split * 2 <= max_tiles:
            split *= 2

        chunk = (max_w + split - 1) // split
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        q_scale = self.extra_query_scale / math.sqrt(float(d))

        out = torch.empty((bsz, h_q * d), device=q.device, dtype=q.dtype)

        if split == 1:
            part = torch.empty((1,), device=q.device, dtype=torch.float32)
            lse = torch.empty((1,), device=q.device, dtype=torch.float32)
        else:
            part = torch.empty((bsz, split, h_q, d), device=q.device, dtype=torch.float32)
            lse = torch.empty((bsz, split, h_q), device=q.device, dtype=torch.float32)

        grid = (bsz * h_kv, split, nq)
        _swa_decode_fused[grid](
            q, k_cache, v_cache, cache_seqlens, attn_gate, out, part, lse,
            q.stride(0), q.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            attn_gate.stride(0),
            part.stride(0), part.stride(1), part.stride(2) if split > 1 else 1,
            lse.stride(0), lse.stride(1) if split > 1 else 1, lse.stride(2) if split > 1 else 1,
            h_kv, groups, h_q,
            chunk, q_scale, self.rms_eps,
            WINDOW=self.window_size,
            D=d,
            BLOCK_G=BLOCK_G,
            BLOCK_N=BLOCK_N,
            SPLIT=split,
            num_warps=4,
        )

        if split > 1:
            _swa_combine[(bsz * h_q,)](
                part, lse, attn_gate, out,
                part.stride(0), part.stride(1), part.stride(2),
                lse.stride(0), lse.stride(1), lse.stride(2),
                attn_gate.stride(0),
                h_q,
                D=d,
                SPLIT=split,
                num_warps=4,
            )

        return out
