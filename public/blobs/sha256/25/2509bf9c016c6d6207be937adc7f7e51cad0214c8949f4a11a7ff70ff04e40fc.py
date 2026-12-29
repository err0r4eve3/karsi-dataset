import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cdro_fwd_kernel(
    Q, K, V, H, G, Out,
    stride_qb, stride_qt, stride_qh, stride_qd,
    stride_kb, stride_kt, stride_kh, stride_kd,
    stride_vb, stride_vt, stride_vh, stride_vd,
    stride_hb, stride_hc, stride_hh, stride_hk, stride_hv,
    stride_gb, stride_gt, stride_gh,
    stride_ob, stride_ot, stride_oh, stride_od,
    tokens, num_chunks, num_q_heads, num_v_heads, heads_per_q,
    key_dim, value_dim, chunk_size,
    scale,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    hv = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    hq = hv // heads_per_q.to(tl.int64)
    nqh = num_q_heads.to(tl.int64)
    if hq >= nqh:
        hq = nqh - 1

    t_start = pid_c * chunk_size.to(tl.int64)
    offs_t = tl.arange(0, BLOCK_T)
    offs_v = tl.arange(0, BLOCK_V)
    t_idx = t_start + offs_t.to(tl.int64)
    ov_i64 = offs_v.to(tl.int64)
    mask_t = (t_idx < tokens) & (offs_t < chunk_size)
    mask_v = offs_v < value_dim

    LOG2E: tl.constexpr = 1.4426950408889634

    g_ptrs = G + b * stride_gb + t_idx * stride_gt + hv * stride_gh
    g_blk = tl.load(g_ptrs, mask=mask_t, other=0.0).to(tl.float32)

    q_base = Q + b * stride_qb + hq * stride_qh
    k_base = K + b * stride_kb + hq * stride_kh
    h_base = H + b * stride_hb + pid_c * stride_hc + hv * stride_hh

    # Phase 1: compute o_acc = (Q @ H) * exp2(g * log2e) FIRST so H tiles are freed
    # before allocating a_acc (Q @ K^T) and attn, keeping only ONE 64x128 accumulator live.
    o_acc = tl.zeros((BLOCK_T, BLOCK_V), dtype=tl.float32)
    for k0 in range(0, key_dim, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < key_dim
        ok_i64 = offs_k.to(tl.int64)
        q_ptrs = q_base + t_idx[:, None] * stride_qt + ok_i64[None, :] * stride_qd
        h_ptrs = h_base + ok_i64[:, None] * stride_hk + ov_i64[None, :] * stride_hv
        q_tile = tl.load(q_ptrs, mask=mask_t[:, None] & mask_k[None, :], other=0.0)
        h_tile = tl.load(h_ptrs, mask=mask_k[:, None] & mask_v[None, :], other=0.0)
        o_acc += tl.dot(q_tile, h_tile, out_dtype=tl.float32)

    o_acc = o_acc * tl.math.exp2(g_blk * LOG2E)[:, None]

    # Phase 2: compute A = Q @ K^T, apply exact g_diff<=0 causal mask, accumulate attn @ V in place.
    a_acc = tl.zeros((BLOCK_T, BLOCK_T), dtype=tl.float32)
    for k0 in range(0, key_dim, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < key_dim
        ok_i64 = offs_k.to(tl.int64)
        q_ptrs = q_base + t_idx[:, None] * stride_qt + ok_i64[None, :] * stride_qd
        k_ptrs = k_base + t_idx[:, None] * stride_kt + ok_i64[None, :] * stride_kd
        q_tile = tl.load(q_ptrs, mask=mask_t[:, None] & mask_k[None, :], other=0.0)
        k_tile = tl.load(k_ptrs, mask=mask_t[:, None] & mask_k[None, :], other=0.0)
        a_acc += tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)

    g_diff = g_blk[:, None] - g_blk[None, :]
    valid_pair = (g_diff <= 0.0) & (offs_t[:, None] >= offs_t[None, :])
    safe_gdiff = tl.where(valid_pair, g_diff * LOG2E, 0.0)
    attn = tl.where(valid_pair, a_acc * tl.math.exp2(safe_gdiff), 0.0)

    v_ptrs = V + b * stride_vb + t_idx[:, None] * stride_vt + hv * stride_vh + ov_i64[None, :] * stride_vd
    v_tile = tl.load(v_ptrs, mask=mask_t[:, None] & mask_v[None, :], other=0.0)
    o_acc += tl.dot(attn.to(v_tile.dtype), v_tile, out_dtype=tl.float32)

    o_out = (o_acc * scale).to(v_tile.dtype)
    out_ptrs = Out + b * stride_ob + t_idx[:, None] * stride_ot + hv * stride_oh + ov_i64[None, :] * stride_od
    tl.store(out_ptrs, o_out, mask=mask_t[:, None] & mask_v[None, :])


class Model(nn.Module):
    def __init__(self, chunk_size: int = 64, scale: float | None = None) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.scale = scale

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        h: torch.Tensor,
        g: torch.Tensor,
    ) -> torch.Tensor:
        batch, tokens, num_q_heads, key_dim = q.shape
        num_heads, value_dim = v.shape[2], v.shape[3]
        heads_per_q = max(num_heads // num_q_heads, 1)
        cs = self.chunk_size
        scale = float(self.scale) if self.scale is not None else float(key_dim ** (-0.5))
        num_chunks = math.ceil(tokens / cs)

        out = torch.empty((batch, tokens, num_heads, value_dim), dtype=v.dtype, device=v.device)
        if tokens == 0:
            return out

        BLOCK_T = 64
        BLOCK_K = 64
        BLOCK_V = 128 if value_dim <= 128 else 64
        grid = (num_heads, num_chunks, batch)
        _cdro_fwd_kernel[grid](
            q, k, v, h, g, out,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            tokens, num_chunks, num_q_heads, num_heads, heads_per_q,
            key_dim, value_dim, cs,
            scale,
            BLOCK_T=BLOCK_T,
            BLOCK_K=BLOCK_K,
            BLOCK_V=BLOCK_V,
            num_warps=16,
            num_stages=1,
        )
        return out
