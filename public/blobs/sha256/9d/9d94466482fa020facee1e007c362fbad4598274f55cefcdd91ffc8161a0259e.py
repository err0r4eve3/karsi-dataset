import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _chunk_delta_out_v1_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    h_ptr,
    g_ptr,
    out_ptr,
    T,
    num_q_heads,
    heads_per_q,
    scale,
    sq_b, sq_t, sq_h,
    sk_b, sk_t, sk_h,
    sv_b, sv_t, sv_h,
    sh_b, sh_c, sh_h, sh_k,
    sg_b, sg_t, sg_h,
    so_b, so_t, so_h,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_c = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    sg_h_count = so_t // so_h
    b_idx = pid_bh // sg_h_count
    hv_idx = pid_bh % sg_h_count
    hq_idx = hv_idx // heads_per_q
    hq_idx = tl.minimum(hq_idx, num_q_heads - 1)

    t_start = pid_c * CHUNK_SIZE
    offs_c = tl.arange(0, CHUNK_SIZE)
    t_offs = t_start + offs_c
    t_mask = t_offs < T

    offs_k = tl.arange(0, BLOCK_K)
    offs_v = tl.arange(0, BLOCK_V)

    q_ptrs = q_ptr + b_idx * sq_b + t_offs[:, None] * sq_t + hq_idx * sq_h + offs_k[None, :]
    k_ptrs = k_ptr + b_idx * sk_b + t_offs[:, None] * sk_t + hq_idx * sk_h + offs_k[None, :]
    v_ptrs = v_ptr + b_idx * sv_b + t_offs[:, None] * sv_t + hv_idx * sv_h + offs_v[None, :]
    g_ptrs = g_ptr + b_idx * sg_b + t_offs * sg_t + hv_idx * sg_h

    q_blk = tl.load(q_ptrs, mask=t_mask[:, None], other=0.0)
    k_blk = tl.load(k_ptrs, mask=t_mask[:, None], other=0.0)
    v_blk = tl.load(v_ptrs, mask=t_mask[:, None], other=0.0)
    g_blk = tl.load(g_ptrs, mask=t_mask, other=0.0).to(tl.float32)

    # 1. Intra-chunk Q @ K^T with causal & non-positive g_diff mask
    attn = tl.dot(q_blk, tl.trans(k_blk))
    g_diff = g_blk[:, None] - g_blk[None, :]
    causal_ok = (offs_c[:, None] >= offs_c[None, :]) & (g_diff <= 0.0) & t_mask[:, None] & t_mask[None, :]
    decay = tl.where(causal_ok, tl.exp(g_diff), 0.0)
    attn_masked = (attn * decay).to(v_blk.dtype)

    intra = tl.dot(attn_masked, v_blk)

    # 2. Inter-chunk state Q @ H * exp(g)
    h_ptrs = h_ptr + b_idx * sh_b + pid_c * sh_c + hv_idx * sh_h + offs_k[:, None] * sh_k + offs_v[None, :]
    h_blk = tl.load(h_ptrs)
    inter = tl.dot(q_blk, h_blk) * tl.exp(g_blk)[:, None]

    out_blk = ((inter + intra) * scale).to(v_blk.dtype)
    out_ptrs = out_ptr + b_idx * so_b + t_offs[:, None] * so_t + hv_idx * so_h + offs_v[None, :]
    tl.store(out_ptrs, out_blk, mask=t_mask[:, None])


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
        num_v_heads, value_dim = v.shape[2], v.shape[3]
        heads_per_q = max(num_v_heads // num_q_heads, 1)
        cs = self.chunk_size
        scale = float(self.scale if self.scale is not None else key_dim ** (-0.5))
        num_chunks = (tokens + cs - 1) // cs

        out = torch.empty_like(v)
        grid = (num_chunks, batch * num_v_heads)
        _chunk_delta_out_v1_kernel[grid](
            q, k, v, h, g, out,
            tokens,
            num_q_heads,
            heads_per_q,
            scale,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            CHUNK_SIZE=cs,
            BLOCK_K=key_dim,
            BLOCK_V=value_dim,
            num_warps=4,
            num_stages=2,
        )
        return out
