import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _chunk_gated_attn_kernel(
    q_ptr, k_ptr, v_ptr, h_ptr, g_ptr, o_ptr,
    T, BH, scale,
    CS: tl.constexpr, HQ: tl.constexpr, HV: tl.constexpr, HEADS_PER_Q: tl.constexpr,
    K, V,
    qs_b, qs_t, qs_h, qs_k,
    ks_b, ks_t, ks_h, ks_k,
    vs_b, vs_t, vs_h, vs_v,
    hs_b, hs_c, hs_h, hs_k, hs_v,
    gs_b, gs_t, gs_h,
    os_b, os_t, os_h, os_v,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
    NUM_V_BLOCKS: tl.constexpr,
):
    pid = tl.program_id(0)
    vb = pid % NUM_V_BLOCKS
    pid = pid // NUM_V_BLOCKS
    bh = pid % BH
    c = pid // BH
    b = bh // HV
    hv = bh % HV
    qh = tl.minimum(hv // HEADS_PER_Q, HQ - 1)

    q_base = q_ptr + b * qs_b + qh * qs_h
    k_base = k_ptr + b * ks_b + qh * ks_h
    v_base = v_ptr + b * vs_b + hv * vs_h
    h_base = h_ptr + b * hs_b + c * hs_c + hv * hs_h
    g_base = g_ptr + b * gs_b + hv * gs_h
    o_base = o_ptr + b * os_b + hv * os_h

    off_m = tl.arange(0, BLOCK_M)
    t_rows = c * CS + off_m
    row_mask = (off_m < CS) & (t_rows < T)

    off_v = vb * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = off_v < V

    g_rows = tl.load(g_base + t_rows * gs_t, mask=row_mask, other=0.0)

    off_k0 = tl.arange(0, BLOCK_K)
    attn = tl.zeros([BLOCK_M, BLOCK_M], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        off_k = k0 + off_k0
        k_mask = off_k < K
        q_tile = tl.load(
            q_base + t_rows[:, None] * qs_t + off_k[None, :] * qs_k,
            mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        k_tile = tl.load(
            k_base + t_rows[:, None] * ks_t + off_k[None, :] * ks_k,
            mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        attn += tl.dot(q_tile, tl.trans(k_tile))

    g_diff = g_rows[:, None] - g_rows[None, :]
    causal = off_m[:, None] >= off_m[None, :]
    valid = row_mask[:, None] & row_mask[None, :]
    keep = causal & valid & (g_diff <= 0.0)
    gd = tl.where(keep, g_diff, 0.0)
    attn = tl.where(keep, attn * tl.exp2(gd * 1.4426950408889634), 0.0)
    attn_b = attn.to(tl.bfloat16)

    acc = tl.zeros([BLOCK_M, BLOCK_V], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        off_k = k0 + off_k0
        k_mask = off_k < K
        q_tile = tl.load(
            q_base + t_rows[:, None] * qs_t + off_k[None, :] * qs_k,
            mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        h_tile = tl.load(
            h_base + off_k[:, None] * hs_k + off_v[None, :] * hs_v,
            mask=k_mask[:, None] & v_mask[None, :], other=0.0)
        acc += tl.dot(q_tile, h_tile)

    exp_g = tl.exp2(g_rows * 1.4426950408889634)
    acc = acc * exp_g[:, None]
    v_tile = tl.load(
        v_base + t_rows[:, None] * vs_t + off_v[None, :] * vs_v,
        mask=row_mask[:, None] & v_mask[None, :], other=0.0)
    acc += tl.dot(attn_b, v_tile)
    acc = acc * scale

    tl.store(
        o_base + t_rows[:, None] * os_t + off_v[None, :] * os_v,
        acc.to(tl.bfloat16),
        mask=row_mask[:, None] & v_mask[None, :])


class Model(nn.Module):

    def __init__(self, chunk_size: int = 64, scale: float | None = None) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.scale = scale

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        batch, tokens, num_q_heads, key_dim = q.shape
        num_heads = v.shape[2]
        value_dim = v.shape[3]
        cs = self.chunk_size
        num_chunks = int(math.ceil(tokens / cs))
        scale = float(self.scale if self.scale is not None else key_dim ** (-0.5))
        heads_per_q = max(num_heads // num_q_heads, 1)
        out = torch.empty((batch, tokens, num_heads, value_dim), dtype=v.dtype, device=v.device)
        block_m = triton.next_power_of_2(max(cs, 16))
        block_k = min(triton.next_power_of_2(key_dim), 64)
        block_v = max(16, min(triton.next_power_of_2(value_dim), 128))
        num_vb = triton.cdiv(value_dim, block_v)
        grid = (batch * num_heads * num_chunks * num_vb,)
        _chunk_gated_attn_kernel[grid](
            q, k, v, h, g, out,
            tokens, batch * num_heads, scale,
            cs, num_q_heads, num_heads, heads_per_q,
            key_dim, value_dim,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BLOCK_M=block_m, BLOCK_K=block_k, BLOCK_V=block_v,
            NUM_V_BLOCKS=num_vb,
            num_warps=4, num_stages=1,
        )
        return out
