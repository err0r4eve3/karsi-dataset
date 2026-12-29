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
    EVEN_T: tl.constexpr, EVEN_K: tl.constexpr, EVEN_V: tl.constexpr,
):
    pid = tl.program_id(0)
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
    q_row = t_rows * qs_t
    k_row = t_rows * ks_t
    v_row = t_rows * vs_t
    o_row = t_rows * os_t
    g_row = t_rows * gs_t

    off_k0 = tl.arange(0, BLOCK_K)

    if EVEN_T:
        g_rows = tl.load(g_base + g_row)
    else:
        row_mask = (off_m < CS) & (t_rows < T)
        g_rows = tl.load(g_base + g_row, mask=row_mask, other=0.0)

    attn = tl.zeros([BLOCK_M, BLOCK_M], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        off_k = k0 + off_k0
        qp = q_base + q_row[:, None] + off_k[None, :] * qs_k
        kp = k_base + k_row[:, None] + off_k[None, :] * ks_k
        if EVEN_K:
            if EVEN_T:
                q_tile = tl.load(qp)
                k_tile = tl.load(kp)
            else:
                q_tile = tl.load(qp, mask=row_mask[:, None], other=0.0)
                k_tile = tl.load(kp, mask=row_mask[:, None], other=0.0)
        else:
            k_ok = off_k < K
            if EVEN_T:
                q_tile = tl.load(qp, mask=k_ok[None, :], other=0.0)
                k_tile = tl.load(kp, mask=k_ok[None, :], other=0.0)
            else:
                km = row_mask[:, None] & k_ok[None, :]
                q_tile = tl.load(qp, mask=km, other=0.0)
                k_tile = tl.load(kp, mask=km, other=0.0)
        attn += tl.dot(q_tile, tl.trans(k_tile))

    g_diff = g_rows[:, None] - g_rows[None, :]
    causal = off_m[:, None] >= off_m[None, :]
    if EVEN_T:
        keep = causal & (g_diff <= 0.0)
    else:
        keep = causal & (row_mask[:, None] & row_mask[None, :]) & (g_diff <= 0.0)
    gd = tl.where(keep, g_diff, 0.0)
    attn = tl.where(keep, attn * tl.exp2(gd * 1.4426950408889634), 0.0)
    attn_b = attn.to(tl.bfloat16)

    exp_g = tl.exp2(g_rows * 1.4426950408889634)
    for v0 in range(0, V, BLOCK_V):
        off_v = v0 + tl.arange(0, BLOCK_V)
        acc = tl.zeros([BLOCK_M, BLOCK_V], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            off_k = k0 + off_k0
            qp = q_base + q_row[:, None] + off_k[None, :] * qs_k
            hp = h_base + off_k[:, None] * hs_k + off_v[None, :] * hs_v
            if EVEN_K:
                if EVEN_T:
                    q_tile = tl.load(qp)
                else:
                    q_tile = tl.load(qp, mask=row_mask[:, None], other=0.0)
                if EVEN_V:
                    h_tile = tl.load(hp)
                else:
                    h_tile = tl.load(hp, mask=(off_v < V)[None, :], other=0.0)
            else:
                k_ok = off_k < K
                if EVEN_T:
                    q_tile = tl.load(qp, mask=k_ok[None, :], other=0.0)
                else:
                    q_tile = tl.load(qp, mask=row_mask[:, None] & k_ok[None, :], other=0.0)
                if EVEN_V:
                    h_tile = tl.load(hp, mask=k_ok[:, None], other=0.0)
                else:
                    h_tile = tl.load(hp, mask=k_ok[:, None] & (off_v < V)[None, :], other=0.0)
            acc += tl.dot(q_tile, h_tile)

        acc = acc * exp_g[:, None]

        vp = v_base + v_row[:, None] + off_v[None, :] * vs_v
        if EVEN_V:
            if EVEN_T:
                v_tile = tl.load(vp)
            else:
                v_tile = tl.load(vp, mask=row_mask[:, None], other=0.0)
        else:
            v_ok = off_v < V
            if EVEN_T:
                v_tile = tl.load(vp, mask=v_ok[None, :], other=0.0)
            else:
                v_tile = tl.load(vp, mask=row_mask[:, None] & v_ok[None, :], other=0.0)
        acc += tl.dot(attn_b, v_tile)
        acc = acc * scale

        op = o_base + o_row[:, None] + off_v[None, :] * os_v
        if EVEN_V:
            if EVEN_T:
                tl.store(op, acc.to(tl.bfloat16))
            else:
                tl.store(op, acc.to(tl.bfloat16), mask=row_mask[:, None])
        else:
            o_ok = off_v < V
            if EVEN_T:
                tl.store(op, acc.to(tl.bfloat16), mask=o_ok[None, :])
            else:
                tl.store(op, acc.to(tl.bfloat16), mask=row_mask[:, None] & o_ok[None, :])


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
        use_8w = (batch * num_heads * num_chunks) <= 1024
        block_v = 32 if use_8w else max(16, min(triton.next_power_of_2(value_dim), 64))
        num_vb = triton.cdiv(value_dim, block_v)
        even_t = (cs == block_m) and (tokens % cs == 0)
        even_k = (key_dim % block_k == 0)
        even_v = (value_dim % block_v == 0)
        num_warps = 8 if use_8w else 4
        grid = (batch * num_heads * num_chunks,)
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
            NUM_V_BLOCKS=1,
            EVEN_T=even_t, EVEN_K=even_k, EVEN_V=even_v,
            num_warps=num_warps, num_stages=1,
        )
        return out
