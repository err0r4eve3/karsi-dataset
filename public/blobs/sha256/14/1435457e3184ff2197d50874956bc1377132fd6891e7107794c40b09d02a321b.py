import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _chunk_delta_fwd(
    q_ptr, k_ptr, v_ptr, h_ptr, g_ptr, out_ptr,
    T, NC,
    q_sb, q_st, q_sh, q_sd,
    k_sb, k_st, k_sh, k_sd,
    v_sb, v_st, v_sh, v_sd,
    h_sb, h_sc, h_sh, h_sk, h_sv,
    g_sb, g_st, g_sh,
    o_sb, o_st, o_sh, o_sv,
    scale,
    CS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    HQ: tl.constexpr,
    HV: tl.constexpr,
    HPQ: tl.constexpr,
    FULL_KV: tl.constexpr,
):
    pid = tl.program_id(0)
    hd = pid % HV
    tmp = pid // HV
    c = tmp % NC
    b = tmp // NC
    hq = tl.minimum(hd // HPQ, HQ - 1)

    loc = tl.arange(0, BM)
    offs_m = c * CS + loc
    offs_k = tl.arange(0, BK)
    offs_v = tl.arange(0, BV)
    m_mask = (loc < CS) & (offs_m < T)
    k_mask = offs_k < K_DIM
    v_mask = offs_v < V_DIM

    q_ptrs = q_ptr + b * q_sb + offs_m[:, None] * q_st + hq * q_sh + offs_k[None, :] * q_sd
    if FULL_KV:
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
    else:
        q = tl.load(q_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
    k_ptrs = k_ptr + b * k_sb + offs_m[:, None] * k_st + hq * k_sh + offs_k[None, :] * k_sd
    if FULL_KV:
        kk = tl.load(k_ptrs, mask=m_mask[:, None], other=0.0)
    else:
        kk = tl.load(k_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
    g_ptrs = g_ptr + b * g_sb + offs_m * g_st + hd * g_sh
    g = tl.load(g_ptrs, mask=m_mask, other=0.0)
    v_ptrs = v_ptr + b * v_sb + offs_m[:, None] * v_st + hd * v_sh + offs_v[None, :] * v_sd
    if FULL_KV:
        vv = tl.load(v_ptrs, mask=m_mask[:, None], other=0.0)
    else:
        vv = tl.load(v_ptrs, mask=m_mask[:, None] & v_mask[None, :], other=0.0)
    h_ptrs = h_ptr + b * h_sb + c * h_sc + hd * h_sh + offs_k[:, None] * h_sk + offs_v[None, :] * h_sv
    if FULL_KV:
        hh = tl.load(h_ptrs)
    else:
        hh = tl.load(h_ptrs, mask=k_mask[:, None] & v_mask[None, :], other=0.0)

    attn = tl.dot(q, tl.trans(kk))
    g_diff = g[:, None] - g[None, :]
    tril = loc[:, None] >= loc[None, :]
    decay = tl.where((g_diff <= 0.0) & tril, tl.exp(tl.minimum(g_diff, 0.0)), 0.0)
    attn_bf16 = (attn * decay).to(tl.bfloat16)

    exp_g = tl.exp(g)
    qh = tl.dot(q, hh)
    qh = qh * exp_g[:, None]

    o = tl.dot(attn_bf16, vv, acc=qh)
    o = o * scale

    o_ptrs = out_ptr + b * o_sb + offs_m[:, None] * o_st + hd * o_sh + offs_v[None, :] * o_sv
    if FULL_KV:
        tl.store(o_ptrs, o.to(tl.bfloat16), mask=m_mask[:, None])
    else:
        tl.store(o_ptrs, o.to(tl.bfloat16), mask=m_mask[:, None] & v_mask[None, :])

class Model(nn.Module):

    def __init__(self, chunk_size: int=64, scale: float | None=None) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.scale = scale

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        batch, tokens, num_q_heads, key_dim = q.shape
        num_heads, value_dim = v.shape[2], v.shape[3]
        cs = self.chunk_size
        num_chunks = (tokens + cs - 1) // cs
        heads_per_q = max(num_heads // num_q_heads, 1)
        scale = self.scale if self.scale is not None else key_dim ** (-0.5)
        out = torch.empty((batch, tokens, num_heads, value_dim), dtype=v.dtype, device=v.device)
        BK = triton.next_power_of_2(key_dim)
        BV = triton.next_power_of_2(value_dim)
        BM = triton.next_power_of_2(cs)
        full_kv = (BK == key_dim) and (BV == value_dim)
        grid = (batch * num_chunks * num_heads,)
        _chunk_delta_fwd[grid](
            q, k, v, h, g, out,
            tokens, num_chunks,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            scale,
            CS=cs, BM=BM, BK=BK, BV=BV, K_DIM=key_dim, V_DIM=value_dim,
            HQ=num_q_heads, HV=num_heads, HPQ=heads_per_q, FULL_KV=full_kv,
            num_warps=8, num_stages=1,
        )
        return out
