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
    q_sb, q_st, q_sh,
    k_sb, k_st, k_sh,
    v_sb, v_st, v_sh,
    h_sb, h_sc, h_sh, h_sk,
    g_sb, g_st,
    o_sb, o_st, o_sh,
    Q_SD: tl.constexpr, K_SD: tl.constexpr, V_SD: tl.constexpr,
    H_SV: tl.constexpr, G_SH: tl.constexpr, O_SV: tl.constexpr,
    scale,
    CS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    MB: tl.constexpr,
    VB: tl.constexpr,
    HQ: tl.constexpr,
    HV: tl.constexpr,
    HPQ: tl.constexpr,
):
    pid = tl.program_id(0)
    vb = pid % VB
    tmp = pid // VB
    mb = tmp % MB
    tmp = tmp // MB
    hd = tmp % HV
    tmp = tmp // HV
    c = tmp % NC
    b = tmp // NC
    hq = tl.minimum(hd // HPQ, HQ - 1)

    loc_m = mb * BM + tl.arange(0, BM)
    offs_m = c * CS + loc_m
    loc_k = tl.arange(0, BN)
    offs_n = c * CS + loc_k
    offs_d = tl.arange(0, BK)
    offs_v = vb * BV + tl.arange(0, BV)

    m_mask = (loc_m < CS) & (offs_m < T)
    n_mask = (loc_k < CS) & (offs_n < T)
    d_mask = offs_d < K_DIM
    v_mask = offs_v < V_DIM

    q_ptrs = q_ptr + b * q_sb + offs_m[:, None] * q_st + hq * q_sh + offs_d[None, :] * Q_SD
    q = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)
    k_ptrs = k_ptr + b * k_sb + offs_n[:, None] * k_st + hq * k_sh + offs_d[None, :] * K_SD
    kk = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
    gq_ptrs = g_ptr + b * g_sb + offs_m * g_st + hd * G_SH
    gq = tl.load(gq_ptrs, mask=m_mask, other=0.0)
    gk_ptrs = g_ptr + b * g_sb + offs_n * g_st + hd * G_SH
    gk = tl.load(gk_ptrs, mask=n_mask, other=0.0)
    v_ptrs = v_ptr + b * v_sb + offs_n[:, None] * v_st + hd * v_sh + offs_v[None, :] * V_SD
    vv = tl.load(v_ptrs, mask=n_mask[:, None] & v_mask[None, :], other=0.0)
    h_ptrs = h_ptr + b * h_sb + c * h_sc + hd * h_sh + offs_d[:, None] * h_sk + offs_v[None, :] * H_SV
    hh = tl.load(h_ptrs, mask=d_mask[:, None] & v_mask[None, :], other=0.0)

    exp_gq = tl.exp(gq)
    qh = tl.dot(q, hh)
    qh = qh * exp_gq[:, None]

    attn = tl.dot(q, tl.trans(kk))
    g_diff = gq[:, None] - gk[None, :]
    causal = loc_m[:, None] >= loc_k[None, :]
    decay = tl.where((g_diff <= 0.0) & causal, tl.exp(tl.minimum(g_diff, 0.0)), 0.0)
    attn_bf16 = (attn * decay).to(tl.bfloat16)

    o = tl.dot(attn_bf16, vv, acc=qh)
    o = o * scale

    o_ptrs = out_ptr + b * o_sb + offs_m[:, None] * o_st + hd * o_sh + offs_v[None, :] * O_SV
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
        BV = min(64, triton.next_power_of_2(value_dim))
        BM = min(32, triton.next_power_of_2(cs))
        BN = triton.next_power_of_2(cs)
        mb_count = (cs + BM - 1) // BM
        vb_count = (value_dim + BV - 1) // BV
        grid = (batch * num_chunks * num_heads * mb_count * vb_count,)
        _chunk_delta_fwd[grid](
            q, k, v, h, g, out,
            tokens, num_chunks,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3),
            g.stride(0), g.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            q.stride(3), k.stride(3), v.stride(3),
            h.stride(4), g.stride(2), out.stride(3),
            scale,
            CS=cs, BM=BM, BN=BN, BK=BK, BV=BV, K_DIM=key_dim, V_DIM=value_dim,
            MB=mb_count, VB=vb_count,
            HQ=num_q_heads, HV=num_heads, HPQ=heads_per_q,
            num_warps=8, num_stages=1,
        )
        return out
