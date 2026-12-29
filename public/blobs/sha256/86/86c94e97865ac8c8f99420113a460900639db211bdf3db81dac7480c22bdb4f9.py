import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _gdn_fwd_kernel(
    Q, K, V, H, G, O,
    scale,
    T, HQ, HV, HPQ, NC, NVB, NG,
    KD: tl.constexpr, VD: tl.constexpr, CS: tl.constexpr,
    BCS: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    sqb, sqt, sqh, sqd,
    skb, skt, skh, skd,
    svb, svt, svh, svd,
    shb, shc, shh, shk, shv,
    sgb, sgt, sgh,
    sob, sot, soh, sod,
):
    pid = tl.program_id(0)
    vb = pid % NVB
    c = (pid // NVB) % NC
    grp = (pid // (NVB * NC)) % NG
    b = pid // (NVB * NC * NG)
    qh = tl.minimum(grp, HQ - 1)

    rows = tl.arange(0, BCS)
    offs_k = tl.arange(0, BK)
    offs_v = vb * BV + tl.arange(0, BV)

    tok = c * CS + rows
    m_row = (rows < CS) & (tok < T)
    m_k = offs_k < KD
    m_v = offs_v < VD

    q_tile = tl.load(
        Q + b * sqb + tok[:, None] * sqt + qh * sqh + offs_k[None, :] * sqd,
        mask=m_row[:, None] & m_k[None, :], other=0.0,
    )
    k_tile = tl.load(
        K + b * skb + tok[None, :] * skt + qh * skh + offs_k[:, None] * skd,
        mask=m_row[None, :] & m_k[:, None], other=0.0,
    )
    attn = tl.dot(q_tile, k_tile)
    causal = (rows[:, None] >= rows[None, :]) & (rows[None, :] < CS)

    for i in range(0, HPQ):
        hd = grp * HPQ + i
        m_hd = hd < HV
        g_vec = tl.load(G + b * sgb + tok * sgt + hd * sgh, mask=m_row & m_hd, other=0.0)
        h_tile = tl.load(
            H + b * shb + c * shc + hd * shh + offs_k[:, None] * shk + offs_v[None, :] * shv,
            mask=m_k[:, None] & m_v[None, :] & m_hd, other=0.0,
        )
        o1 = tl.dot(q_tile, h_tile)
        expg = tl.exp(g_vec)
        o1 = o1 * expg[:, None]
        gd = g_vec[:, None] - g_vec[None, :]
        eff = tl.where(causal & (gd <= 0), gd, float("-inf"))
        a_h = (attn * tl.exp(eff)).to(q_tile.dtype)
        v_tile = tl.load(
            V + b * svb + tok[:, None] * svt + hd * svh + offs_v[None, :] * svd,
            mask=m_row[:, None] & m_v[None, :] & m_hd, other=0.0,
        )
        out = tl.dot(a_h, v_tile, acc=o1) * scale
        tl.store(
            O + b * sob + tok[:, None] * sot + hd * soh + offs_v[None, :] * sod,
            out.to(O.dtype.element_ty),
            mask=m_row[:, None] & m_v[None, :] & m_hd,
        )


class Model(nn.Module):

    def __init__(self, chunk_size: int=64, scale: float | None=None) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.scale = scale

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        (batch, tokens, num_q_heads, _) = q.shape
        num_heads = v.shape[2]
        key_dim = h.shape[3]
        value_dim = h.shape[4]
        heads_per_q = max(num_heads // num_q_heads, 1)
        cs = self.chunk_size
        scale = self.scale if self.scale is not None else key_dim ** (-0.5)
        num_chunks = h.shape[1]
        o = torch.empty((batch, tokens, num_heads, value_dim), dtype=v.dtype, device=v.device)
        if tokens == 0 or num_chunks == 0 or batch == 0:
            return o
        nvb = triton.cdiv(value_dim, min(64, triton.next_power_of_2(value_dim)))
        ngrp = (num_heads + heads_per_q - 1) // heads_per_q
        grid = (batch * ngrp * num_chunks * nvb,)
        _gdn_fwd_kernel[grid](
            q, k, v, h, g, o,
            scale,
            tokens, num_q_heads, num_heads, heads_per_q, num_chunks, nvb, ngrp,
            key_dim, value_dim, cs,
            triton.next_power_of_2(cs),
            triton.next_power_of_2(key_dim),
            min(64, triton.next_power_of_2(value_dim)),
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            num_warps=8,
        )
        return o
