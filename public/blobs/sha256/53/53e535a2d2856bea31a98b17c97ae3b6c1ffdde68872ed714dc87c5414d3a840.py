import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glm_chunked_kernel(
    Q, K, V, Hs, G, O,
    T, scale, num_q_heads,
    qsb, qst, qsh, qsd,
    ksb, kst, ksh, ksd,
    vsb, vst, vsh, vsd,
    hsb, hsc, hsh, hsk, hsv,
    gsb, gst, gsh,
    osb, ost, osh, osd,
    HPQ: tl.constexpr,
    CS: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BD: tl.constexpr,
):
    c = tl.program_id(0)
    hd = tl.program_id(1)
    b = tl.program_id(2)
    qh = tl.minimum(hd // HPQ, num_q_heads - 1)

    offs_m = tl.arange(0, CS)
    offs_v = tl.arange(0, DV)
    tok = c * CS + offs_m
    mask_m = tok < T

    q_base = Q + b * qsb + qh * qsh
    k_base = K + b * ksb + qh * ksh
    v_base = V + b * vsb + hd * vsh
    h_base = Hs + b * hsb + c * hsc + hd * hsh

    o_state = tl.zeros((CS, DV), dtype=tl.float32)
    attn = tl.zeros((CS, CS), dtype=tl.float32)
    for i in range(0, tl.cdiv(DK, BD)):
        kk = i * BD + tl.arange(0, BD)
        kmask = kk < DK
        q_part = tl.load(
            q_base + tok[:, None] * qst + kk[None, :] * qsd,
            mask=mask_m[:, None] & kmask[None, :], other=0.0)
        h_part = tl.load(
            h_base + kk[:, None] * hsk + offs_v[None, :] * hsv,
            mask=kmask[:, None], other=0.0)
        o_state += tl.dot(q_part, h_part)
        kt_part = tl.load(
            k_base + tok[None, :] * kst + kk[:, None] * ksd,
            mask=mask_m[None, :] & kmask[:, None], other=0.0)
        attn += tl.dot(q_part, kt_part)

    gi = tl.load(G + b * gsb + tok * gst + hd * gsh, mask=mask_m, other=0.0)
    gdiff = gi[:, None] - gi[None, :]
    decay = tl.exp(tl.where(gdiff <= 0.0, gdiff, float('-inf')))
    attn = tl.where(offs_m[:, None] >= offs_m[None, :], attn * decay, 0.0)

    v_tile = tl.load(
        v_base + tok[:, None] * vst + offs_v[None, :] * vsd,
        mask=mask_m[:, None], other=0.0)
    out = tl.dot(attn.to(v_tile.dtype), v_tile)
    res = (o_state * tl.exp(gi)[:, None] + out) * scale

    tl.store(
        O + b * osb + tok[:, None] * ost + hd * osh + offs_v[None, :] * osd,
        res.to(O.dtype.element_ty), mask=mask_m[:, None])


class Model(nn.Module):

    def __init__(self, chunk_size: int = 64, scale: float | None = None) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.scale = scale

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        (batch, tokens, num_q_heads, key_dim) = q.shape
        (num_heads, value_dim) = (v.shape[2], v.shape[3])
        cs = self.chunk_size
        hpq = max(num_heads // num_q_heads, 1)
        scale = self.scale if self.scale is not None else key_dim ** (-0.5)
        num_chunks = (tokens + cs - 1) // cs
        out = torch.empty((batch, tokens, num_heads, value_dim), dtype=v.dtype, device=q.device)
        _glm_chunked_kernel[(num_chunks, num_heads, batch)](
            q, k, v, h, g, out,
            tokens, scale, num_q_heads,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            HPQ=hpq, CS=cs, DK=key_dim, DV=value_dim, BD=64,
            num_warps=8, num_stages=2)
        return out
