import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gdn_chunk_fwd(
    Q, Kt, V, Hs, G, O,
    T, Hv, HQ, scale,
    sq_b, sq_t, sq_h, sq_k,
    sk_b, sk_t, sk_h, sk_k,
    sv_b, sv_t, sv_h, sv_v,
    sh_b, sh_c, sh_h, sh_k, sh_d,
    sg_b, sg_t, sg_h,
    so_b, so_t, so_h, so_d,
    D,
    CS: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr, HPQ: tl.constexpr, BM: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    c = tl.program_id(1)
    dv = tl.program_id(2)

    b = pid_bh // Hv
    h = pid_bh % Hv
    qh = h // HPQ
    qh = tl.minimum(qh, HQ - 1)

    kk = tl.arange(0, BK)
    vv = dv * BV + tl.arange(0, BV)
    vmask = vv < D
    ii = tl.arange(0, CS)

    rows = c * CS + tl.arange(0, CS)
    rmask = rows < T
    kt = tl.load(Kt + b * sk_b + rows[:, None] * sk_t + qh * sk_h + kk[None, :] * sk_k,
                 mask=rmask[:, None], other=0.0)
    vt = tl.load(V + b * sv_b + rows[:, None] * sv_t + h * sv_h + vv[None, :] * sv_v,
                 mask=rmask[:, None] & vmask[None, :], other=0.0)
    gj = tl.load(G + b * sg_b + rows * sg_t + h * sg_h, mask=rmask, other=0.0)
    hs = tl.load(Hs + b * sh_b + c * sh_c + h * sh_h + kk[:, None] * sh_k + vv[None, :] * sh_d,
                 mask=vmask[None, :], other=0.0)

    for mh in tl.static_range(0, CS, BM):
        rh = c * CS + mh + tl.arange(0, BM)
        rm = rh < T
        qm = tl.load(Q + b * sq_b + rh[:, None] * sq_t + qh * sq_h + kk[None, :] * sq_k,
                     mask=rm[:, None], other=0.0)
        gi = tl.load(G + b * sg_b + rh * sg_t + h * sg_h, mask=rm, other=0.0)

        attn = tl.dot(qm, tl.trans(kt))
        diff = gi[:, None] - gj[None, :]
        cm = (mh + tl.arange(0, BM))[:, None] >= ii[None, :]
        attn = tl.where(cm & (diff <= 0), attn * tl.exp(tl.minimum(diff, 0.0)), 0.0)

        part = tl.dot(attn.to(vt.dtype), vt)
        st = tl.dot(qm, hs)
        outv = (st * tl.exp(gi)[:, None] + part) * scale
        tl.store(O + b * so_b + rh[:, None] * so_t + h * so_h + vv[None, :] * so_d,
                 outv.to(O.dtype.element_ty), mask=rm[:, None] & vmask[None, :])

class Model(nn.Module):

    def __init__(self, chunk_size: int=64, scale: float | None=None) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.scale = scale

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        (batch, tokens, num_q_heads, key_dim) = q.shape
        (num_heads, value_dim) = (v.shape[2], v.shape[3])
        cs = self.chunk_size
        scale = self.scale if self.scale is not None else key_dim ** (-0.5)
        num_chunks = triton.cdiv(tokens, cs)
        heads_per_q = max(num_heads // num_q_heads, 1)
        out = torch.empty((batch, tokens, num_heads, value_dim), dtype=v.dtype, device=q.device)
        BV = 64
        grid = (batch * num_heads, num_chunks, triton.cdiv(value_dim, BV))
        _gdn_chunk_fwd[grid](
            q, k, v, h, g, out,
            tokens, num_heads, num_q_heads, scale,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            value_dim,
            CS=cs, BK=key_dim, BV=BV, HPQ=heads_per_q, BM=32,
            num_warps=4, num_stages=1,
        )
        return out
