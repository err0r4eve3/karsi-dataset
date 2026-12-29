import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gdn_chunk_kernel(
    q_ptr, k_ptr, v_ptr, h_ptr, g_ptr, o_ptr,
    T, scale,
    sq_b, sq_t, sq_h, sq_d,
    sk_b, sk_t, sk_h, sk_d,
    sv_b, sv_t, sv_h, sv_d,
    sh_b, sh_c, sh_h, sh_k, sh_v,
    sg_b, sg_t, sg_h,
    so_b, so_t, so_h, so_d,
    HQ, HPR, NC, HV,
    CS: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr, BVH: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr,
):
    pid = tl.program_id(0)
    hv = pid % HV
    tmp = pid // HV
    c = tmp % NC
    b = tmp // NC
    hq = tl.minimum(hv // HPR, HQ - 1)

    rows_c = c * CS + tl.arange(0, CS)
    rmask = rows_c < T
    rows = tl.where(rmask, rows_c, T - 1)  # clamp: unmasked loads stay in-bounds
    dk = tl.arange(0, BK)

    gg = tl.load(g_ptr + b * sg_b + rows * sg_t + hv * sg_h)
    q = tl.load(
        q_ptr + b * sq_b + rows[:, None] * sq_t + hq * sq_h + dk[None, :] * sq_d,
        mask=dk[None, :] < K, other=0.0,
    )
    kk = tl.load(
        k_ptr + b * sk_b + rows[:, None] * sk_t + hq * sk_h + dk[None, :] * sk_d,
        mask=dk[None, :] < K, other=0.0,
    )
    s = tl.dot(q, tl.trans(kk))
    eg = tl.exp(gg)

    # decay weights: keep j <= i AND g_i - g_j <= 0 (matches where + tril)
    ri = tl.arange(0, CS)[:, None]
    rj = tl.arange(0, CS)[None, :]
    gd = gg[:, None] - gg[None, :]
    keep = (ri >= rj) & (gd <= 0.0) & rmask[None, :]
    w = tl.exp(tl.where(keep, gd, float('-inf')))
    a = (s * w).to(q.dtype)

    # stream V in BVH-wide slices so only one [CS, BVH] fp32 accumulator is live
    for v0 in range(0, BV, BVH):
        dvh = v0 + tl.arange(0, BVH)
        vmask = dvh < V
        vv = tl.load(
            v_ptr + b * sv_b + rows[:, None] * sv_t + hv * sv_h + dvh[None, :] * sv_d,
            mask=vmask[None, :], other=0.0,
        )
        hh = tl.load(
            h_ptr + b * sh_b + c * sh_c + hv * sh_h + dk[:, None] * sh_k + dvh[None, :] * sh_v,
            mask=(dk[:, None] < K) & vmask[None, :], other=0.0,
        )
        o_state = tl.dot(q, hh)
        o = (o_state * eg[:, None] + tl.dot(a, vv)) * scale
        tl.store(
            o_ptr + b * so_b + rows[:, None] * so_t + hv * so_h + dvh[None, :] * so_d,
            o.to(o_ptr.dtype.element_ty),
            mask=rmask[:, None] & vmask[None, :],
        )


class Model(nn.Module):

    def __init__(self, chunk_size: int=64, scale: float | None=None) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.scale = scale

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        (batch, tokens, num_q_heads, key_dim) = q.shape
        (num_heads, value_dim) = (v.shape[2], v.shape[3])
        heads_per_q = max(num_heads // num_q_heads, 1)
        cs = self.chunk_size
        scale = self.scale if self.scale is not None else key_dim ** (-0.5)
        num_chunks = (tokens + cs - 1) // cs
        out = torch.empty((batch, tokens, num_heads, value_dim), dtype=v.dtype, device=v.device)
        BK = triton.next_power_of_2(key_dim)
        BV = triton.next_power_of_2(value_dim)
        BVH = BV // 2 if BV >= 128 else max(BV, 16)
        grid = (batch * num_heads * num_chunks,)
        _gdn_chunk_kernel[grid](
            q, k, v, h, g, out,
            tokens, scale,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            num_q_heads, heads_per_q, num_chunks, num_heads,
            CS=cs, BK=BK, BV=BV, BVH=BVH, K=key_dim, V=value_dim,
            num_warps=8, num_stages=1,
        )
        return out
