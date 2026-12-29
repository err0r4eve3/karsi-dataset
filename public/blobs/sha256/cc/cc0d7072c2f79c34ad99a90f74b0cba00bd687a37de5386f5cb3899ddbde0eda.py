# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM, monotonic physical thresholds).
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import triton
import triton.language as tl

# --- Specialist v0 (w6a-cdro-glm53-s0010) ---
@triton.jit
def spec_v0_chunk_gdn_fwd(
    q_ptr, k_ptr, v_ptr, h_ptr, g_ptr, o_ptr,
    sqb, sqt, sqh, sqd,
    skb, skt, skh, skd,
    svb, svt, svh, svd,
    shb, shc, shh, shk, shv,
    sgb, sgt, sgh,
    sob, sot, soh, sod,
    T, HP, NQ, C, H,
    CS: tl.constexpr, BK: tl.constexpr, BLOCK_BK: tl.constexpr, BV: tl.constexpr, SCALE: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % C
    h = (pid // C) % H
    b = pid // (C * H)
    hq = h // HP
    hq = tl.minimum(hq, NQ - 1)

    rows = tl.arange(0, CS)
    dvs = tl.arange(0, BV)
    tok = c * CS + rows
    tmask = tok < T

    vv = tl.load(v_ptr + b * svb + tok[:, None] * svt + h * svh + dvs[None, :] * svd,
                 mask=tmask[:, None], other=0.0)
    gg = tl.load(g_ptr + b * sgb + tok * sgt + h * sgh, mask=tmask, other=0.0).to(tl.float32)

    qk = tl.zeros((CS, CS), dtype=tl.float32)
    o_inter = tl.zeros((CS, BV), dtype=tl.float32)
    for k0 in tl.range(0, BK, BLOCK_BK):
        dks = k0 + tl.arange(0, BLOCK_BK)
        q = tl.load(q_ptr + b * sqb + tok[:, None] * sqt + hq * sqh + dks[None, :] * sqd,
                    mask=tmask[:, None], other=0.0)
        kk = tl.load(k_ptr + b * skb + tok[:, None] * skt + hq * skh + dks[None, :] * skd,
                     mask=tmask[:, None], other=0.0)
        hs = tl.load(h_ptr + b * shb + c * shc + h * shh + dks[:, None] * shk + dvs[None, :] * shv)
        qk = tl.dot(q, tl.trans(kk), acc=qk)
        o_inter = tl.dot(q, hs, acc=o_inter)

    gdiff = gg[:, None] - gg[None, :]
    keep = (rows[:, None] >= rows[None, :]) & (gdiff <= 0)
    gate = tl.where(keep, tl.exp(gdiff), 0.0)
    attn = (qk * gate).to(vv.dtype)
    o = o_inter * tl.exp(gg)[:, None] + tl.dot(attn, vv)
    o = o * SCALE
    tl.store(o_ptr + b * sob + tok[:, None] * sot + h * soh + dvs[None, :] * sod,
             o.to(o_ptr.dtype.element_ty), mask=tmask[:, None])

class BucketVariant0Model(nn.Module):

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
        num_chunks = math.ceil(tokens / cs)
        out = torch.empty((batch, tokens, num_heads, value_dim), dtype=v.dtype, device=q.device)
        if tokens == 0:
            return out
        grid = (batch * num_heads * num_chunks,)
        spec_v0_chunk_gdn_fwd[grid](
            q, k, v, h, g, out,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            tokens, heads_per_q, num_q_heads, num_chunks, num_heads,
            CS=cs, BK=key_dim, BLOCK_BK=min(32, key_dim), BV=value_dim, SCALE=scale,
            num_warps=8, num_stages=2,
        )
        return out

# --- Specialist v1 (w6a-cdro-glm53-s0006) ---
@triton.jit
def spec_v1_chunk_gdn_fwd(
    q_ptr, k_ptr, v_ptr, h_ptr, g_ptr, o_ptr,
    sqb, sqt, sqh, sqd,
    skb, skt, skh, skd,
    svb, svt, svh, svd,
    shb, shc, shh, shk, shv,
    sgb, sgt, sgh,
    sob, sot, soh, sod,
    T, HP, NQ, C, H,
    CS: tl.constexpr, BK: tl.constexpr, BLOCK_BK: tl.constexpr, BV: tl.constexpr, SCALE: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % C
    h = (pid // C) % H
    b = pid // (C * H)
    hq = h // HP
    hq = tl.minimum(hq, NQ - 1)

    rows = tl.arange(0, CS)
    dvs = tl.arange(0, BV)
    tok = c * CS + rows
    tmask = tok < T

    vv = tl.load(v_ptr + b * svb + tok[:, None] * svt + h * svh + dvs[None, :] * svd,
                 mask=tmask[:, None], other=0.0)
    gg = tl.load(g_ptr + b * sgb + tok * sgt + h * sgh, mask=tmask, other=0.0).to(tl.float32)

    qk = tl.zeros((CS, CS), dtype=tl.float32)
    o_inter = tl.zeros((CS, BV), dtype=tl.float32)
    for k0 in tl.range(0, BK, BLOCK_BK):
        dks = k0 + tl.arange(0, BLOCK_BK)
        q = tl.load(q_ptr + b * sqb + tok[:, None] * sqt + hq * sqh + dks[None, :] * sqd,
                    mask=tmask[:, None], other=0.0)
        kk = tl.load(k_ptr + b * skb + tok[:, None] * skt + hq * skh + dks[None, :] * skd,
                     mask=tmask[:, None], other=0.0)
        hs = tl.load(h_ptr + b * shb + c * shc + h * shh + dks[:, None] * shk + dvs[None, :] * shv)
        qk = tl.dot(q, tl.trans(kk), acc=qk)
        o_inter = tl.dot(q, hs, acc=o_inter)

    gdiff = gg[:, None] - gg[None, :]
    keep = (rows[:, None] >= rows[None, :]) & (gdiff <= 0)
    gate = tl.where(keep, tl.exp(gdiff), 0.0)
    attn = (qk * gate).to(vv.dtype)
    o = o_inter * tl.exp(gg)[:, None] + tl.dot(attn, vv)
    o = o * SCALE
    tl.store(o_ptr + b * sob + tok[:, None] * sot + h * soh + dvs[None, :] * sod,
             o.to(o_ptr.dtype.element_ty), mask=tmask[:, None])

class BucketVariant1Model(nn.Module):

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
        num_chunks = math.ceil(tokens / cs)
        out = torch.empty((batch, tokens, num_heads, value_dim), dtype=v.dtype, device=q.device)
        if tokens == 0:
            return out
        grid = (batch * num_heads * num_chunks,)
        spec_v1_chunk_gdn_fwd[grid](
            q, k, v, h, g, out,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            tokens, heads_per_q, num_q_heads, num_chunks, num_heads,
            CS=cs, BK=key_dim, BLOCK_BK=min(64, key_dim), BV=value_dim, SCALE=scale,
            num_warps=8, num_stages=1,
        )
        return out

BUCKET_NUMEL_THRESHOLDS = (
    (25214976, 1),
)

def select_bucket_slot(args, kwargs) -> int:
    numel = 0
    for a in args:
        if torch.is_tensor(a):
            numel += a.numel()
    if numel == 0 and kwargs:
        for a in kwargs.values():
            if torch.is_tensor(a):
                numel += a.numel()
    if numel <= 25214976:
        return 1
    return 0

class Model(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.v0 = BucketVariant0Model(*args, **kwargs)
        self.v1 = BucketVariant1Model(*args, **kwargs)

    def forward(self, *args, **kwargs):
        slot = select_bucket_slot(args, kwargs)
        if slot == 1:
            return self.v1(*args, **kwargs)
        return self.v0(*args, **kwargs)
