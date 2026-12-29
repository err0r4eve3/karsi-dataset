import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _chunk_fused_kernel(
    q_ptr, k_ptr, v_ptr, h_ptr, g_ptr, o_ptr,
    Hq, Hv, T, heads_per_q, scale, NV, NRB, GROUP,
    sqb, sqt, sqh, sqd,
    skb, skt, skh, skd,
    svb, svt, svh, svd,
    shb, shc, shh, shk, shv,
    sgb, sgt, sgh,
    sob, sot, soh, sov,
    CHUNK: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BLOCK_V: tl.constexpr, BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_c = tl.program_id(1)
    rb = pid % NRB
    pid_g = pid // NRB
    nqg = Hv // GROUP
    b = pid_g // nqg
    hd0 = (pid_g % nqg) * GROUP
    qh = tl.minimum(hd0 // heads_per_q, Hq - 1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_j = tl.arange(0, CHUNK)
    offs_k = tl.arange(0, K)
    offs_v = tl.arange(0, BLOCK_V)
    row_idx = rb * BLOCK_M + offs_m
    toks = pid_c * CHUNK + row_idx
    tok_mask = toks < T
    toks_k = pid_c * CHUNK + offs_j
    tok_k_mask = toks_k < T

    q = tl.load(q_ptr + b * sqb + toks[:, None] * sqt + qh * sqh + offs_k[None, :] * sqd,
                mask=tok_mask[:, None], other=0.0)
    k = tl.load(k_ptr + b * skb + toks_k[:, None] * skt + qh * skh + offs_k[None, :] * skd,
                mask=tok_k_mask[:, None], other=0.0)
    s_base = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
    causal = offs_j[None, :] <= row_idx[:, None]
    for gg in range(0, GROUP):
        hd = hd0 + gg
        g_row = tl.load(g_ptr + b * sgb + toks * sgt + hd * sgh, mask=tok_mask, other=0.0)
        g_key = tl.load(g_ptr + b * sgb + toks_k * sgt + hd * sgh, mask=tok_k_mask, other=0.0)
        gdiff = g_row[:, None] - g_key[None, :]
        keep = causal & (gdiff <= 0.0)
        s_bf = (s_base * tl.where(keep, tl.exp2(gdiff * 1.4426950408889634), 0.0)).to(tl.bfloat16)
        exp_g = tl.exp2(g_row * 1.4426950408889634)
        h_base = h_ptr + b * shb + pid_c * shc + hd * shh
        v_base = v_ptr + b * svb + hd * svh
        o_base = o_ptr + b * sob + hd * soh
        for iv in range(0, NV):
            v_off = iv * BLOCK_V + offs_v
            q2 = tl.load(q_ptr + b * sqb + toks[:, None] * sqt + qh * sqh + offs_k[None, :] * sqd,
                         mask=tok_mask[:, None], other=0.0)
            h_tile = tl.load(h_base + offs_k[:, None] * shk + v_off[None, :] * shv)
            acc = tl.dot(q2, h_tile, out_dtype=tl.float32)
            acc = acc * exp_g[:, None]
            v_tile = tl.load(v_base + toks_k[:, None] * svt + v_off[None, :] * svd,
                             mask=tok_k_mask[:, None], other=0.0)
            acc += tl.dot(s_bf, v_tile, out_dtype=tl.float32)
            acc = (acc * scale).to(tl.bfloat16)
            tl.store(o_base + toks[:, None] * sot + v_off[None, :] * sov, acc,
                     mask=tok_mask[:, None])

class Model(nn.Module):

    def __init__(self, chunk_size: int=64, scale: float | None=None) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.scale = scale

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        batch, tokens, num_q_heads, key_dim = q.shape
        num_heads, value_dim = v.shape[2], v.shape[3]
        cs = self.chunk_size
        scale = self.scale if self.scale is not None else key_dim ** (-0.5)
        heads_per_q = max(num_heads // num_q_heads, 1)
        num_chunks = math.ceil(tokens / cs)
        out = torch.empty((batch, tokens, num_heads, value_dim), dtype=v.dtype, device=v.device)
        block_m = 32 if cs % 32 == 0 else cs
        rsplit = cs // block_m
        group = num_heads // num_q_heads if (num_heads > num_q_heads and num_heads % num_q_heads == 0) else 1
        nqg = num_heads // group
        grid = (batch * nqg * rsplit, num_chunks)
        _chunk_fused_kernel[grid](
            q, k, v, h, g, out,
            num_q_heads, num_heads, tokens, heads_per_q, float(scale), value_dim // 64, rsplit, group,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            CHUNK=cs, K=key_dim, V=value_dim, BLOCK_V=64, BLOCK_M=block_m,
            num_warps=8, num_stages=1,
        )
        return out
