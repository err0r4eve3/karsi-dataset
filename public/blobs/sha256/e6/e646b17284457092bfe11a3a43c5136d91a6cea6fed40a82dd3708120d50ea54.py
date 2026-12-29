import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cdro_kernel(q_ptr, k_ptr, v_ptr, h_ptr, g_ptr, o_ptr,
                 sq_b, sq_t, sq_h, sq_d,
                 sk_b, sk_t, sk_h, sk_d,
                 sv_b, sv_t, sv_h, sv_d,
                 sh_b, sh_c, sh_h, sh_k, sh_v,
                 sg_b, sg_t, sg_h,
                 so_b, so_t, so_h, so_d,
                 batch, tokens, num_q_heads, num_kv_heads, num_chunks,
                 scale,
                 BLOCK_C: tl.constexpr, BLOCK_DV: tl.constexpr, CS: tl.constexpr,
                 KEYS: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_c = tl.program_id(2)
    b = pid_bh % batch
    h_id = pid_bh // batch

    rows = tl.arange(0, CS)  # rows within chunk
    offs_k = tl.arange(0, KEYS)  # key dim
    offs_v0 = pid_h * BLOCK_DV
    offs_v = offs_v0 + tl.arange(0, BLOCK_DV)

    hpq = num_kv_heads // num_q_heads
    q_h = h_id // hpq

    chunk_start = pid_c * CS
    row_t = chunk_start + rows
    valid = row_t < tokens

    # out = (q @ h) * exp(g) ; then + tril(q@k^T masked)@v ; all * scale
    q_ptrs = q_ptr + b * sq_b + row_t[:, None] * sq_t + q_h * sq_h + offs_k[None, :] * sq_d
    qm = tl.load(q_ptrs, mask=valid[:, None], other=0.0)  # [CS, KEYS] bf16

    h_ptrs = h_ptr + b * sh_b + pid_c * sh_c + h_id * sh_h + offs_v[None, :] * sh_v + offs_k[:, None] * sh_k
    hv = tl.load(h_ptrs)  # [KEYS, BLOCK_DV] bf16
    acc = tl.dot(qm, hv, out_dtype=tl.float32)  # [CS, BLOCK_DV] f32

    g_all = tl.load(g_ptr + b * sg_b + row_t * sg_t + h_id * sg_h,
                    mask=valid, other=0.0).to(tl.float32)  # [CS]
    eg = tl.where(valid, tl.exp(g_all), 0.0)
    acc = acc * eg[:, None]

    kt_ptrs = k_ptr + b * sk_b + row_t[None, :] * sk_t + q_h * sk_h + offs_k[:, None] * sk_d
    kt = tl.load(kt_ptrs, mask=valid[None, :], other=0.0)  # [KEYS, CS] bf16
    attn = tl.dot(qm, kt, out_dtype=tl.float32)  # [CS, CS]
    gdiff = g_all[:, None] - g_all[None, :]
    w = attn * tl.exp(tl.minimum(gdiff, 0.0))
    w = tl.where((rows[None, :] <= rows[:, None]) & valid[None, :] & (gdiff <= 0.0), w, 0.0)
    v_ptrs = v_ptr + b * sv_b + row_t[:, None] * sv_t + h_id * sv_h + offs_v[None, :] * sv_d
    vb = tl.load(v_ptrs, mask=valid[:, None], other=0.0)  # [CS, BLOCK_DV]
    acc += tl.dot(w.to(vb.dtype), vb, out_dtype=tl.float32)
    acc = acc * scale

    out_ptrs = o_ptr + b * so_b + row_t[:, None] * so_t + h_id * so_h + offs_v[None, :] * so_d
    tl.store(out_ptrs, acc.to(o_ptr.dtype.element_ty), mask=valid[:, None])


class Model(nn.Module):

    def __init__(self, chunk_size: int=64, scale: float | None=None) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.scale = scale

    def forward(self, q, k, v, h, g):
        (batch, tokens, num_q_heads, key_dim) = q.shape
        num_heads = v.shape[2]
        value_dim = v.shape[3]
        cs = self.chunk_size
        scale = float(self.scale if self.scale is not None else key_dim ** (-0.5))
        num_chunks = (tokens + cs - 1) // cs
        out = torch.empty((batch, tokens, num_heads, value_dim), dtype=v.dtype, device=v.device)
        BLOCK_DV = 32
        grid = (batch * num_heads, (value_dim + BLOCK_DV - 1) // BLOCK_DV, num_chunks)
        _cdro_kernel[grid](q, k, v, h, g, out,
                           q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                           k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                           v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                           h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
                           g.stride(0), g.stride(1), g.stride(2),
                           out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                           batch, tokens, num_q_heads, num_heads, num_chunks,
                           scale,
                           BLOCK_C=cs, BLOCK_DV=BLOCK_DV, CS=cs, KEYS=key_dim,
                           num_warps=8, num_stages=1)
        return out


