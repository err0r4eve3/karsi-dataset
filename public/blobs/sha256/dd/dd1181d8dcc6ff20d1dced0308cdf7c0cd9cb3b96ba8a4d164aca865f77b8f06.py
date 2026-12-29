import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _chunk_fused_kernel(
    q_ptr, k_ptr, v_ptr, h_ptr, g_ptr, out_ptr,
    T, Hq, Hv, D, DV, NC, scale,
    sq_b, sq_t, sq_h, sq_d,
    sk_b, sk_t, sk_h, sk_d,
    sv_b, sv_t, sv_h, sv_d,
    sh_b, sh_c, sh_h, sh_k, sh_v,
    sg_b, sg_t, sg_h,
    so_b, so_t, so_h, so_v,
    HEADS_PER_Q: tl.constexpr,
    CS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NSPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    pm = pid % NSPLIT
    tmp = pid // NSPLIT
    hd = tmp % Hv
    tmp = tmp // Hv
    c = tmp % NC
    b = tmp // NC
    qh = tl.minimum(hd // HEADS_PER_Q, Hq - 1)

    r_local = tl.arange(0, BLOCK_R)
    rows_q = pm * BLOCK_R + r_local
    offs_m = c * CS + rows_q
    mask_m = (rows_q < CS) & (offs_m < T)

    cols_local = tl.arange(0, BLOCK_M)
    offs_c = c * CS + cols_local
    mask_c = (cols_local < CS) & (offs_c < T)

    attn = tl.zeros((BLOCK_R, BLOCK_M), dtype=tl.float32)
    for k0 in range(0, D, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < D
        q_blk = tl.load(
            q_ptr + b * sq_b + offs_m[:, None] * sq_t + qh * sq_h + offs_k[None, :] * sq_d,
            mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        k_blk = tl.load(
            k_ptr + b * sk_b + offs_c[:, None] * sk_t + qh * sk_h + offs_k[None, :] * sk_d,
            mask=mask_c[:, None] & mask_k[None, :], other=0.0)
        attn = tl.dot(q_blk, tl.trans(k_blk), attn)

    g_row = tl.load(g_ptr + b * sg_b + offs_m * sg_t + hd * sg_h, mask=mask_m, other=0.0).to(tl.float32)
    g_col = tl.load(g_ptr + b * sg_b + offs_c * sg_t + hd * sg_h, mask=mask_c, other=0.0).to(tl.float32)
    g_diff = g_row[:, None] - g_col[None, :]
    keep = (rows_q[:, None] >= cols_local[None, :]) & (g_diff <= 0.0)
    attn = tl.where(keep, attn * tl.exp(tl.minimum(g_diff, 0.0)), 0.0)
    attn = attn.to(v_ptr.dtype.element_ty)
    exp_g = tl.exp(g_row)

    for n0 in range(0, DV, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < DV
        o_half = tl.zeros((BLOCK_R, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, D, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < D
            q_blk2 = tl.load(
                q_ptr + b * sq_b + offs_m[:, None] * sq_t + qh * sq_h + offs_k[None, :] * sq_d,
                mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            h_blk = tl.load(
                h_ptr + b * sh_b + c * sh_c + hd * sh_h + offs_k[:, None] * sh_k + offs_n[None, :] * sh_v,
                mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            o_half = tl.dot(q_blk2, h_blk, o_half)
        o_half = o_half * exp_g[:, None]
        v_half = tl.load(
            v_ptr + b * sv_b + offs_c[:, None] * sv_t + hd * sv_h + offs_n[None, :] * sv_d,
            mask=mask_c[:, None] & mask_n[None, :], other=0.0)
        o_half = tl.dot(attn, v_half, o_half)
        o_half = o_half * scale
        out_ptrs = out_ptr + b * so_b + offs_m[:, None] * so_t + hd * so_h + offs_n[None, :] * so_v
        tl.store(out_ptrs, o_half.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

class Model(nn.Module):

    def __init__(self, chunk_size: int=64, scale: float | None=None) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.scale = scale

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        batch, tokens, num_q_heads, key_dim = q.shape
        num_heads, value_dim = v.shape[2], v.shape[3]
        cs = self.chunk_size
        scale = float(self.scale) if self.scale is not None else float(key_dim) ** (-0.5)
        heads_per_q = max(num_heads // num_q_heads, 1)
        num_chunks = (tokens + cs - 1) // cs
        out = torch.empty((batch, tokens, num_heads, value_dim), dtype=v.dtype, device=v.device)
        block_m = triton.next_power_of_2(cs)
        block_d = triton.next_power_of_2(key_dim)
        block_dv = triton.next_power_of_2(value_dim)
        block_r = 32 if block_m >= 32 else block_m
        nsplit = block_m // block_r
        grid = (batch * num_heads * num_chunks * nsplit,)
        _chunk_fused_kernel[grid](
            q, k, v, h, g, out,
            tokens, num_q_heads, num_heads, key_dim, value_dim, num_chunks, scale,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            HEADS_PER_Q=heads_per_q,
            CS=cs,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            BLOCK_DV=block_dv,
            BLOCK_N=64,
            BLOCK_K=64,
            BLOCK_R=block_r,
            NSPLIT=nsplit,
            num_warps=8,
            num_stages=1,
        )
        return out
