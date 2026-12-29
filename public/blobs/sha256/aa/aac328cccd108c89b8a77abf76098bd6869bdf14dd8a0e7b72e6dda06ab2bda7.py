import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _chunked_linear_attn_fwd(
    q_ptr, k_ptr, v_ptr, h_ptr, g_ptr, o_ptr,
    T,
    scale: tl.constexpr,
    heads_per_q: tl.constexpr,
    stride_qb, stride_qt, stride_qh, stride_qk,
    stride_kb, stride_kt, stride_kh, stride_kk,
    stride_vb, stride_vt, stride_vh, stride_vd,
    stride_hb, stride_hc, stride_hh, stride_hk, stride_hv,
    stride_gb, stride_gt, stride_gh,
    stride_ob, stride_ot, stride_oh, stride_ov,
    K: tl.constexpr, V: tl.constexpr, CS: tl.constexpr, BV: tl.constexpr,
    BM: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)
    qhead = pid_h // heads_per_q

    offs_t = pid_c * CS + tl.arange(0, CS)
    mask_t = offs_t < T
    offs_k = tl.arange(0, K)

    k_ptrs = (k_ptr + pid_b * stride_kb + offs_t[:, None] * stride_kt
              + qhead * stride_kh + offs_k[None, :] * stride_kk)
    k_tile = tl.load(k_ptrs, mask=mask_t[:, None], other=0.0)

    g_ptrs = g_ptr + pid_b * stride_gb + offs_t * stride_gt + pid_h * stride_gh
    g_cols = tl.load(g_ptrs, mask=mask_t, other=0.0)

    for r0 in tl.static_range(0, CS, BM):
        offs_r = pid_c * CS + r0 + tl.arange(0, BM)
        mask_r = offs_r < T
        q_ptrs = (q_ptr + pid_b * stride_qb + offs_r[:, None] * stride_qt
                  + qhead * stride_qh + offs_k[None, :] * stride_qk)
        q_tile = tl.load(q_ptrs, mask=mask_r[:, None], other=0.0)
        g_r_ptrs = g_ptr + pid_b * stride_gb + offs_r * stride_gt + pid_h * stride_gh
        g_rows = tl.load(g_r_ptrs, mask=mask_r, other=0.0)

        attn = tl.dot(q_tile, tl.trans(k_tile))
        g_diff = g_rows[:, None] - g_cols[None, :]
        gate = tl.where(g_diff <= 0, tl.exp2(g_diff * 1.4426950408889634), 0.0)
        causal = offs_r[:, None] >= offs_t[None, :]
        attn = tl.where(causal, attn * gate, 0.0)
        exp_g = tl.exp2(g_rows * 1.4426950408889634)

        for v0 in tl.static_range(0, V, BV):
            offs_v = v0 + tl.arange(0, BV)
            h_ptrs = (h_ptr + pid_b * stride_hb + pid_c * stride_hc + pid_h * stride_hh
                      + offs_k[:, None] * stride_hk + offs_v[None, :] * stride_hv)
            h_tile = tl.load(h_ptrs)
            state = tl.dot(q_tile, h_tile)

            v_ptrs = (v_ptr + pid_b * stride_vb + offs_t[:, None] * stride_vt
                      + pid_h * stride_vh + offs_v[None, :] * stride_vd)
            v_tile = tl.load(v_ptrs, mask=mask_t[:, None], other=0.0)

            o = state * exp_g[:, None] + tl.dot(attn.to(v_tile.dtype), v_tile)

            o_ptrs = (o_ptr + pid_b * stride_ob + offs_r[:, None] * stride_ot
                      + pid_h * stride_oh + offs_v[None, :] * stride_ov)
            tl.store(o_ptrs, (o * scale).to(o_ptr.dtype.element_ty), mask=mask_r[:, None])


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
        out = torch.empty((batch, tokens, num_heads, value_dim), device=q.device, dtype=v.dtype)
        grid = (num_chunks, num_heads, batch)
        bv = 64 if value_dim >= 64 else value_dim
        bm = 32 if cs % 32 == 0 else cs
        _chunked_linear_attn_fwd[grid](
            q, k, v, h, g, out,
            tokens,
            scale,
            heads_per_q,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            K=key_dim, V=value_dim, CS=cs, BV=bv, BM=bm,
            num_warps=4, num_stages=1,
        )
        return out
