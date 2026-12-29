import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _chunk_delta_out_sliced_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    h_ptr,
    g_ptr,
    out_ptr,
    T,
    V,
    num_v_heads,
    num_q_heads,
    heads_per_q,
    scale,
    sq_b, sq_t, sq_h,
    sk_b, sk_t, sk_h,
    sv_b, sv_t, sv_h,
    sh_b, sh_c, sh_h, sh_k,
    sg_b, sg_t, sg_h,
    so_b, so_t, so_h,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_c = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    pid_v = tl.program_id(2).to(tl.int64)

    b_idx = pid_bh // num_v_heads
    hv_idx = pid_bh % num_v_heads
    hq_idx = tl.minimum(hv_idx // heads_per_q, num_q_heads - 1)

    t_start = pid_c * CHUNK_SIZE
    offs_c = tl.arange(0, CHUNK_SIZE)
    t_offs = t_start + offs_c
    t_mask = t_offs < T

    offs_k = tl.arange(0, BLOCK_K)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = offs_v < V

    q_ptrs = q_ptr + b_idx * sq_b + t_offs[:, None] * sq_t + hq_idx * sq_h + offs_k[None, :]
    k_ptrs = k_ptr + b_idx * sk_b + t_offs[:, None] * sk_t + hq_idx * sk_h + offs_k[None, :]
    g_ptrs = g_ptr + b_idx * sg_b + t_offs * sg_t + hv_idx * sg_h

    q_blk = tl.load(q_ptrs, mask=t_mask[:, None], other=0.0)
    k_blk = tl.load(k_ptrs, mask=t_mask[:, None], other=0.0)
    g_blk = tl.load(g_ptrs, mask=t_mask, other=0.0).to(tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634
    attn = tl.dot(q_blk, tl.trans(k_blk))
    g_diff = g_blk[:, None] - g_blk[None, :]
    causal_ok = (offs_c[:, None] >= offs_c[None, :]) & (g_diff <= 0.0) & t_mask[:, None] & t_mask[None, :]
    decay = tl.where(causal_ok, tl.math.exp2(g_diff * LOG2E), 0.0)
    attn_masked = (attn * decay).to(q_blk.dtype)

    v_ptrs = v_ptr + b_idx * sv_b + t_offs[:, None] * sv_t + hv_idx * sv_h + offs_v[None, :]
    v_blk = tl.load(v_ptrs, mask=t_mask[:, None] & v_mask[None, :], other=0.0)
    intra = tl.dot(attn_masked, v_blk)

    h_ptrs = h_ptr + b_idx * sh_b + pid_c * sh_c + hv_idx * sh_h + offs_k[:, None] * sh_k + offs_v[None, :]
    h_blk = tl.load(h_ptrs, mask=v_mask[None, :], other=0.0)
    exp_g = tl.math.exp2(g_blk * LOG2E)
    inter = tl.dot(q_blk, h_blk) * exp_g[:, None]

    out_blk = ((inter + intra) * scale).to(v_blk.dtype)
    out_ptrs = out_ptr + b_idx * so_b + t_offs[:, None] * so_t + hv_idx * so_h + offs_v[None, :]
    tl.store(out_ptrs, out_blk, mask=t_mask[:, None] & v_mask[None, :])


class Model(nn.Module):
    def __init__(self, chunk_size: int = 64, scale: float | None = None) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.scale = scale

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        h: torch.Tensor,
        g: torch.Tensor,
    ) -> torch.Tensor:
        batch, tokens, num_q_heads, key_dim = q.shape
        num_v_heads, value_dim = v.shape[2], v.shape[3]
        heads_per_q = max(num_v_heads // num_q_heads, 1)
        cs = self.chunk_size
        scale = float(self.scale if self.scale is not None else key_dim ** (-0.5))
        num_chunks = (tokens + cs - 1) // cs

        base_ctas = num_chunks * batch * num_v_heads
        # Split V into 64-col halves when CTA count < 216 (fills all 108 A100 SMs with lower reg pressure)
        if base_ctas < 216 and value_dim >= 128:
            bv = 64
            nw = 4
        else:
            bv = 128
            nw = 8

        out = torch.empty_like(v)
        grid = (num_chunks, batch * num_v_heads, triton.cdiv(value_dim, bv))
        _chunk_delta_out_sliced_kernel[grid](
            q, k, v, h, g, out,
            tokens,
            value_dim,
            num_v_heads,
            num_q_heads,
            heads_per_q,
            scale,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3),
            g.stride(0), g.stride(1), g.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            CHUNK_SIZE=cs,
            BLOCK_K=triton.next_power_of_2(key_dim),
            BLOCK_V=bv,
            num_warps=nw,
            num_stages=2,
        )
        return out
