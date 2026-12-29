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
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_bh = tl.program_id(2)
    b = pid_bh % batch
    h_id = pid_bh // batch

    rows = tl.arange(0, CS)  # rows within chunk
    offs_k = tl.arange(0, KEYS)  # key dim
    offs_v0 = pid_c * BLOCK_DV
    offs_v = offs_v0 + tl.arange(0, BLOCK_DV)

    hpq = num_kv_heads // num_q_heads
    q_h = h_id // hpq

    chunk_start = pid_c * CS
    row_t = chunk_start + rows
    valid = row_t < tokens

    # out = (q @ h) * exp(g) ; then + tril(q@k^T masked)@v ; all * scale
    q_ptrs = q_ptr + b * sq_b + row_t * sq_t + q_h * sq_h + offs_k[:, None] * sq_d
    qm = tl.load(q_ptrs, mask=valid[:, None], other=0.0)  # [CS, KEYS] bf16

    h_ptrs = h_ptr + b * sh_b + pid_c * sh_c + h_id * sh_h + offs_v[None, :] * sh_v + offs_k[:, None] * sh_k
    hv = tl.load(h_ptrs)  # [KEYS, BLOCK_DV] bf16
    acc = tl.dot(qm, hv, out_dtype=tl.float32)  # [CS, BLOCK_DV] f32

    t0 = chunk_start  # g at chunk start (first row)
    g_base = tl.load(g_ptr + b * sg_b + t0 * sg_t + h_id * sg_h).to(tl.float32)
    eg = tl.load(g_ptr + b * sg_b + row_t * sg_t + h_id * sg_h,
                 mask=valid, other=float('inf')).to(tl.float32) - g_base
    eg = tl.where(valid, tl.exp(eg), 0.0)
    acc = acc * eg[:, None]

    for i in range(1, CS):
        offs_j = tl.arange(0, CS)
        row_t_i = chunk_start + i
        valid_i = row_t_i < tokens
        # g_i (scalar per row)
        g_i = tl.load(g_ptr + b * sg_b + row_t_i * sg_t + h_id * sg_h,
                      mask=valid_i, other=0.0).to(tl.float32)
        k_ptrs = k_ptr + b * sk_b + row_t_i * sk_t + q_h * sk_h + offs_k[None, :] * sk_d
        kv = tl.load(k_ptrs, mask=valid_i, other=0.0)  # [KEYS] bf16
        attn_row = tl.sum(qm * kv[None, :], 1).to(tl.float32)  # [CS] f32
        g_j = tl.load(g_ptr + b * sg_b + row_t * sg_t + h_id * sg_h,
                      mask=valid_j, other=0.0).to(tl.float32)
        attn_row = tl.where(valid_j & (row_t_j <= row_t_i),
                            attn_row * tl.exp(g_j - g_i), 0.0)
        vv_ptrs = v_ptr + b * sv_b + row_t_j * sv_t + h_id * sv_h + offs_v[None, :] * sv_d
        vv = tl.load(vv_ptrs, mask=valid_j[:, None], other=0.0)
        acc += tl.dot(attn_row.to(vv.dtype)[None, :].transpose(0, 1), vv,
                      out_dtype=tl.float32) * scale  # [CS, BLOCK_DV]

    out_ptrs = o_ptr + b * so_b + row_t * so_t + h_id * so_h + offs_v[None, :] * so_d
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
        BLOCK_DV = 64
        grid = (num_chunks, (value_dim + BLOCK_DV - 1) // BLOCK_DV, batch * num_heads)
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
                           num_warps=4, num_stages=1)
        return out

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
        num_chunks = math.ceil(tokens / cs)
        tokens_padded = num_chunks * cs
        pad = tokens_padded - tokens
        head_to_qhead = torch.tensor([min(hd // heads_per_q, num_q_heads - 1) for hd in range(num_heads)], dtype=torch.long, device=q.device)
        q_h = q.index_select(2, head_to_qhead)
        k_h = k.index_select(2, head_to_qhead)
        if pad > 0:
            q_h = F.pad(q_h, (0, 0, 0, 0, 0, pad))
            k_h = F.pad(k_h, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
            g = F.pad(g, (0, 0, 0, pad))

        def chunkify(x: torch.Tensor) -> torch.Tensor:
            (B, T, H, D) = x.shape
            return x.reshape(B, num_chunks, cs, H, D).permute(0, 3, 1, 2, 4).reshape(B * H * num_chunks, cs, D)
        q_blk = chunkify(q_h)
        k_blk = chunkify(k_h)
        v_blk = chunkify(v)
        g_blk = chunkify(g.unsqueeze(-1)).float().squeeze(-1)
        h_blk = h.permute(0, 2, 1, 3, 4).reshape(batch * num_heads * num_chunks, key_dim, value_dim)
        o = torch.bmm(q_blk.float(), h_blk.float())
        attn = torch.bmm(q_blk.float(), k_blk.float().transpose(-2, -1))
        exp_g = torch.exp(g_blk)
        o = o * exp_g.unsqueeze(-1)
        g_diff = g_blk.unsqueeze(-1) - g_blk.unsqueeze(-2)
        attn = attn * torch.exp(torch.where(g_diff <= 0, g_diff, torch.tensor(float('-inf'), device=g_diff.device)))
        attn = torch.tril(attn)
        o_full = (o + torch.bmm(attn.to(v.dtype).float(), v_blk.float())) * scale
        out = o_full.reshape(batch, num_heads, num_chunks, cs, value_dim).permute(0, 2, 3, 1, 4).reshape(batch, tokens_padded, num_heads, value_dim).to(v.dtype)
        return out[:, :tokens]
