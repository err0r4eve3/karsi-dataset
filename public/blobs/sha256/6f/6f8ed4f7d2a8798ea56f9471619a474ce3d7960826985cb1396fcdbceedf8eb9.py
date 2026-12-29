import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _paged_attn_decode_gqa_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bt_ptr,
    seqlens_ptr,
    out_ptr,
    sm_scale_log2,
    sq_s,
    sq_h,
    sk_b,
    sk_h,
    sk_dhi,
    sk_t,
    sk_dlo,
    sv_b,
    sv_h,
    sv_d,
    sv_t,
    sbt_s,
    so_s,
    so_h,
    G: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    X_PACK: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)

    ctx_len = tl.load(seqlens_ptr + seq_idx).to(tl.int64)
    g_offs = tl.arange(0, BLOCK_G)
    g_mask = g_offs < G
    q_heads = kv_h * G + g_offs
    d_offs = tl.arange(0, HEAD_SIZE)

    out_ptrs = out_ptr + seq_idx * so_s + q_heads[:, None] * so_h + d_offs[None, :]
    if ctx_len <= 0:
        tl.store(out_ptrs, 0.0, mask=g_mask[:, None])
        return

    q = tl.load(q_ptr + seq_idx * sq_s + q_heads[:, None] * sq_h + d_offs[None, :], mask=g_mask[:, None], other=0.0)
    in_dtype = q_ptr.dtype.element_ty

    d_hi = d_offs // X_PACK
    d_lo = d_offs % X_PACK
    t_offs = tl.arange(0, BLOCK_T)

    m_i = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, HEAD_SIZE], dtype=tl.float32)

    num_blks = (ctx_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    for lb in range(0, num_blks):
        phys_blk = tl.load(bt_ptr + seq_idx * sbt_s + lb).to(tl.int64)
        pos = lb * BLOCK_SIZE + t_offs
        t_valid = (t_offs < BLOCK_SIZE) & (pos < ctx_len)

        k_ptrs = (
            k_ptr
            + phys_blk * sk_b
            + kv_h * sk_h
            + d_hi[:, None] * sk_dhi
            + t_offs[None, :] * sk_t
            + d_lo[:, None] * sk_dlo
        )
        k_blk = tl.load(k_ptrs, mask=t_valid[None, :], other=0.0)

        qk = tl.dot(q, k_blk)
        qk = tl.where(t_valid[None, :], qk * sm_scale_log2, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = (
            v_ptr
            + phys_blk * sv_b
            + kv_h * sv_h
            + d_offs[None, :] * sv_d
            + t_offs[:, None] * sv_t
        )
        v_blk = tl.load(v_ptrs, mask=t_valid[:, None], other=0.0)

        p_hi = p.to(in_dtype)
        p_lo = (p - p_hi.to(tl.float32)).to(in_dtype)
        acc += tl.dot(p_hi, v_blk) + tl.dot(p_lo, v_blk)
        m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)[:, None]
    tl.store(out_ptrs, (acc * inv_l).to(out_ptr.dtype.element_ty), mask=g_mask[:, None])


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        query: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        num_seqs, num_query_heads, head_size = query.shape
        num_kv_heads = v_cache.shape[1]
        block_size = v_cache.shape[3]
        x_pack = k_cache.shape[4]
        g = num_query_heads // num_kv_heads
        out = torch.empty_like(query)
        if num_seqs == 0:
            return out

        sm_scale_log2 = float((head_size ** -0.5) * 1.4426950408889634)
        block_g = _next_pow2(max(16, g))
        block_t = _next_pow2(max(16, block_size))
        _paged_attn_decode_gqa_kernel[(num_seqs, num_kv_heads)](
            query,
            k_cache,
            v_cache,
            block_tables,
            seq_lens,
            out,
            sm_scale_log2,
            query.stride(0),
            query.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            k_cache.stride(4),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            block_tables.stride(0),
            out.stride(0),
            out.stride(1),
            G=g,
            HEAD_SIZE=head_size,
            BLOCK_SIZE=block_size,
            X_PACK=x_pack,
            BLOCK_G=block_g,
            BLOCK_T=block_t,
            num_warps=4,
        )
        return out
