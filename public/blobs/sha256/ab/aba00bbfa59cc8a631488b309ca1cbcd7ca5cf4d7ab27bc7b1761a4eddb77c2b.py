import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _paged_attn_decode_kernel(
    q_ptr, k_ptr, v_ptr, bt_ptr, sl_ptr, o_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kc, stride_ko, stride_ke,
    stride_vb, stride_vh, stride_vd, stride_vo,
    stride_btb, stride_btm,
    stride_ob, stride_oh, stride_od,
    NQ_PER_KV, BT_COLS, scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    E_DIM: tl.constexpr,
):
    seq_id = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // NQ_PER_KV

    seq64 = seq_id.to(tl.int64)
    qh64 = q_head.to(tl.int64)
    kv64 = kv_head.to(tl.int64)

    seq_len = tl.load(sl_ptr + seq64)

    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d64 = offs_d.to(tl.int64)
    offs_n64 = offs_n.to(tl.int64)
    d_valid = offs_d < HEAD_DIM

    q_base = q_ptr + seq64 * stride_qb + qh64 * stride_qh
    if BLOCK_D == HEAD_DIM:
        q_raw = tl.load(q_base + offs_d64 * stride_qd)
    else:
        q_raw = tl.load(q_base + offs_d64 * stride_qd, mask=d_valid, other=0.0)
    q = q_raw.to(tl.float32) * scale

    k_c = (offs_d // E_DIM).to(tl.int64)
    k_e = (offs_d % E_DIM).to(tl.int64)
    k_off = (
        k_c[:, None] * stride_kc
        + k_e[:, None] * stride_ke
        + offs_n64[None, :] * stride_ko
    )
    v_off = offs_d64[:, None] * stride_vd + offs_n64[None, :] * stride_vo

    m_i = tl.full([1], float("-inf"), tl.float32)
    l_i = tl.full([1], 0.0, tl.float32)
    acc = tl.zeros([BLOCK_D], tl.float32)

    n_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    n_blocks = tl.minimum(n_blocks, BT_COLS)
    bt_base = bt_ptr + seq64 * stride_btb

    block_id = tl.load(bt_base).to(tl.int64)
    for blk in range(0, n_blocks):
        next_blk = blk + 1
        next_id = tl.load(
            bt_base + next_blk.to(tl.int64) * stride_btm,
            mask=next_blk < n_blocks, other=0,
        ).to(tl.int64)
        tok0 = blk * BLOCK_SIZE
        valid_n = (offs_n < BLOCK_SIZE) & (tok0 + offs_n < seq_len)

        k_mask = d_valid[:, None] & valid_n[None, :]
        if BLOCK_D == HEAD_DIM:
            if tok0 + BLOCK_SIZE <= seq_len:
                k_raw = tl.load(
                    k_ptr + block_id * stride_kb + kv64 * stride_kh + k_off,
                )
                v_raw = tl.load(
                    v_ptr + block_id * stride_vb + kv64 * stride_vh + v_off,
                )
            else:
                k_raw = tl.load(
                    k_ptr + block_id * stride_kb + kv64 * stride_kh + k_off,
                    mask=k_mask, other=0.0,
                )
                v_raw = tl.load(
                    v_ptr + block_id * stride_vb + kv64 * stride_vh + v_off,
                    mask=k_mask, other=0.0,
                )
        else:
            k_raw = tl.load(
                k_ptr + block_id * stride_kb + kv64 * stride_kh + k_off,
                mask=k_mask, other=0.0,
            )
            v_raw = tl.load(
                v_ptr + block_id * stride_vb + kv64 * stride_vh + v_off,
                mask=k_mask, other=0.0,
            )
        s = tl.sum(q[:, None] * k_raw.to(tl.float32), axis=0)
        s = tl.where(valid_n, s, float("-inf"))
        s2 = tl.expand_dims(s, 0)
        block_max = tl.max(s2, axis=1)
        m_new = tl.maximum(m_i, block_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s2 - m_new)

        acc = acc * alpha + tl.sum(v_raw.to(tl.float32) * p, axis=1)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        block_id = next_id

    denom = tl.where(l_i > 0, l_i, 1.0)
    out = (acc / denom).to(o_ptr.dtype.element_ty)
    o_base = o_ptr + seq64 * stride_ob + qh64 * stride_oh
    if BLOCK_D == HEAD_DIM:
        tl.store(o_base + offs_d64 * stride_od, out)
    else:
        tl.store(o_base + offs_d64 * stride_od, out, mask=d_valid)


class Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, query: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, block_tables: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        num_seqs, num_query_heads, head_size = query.shape
        num_kv_heads = v_cache.shape[1]
        block_size = v_cache.shape[3]
        nq_per_kv = num_query_heads // num_kv_heads
        max_blocks = block_tables.shape[1]
        scale = head_size ** (-0.5)

        output = torch.empty_like(query)

        e_dim = k_cache.shape[4]
        block_d = triton.next_power_of_2(head_size)
        block_n = triton.next_power_of_2(block_size)
        num_warps = 8 if head_size >= 256 else 4

        grid = (num_seqs, num_query_heads)
        _paged_attn_decode_kernel[grid](
            query, k_cache, v_cache, block_tables, seq_lens, output,
            query.stride(0), query.stride(1), query.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3), k_cache.stride(4),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            block_tables.stride(0), block_tables.stride(1),
            output.stride(0), output.stride(1), output.stride(2),
            nq_per_kv, max_blocks, scale,
            HEAD_DIM=head_size,
            BLOCK_D=block_d,
            BLOCK_SIZE=block_size,
            BLOCK_N=block_n,
            E_DIM=e_dim,
            num_warps=num_warps,
        )
        return output
