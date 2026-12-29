import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _uattn_build_tile_map_v2_kernel(
    cu_q_ptr,
    tile_seq_ptr,
    tile_qoff_ptr,
    num_seqs,
    max_tiles,
    BLOCK_M: tl.constexpr,
):
    tid = tl.arange(0, 256)
    for base in range(0, max_tiles, 256):
        idx = base + tid
        tl.store(tile_seq_ptr + idx, -1, mask=idx < max_tiles)

    cursor = 0
    for s in range(0, num_seqs):
        q0 = tl.load(cu_q_ptr + s)
        q1 = tl.load(cu_q_ptr + s + 1)
        q_len = q1 - q0
        n_tiles = (q_len + BLOCK_M - 1) // BLOCK_M
        for t in range(0, n_tiles):
            dst = cursor + t
            mask0 = (tid == 0) & (dst < max_tiles)
            tl.store(tile_seq_ptr + dst + tid, s, mask=mask0)
            tl.store(tile_qoff_ptr + dst + tid, t * BLOCK_M, mask=mask0)
        cursor += n_tiles


@triton.jit
def _uattn_decode_gqa_split_stage1_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    cu_q_ptr,
    seqused_k_ptr,
    block_table_ptr,
    mid_out_ptr,
    mid_lse_ptr,
    head_size,
    sm_scale_log2,
    q_per_kv,
    sq_t, sq_h,
    sk_b, sk_p, sk_h,
    sv_b, sv_p, sv_h,
    sbt_s,
    smo_t, smo_h, smo_s,
    sml_t, sml_h,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
    HAS_D1: tl.constexpr,
):
    pid_seq = tl.program_id(0).to(tl.int64)
    pid_kvhg = tl.program_id(1).to(tl.int64)
    pid_sp = tl.program_id(2).to(tl.int64)

    q_start = tl.load(cu_q_ptr + pid_seq).to(tl.int64)
    q_end = tl.load(cu_q_ptr + pid_seq + 1).to(tl.int64)
    if q_end <= q_start:
        return
    kv_len = tl.load(seqused_k_ptr + pid_seq).to(tl.int64)

    hg_per_kv = (q_per_kv + BLOCK_H - 1) // BLOCK_H
    kv_head = pid_kvhg // hg_per_kv
    hg_sub = pid_kvhg % hg_per_kv
    g_offs = hg_sub * BLOCK_H + tl.arange(0, BLOCK_H)
    g_mask = g_offs < q_per_kv
    hq_offs = kv_head * q_per_kv + g_offs

    total_tiles = (kv_len + BLOCK_N - 1) // BLOCK_N
    tiles_per_sp = (total_tiles + NUM_SPLITS - 1) // NUM_SPLITS
    t_start = pid_sp * tiles_per_sp * BLOCK_N
    t_end = tl.minimum(kv_len, (pid_sp + 1) * tiles_per_sp * BLOCK_N)

    if t_start >= t_end:
        tl.store(mid_lse_ptr + q_start * sml_t + hq_offs * sml_h + pid_sp, float("-inf"), mask=g_mask)
        return

    d0_offs = tl.arange(0, D0)
    d0_mask = d0_offs < head_size
    q0 = tl.load(
        q_ptr + q_start * sq_t + hq_offs[:, None] * sq_h + d0_offs[None, :],
        mask=g_mask[:, None] & d0_mask[None, :],
        other=0.0,
    )
    if HAS_D1:
        d1_offs = D0 + tl.arange(0, D1)
        d1_mask = d1_offs < head_size
        q1 = tl.load(
            q_ptr + q_start * sq_t + hq_offs[:, None] * sq_h + d1_offs[None, :],
            mask=g_mask[:, None] & d1_mask[None, :],
            other=0.0,
        )

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, D0], dtype=tl.float32)
    if HAS_D1:
        acc1 = tl.zeros([BLOCK_H, D1], dtype=tl.float32)

    n_base = tl.arange(0, BLOCK_N)
    q_dtype = q_ptr.dtype.element_ty
    for start_n in range(t_start, t_end, BLOCK_N):
        offs_n = start_n + n_base
        n_valid = offs_n < t_end
        blk_log = offs_n // BLOCK_SIZE
        blk_off = offs_n % BLOCK_SIZE
        phys_blk = tl.load(block_table_ptr + pid_seq * sbt_s + blk_log, mask=n_valid, other=0).to(tl.int64)

        k_rows = k_cache_ptr + phys_blk[:, None] * sk_b + blk_off[:, None] * sk_p + kv_head * sk_h
        v_rows = v_cache_ptr + phys_blk[:, None] * sv_b + blk_off[:, None] * sv_p + kv_head * sv_h

        k0 = tl.load(k_rows + d0_offs[None, :], mask=n_valid[:, None] & d0_mask[None, :], other=0.0)
        qk = tl.dot(q0, tl.trans(k0))
        if HAS_D1:
            k1 = tl.load(k_rows + d1_offs[None, :], mask=n_valid[:, None] & d1_mask[None, :], other=0.0)
            qk += tl.dot(q1, tl.trans(k1))

        qk = tl.where(n_valid[None, :], qk * sm_scale_log2, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.math.exp2(qk - m_safe[:, None])
        alpha = tl.math.exp2(tl.where(m_i == float("-inf"), 0.0, m_i - m_safe))
        l_i = l_i * alpha + tl.sum(p, axis=1)

        p_bf = p.to(q_dtype)
        v0 = tl.load(v_rows + d0_offs[None, :], mask=n_valid[:, None] & d0_mask[None, :], other=0.0)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, v0)
        if HAS_D1:
            v1 = tl.load(v_rows + d1_offs[None, :], mask=n_valid[:, None] & d1_mask[None, :], other=0.0)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, v1)
        m_i = m_ij

    inv_l = 1.0 / tl.where(l_i > 0.0, l_i, 1.0)
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
    tl.store(mid_lse_ptr + q_start * sml_t + hq_offs * sml_h + pid_sp, lse, mask=g_mask)
    tl.store(
        mid_out_ptr + q_start * smo_t + hq_offs[:, None] * smo_h + pid_sp * smo_s + d0_offs[None, :],
        acc0 * inv_l[:, None],
        mask=g_mask[:, None] & d0_mask[None, :],
    )
    if HAS_D1:
        tl.store(
            mid_out_ptr + q_start * smo_t + hq_offs[:, None] * smo_h + pid_sp * smo_s + d1_offs[None, :],
            acc1 * inv_l[:, None],
            mask=g_mask[:, None] & d1_mask[None, :],
        )


@triton.jit
def _uattn_decode_split_reduce_kernel(
    mid_out_ptr,
    mid_lse_ptr,
    out_ptr,
    head_size,
    smo_t, smo_h, smo_s,
    sml_t, sml_h,
    so_t, so_h,
    NUM_SPLITS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    s_offs = tl.arange(0, NUM_SPLITS)
    lse_s = tl.load(mid_lse_ptr + pid_t * sml_t + pid_h * sml_h + s_offs)
    valid_s = lse_s > float("-inf")
    m_max = tl.max(lse_s, axis=0)
    m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
    w_s = tl.where(valid_s, tl.math.exp2(lse_s - m_safe), 0.0)
    inv_w = 1.0 / tl.where(tl.sum(w_s, axis=0) > 0.0, tl.sum(w_s, axis=0), 1.0)

    for d_start in range(0, head_size, BLOCK_D):
        d_offs = d_start + tl.arange(0, BLOCK_D)
        d_mask = d_offs < head_size
        vals = tl.load(
            mid_out_ptr + pid_t * smo_t + pid_h * smo_h + s_offs[:, None] * smo_s + d_offs[None, :],
            mask=valid_s[:, None] & d_mask[None, :],
            other=0.0,
        )
        red = tl.sum(vals * w_s[:, None], axis=0) * inv_w
        tl.store(out_ptr + pid_t * so_t + pid_h * so_h + d_offs, red.to(out_ptr.dtype.element_ty), mask=d_mask)


@triton.jit
def _uattn_paged_flash_v2_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    cu_q_ptr,
    seqused_k_ptr,
    block_table_ptr,
    tile_seq_ptr,
    tile_qoff_ptr,
    out_ptr,
    head_size,
    sm_scale_log2,
    q_per_kv,
    sq_t, sq_h,
    sk_b, sk_p, sk_h,
    sv_b, sv_p, sv_h,
    sbt_s,
    so_t, so_h,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
    HAS_D1: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_hq = tl.program_id(1).to(tl.int64)

    seq_idx = tl.load(tile_seq_ptr + pid_m).to(tl.int64)
    if seq_idx < 0:
        return

    q_tile_off = tl.load(tile_qoff_ptr + pid_m).to(tl.int64)
    q_seq_start = tl.load(cu_q_ptr + seq_idx).to(tl.int64)
    q_seq_end = tl.load(cu_q_ptr + seq_idx + 1).to(tl.int64)
    q_len = q_seq_end - q_seq_start
    kv_len = tl.load(seqused_k_ptr + seq_idx).to(tl.int64)
    if (q_len <= 0) | (kv_len <= 0):
        return

    is_causal = q_len == kv_len
    kv_head = pid_hq // q_per_kv

    offs_m = q_tile_off + tl.arange(0, BLOCK_M)
    m_valid = offs_m < q_len
    q_tok = q_seq_start + offs_m

    d0_offs = tl.arange(0, D0)
    d0_mask = d0_offs < head_size
    q0 = tl.load(
        q_ptr + q_tok[:, None] * sq_t + pid_hq * sq_h + d0_offs[None, :],
        mask=m_valid[:, None] & d0_mask[None, :],
        other=0.0,
    )
    if HAS_D1:
        d1_offs = D0 + tl.arange(0, D1)
        d1_mask = d1_offs < head_size
        q1 = tl.load(
            q_ptr + q_tok[:, None] * sq_t + pid_hq * sq_h + d1_offs[None, :],
            mask=m_valid[:, None] & d1_mask[None, :],
            other=0.0,
        )

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, D0], dtype=tl.float32)
    if HAS_D1:
        acc1 = tl.zeros([BLOCK_M, D1], dtype=tl.float32)

    kv_limit = tl.where(is_causal, tl.minimum(kv_len, q_tile_off + BLOCK_M), kv_len)
    n_base = tl.arange(0, BLOCK_N)
    q_dtype = q_ptr.dtype.element_ty

    for start_n in range(0, kv_limit, BLOCK_N):
        offs_n = start_n + n_base
        n_valid = offs_n < kv_len
        blk_log = offs_n // BLOCK_SIZE
        blk_off = offs_n % BLOCK_SIZE
        phys_blk = tl.load(block_table_ptr + seq_idx * sbt_s + blk_log, mask=n_valid, other=0).to(tl.int64)

        k_rows = k_cache_ptr + phys_blk[:, None] * sk_b + blk_off[:, None] * sk_p + kv_head * sk_h
        v_rows = v_cache_ptr + phys_blk[:, None] * sv_b + blk_off[:, None] * sv_p + kv_head * sv_h

        k0 = tl.load(k_rows + d0_offs[None, :], mask=n_valid[:, None] & d0_mask[None, :], other=0.0)
        qk = tl.dot(q0, tl.trans(k0))
        if HAS_D1:
            k1 = tl.load(k_rows + d1_offs[None, :], mask=n_valid[:, None] & d1_mask[None, :], other=0.0)
            qk += tl.dot(q1, tl.trans(k1))

        qk = tl.where(n_valid[None, :], qk * sm_scale_log2, float("-inf"))
        if is_causal:
            qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, float("-inf"))

        row_max = tl.max(qk, axis=1)
        m_ij = tl.maximum(m_i, row_max)
        m_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.math.exp2(qk - m_safe[:, None])
        alpha = tl.math.exp2(tl.where(m_i == float("-inf"), 0.0, m_i - m_safe))
        l_i = l_i * alpha + tl.sum(p, axis=1)

        p_bf = p.to(q_dtype)
        v0 = tl.load(v_rows + d0_offs[None, :], mask=n_valid[:, None] & d0_mask[None, :], other=0.0)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, v0)
        if HAS_D1:
            v1 = tl.load(v_rows + d1_offs[None, :], mask=n_valid[:, None] & d1_mask[None, :], other=0.0)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, v1)
        m_i = m_ij

    inv_l = 1.0 / tl.where(l_i > 0.0, l_i, 1.0)
    out0 = (acc0 * inv_l[:, None]).to(q_dtype)
    tl.store(
        out_ptr + q_tok[:, None] * so_t + pid_hq * so_h + d0_offs[None, :],
        out0,
        mask=m_valid[:, None] & d0_mask[None, :],
    )
    if HAS_D1:
        out1 = (acc1 * inv_l[:, None]).to(q_dtype)
        tl.store(
            out_ptr + q_tok[:, None] * so_t + pid_hq * so_h + d1_offs[None, :],
            out1,
            mask=m_valid[:, None] & d1_mask[None, :],
        )


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        seqused_k: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, num_q_heads, head_size = q.shape
        if num_tokens == 0:
            return torch.empty_like(q)
        block_size = k_cache.shape[1]
        num_kv_heads = k_cache.shape[2]
        q_per_kv = num_q_heads // num_kv_heads
        num_seqs = seqused_k.shape[0]

        if head_size <= 64:
            d0, d1, has_d1 = 64, 16, False
        elif head_size <= 128:
            d0, d1, has_d1 = 128, 16, False
        else:
            d0, d1, has_d1 = 128, 128, True

        sm_scale_log2 = (head_size ** (-0.5)) * 1.4426950408889634
        out = torch.empty_like(q)

        # Pure decode fast-path: num_tokens == num_seqs AND block_table has >= 4 blocks/seq
        # (Zero CPU-GPU sync: check tensor shapes only!)
        max_blks = block_table.shape[1]
        if num_tokens == num_seqs and max_blks * block_size >= 64:
            block_h = 16
            hg_per_kv = (q_per_kv + block_h - 1) // block_h
            base_ctas = num_seqs * num_kv_heads * hg_per_kv
            if base_ctas <= 32:
                num_splits = 8
            elif base_ctas <= 128:
                num_splits = 4
            else:
                num_splits = 2
            mid_out = torch.empty((num_tokens, num_q_heads, num_splits, head_size), dtype=torch.float32, device=q.device)
            mid_lse = torch.empty((num_tokens, num_q_heads, num_splits), dtype=torch.float32, device=q.device)
            _uattn_decode_gqa_split_stage1_kernel[(num_seqs, num_kv_heads * hg_per_kv, num_splits)](
                q, k_cache, v_cache,
                cu_seqlens_q, seqused_k, block_table,
                mid_out, mid_lse,
                head_size, sm_scale_log2, q_per_kv,
                q.stride(0), q.stride(1),
                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                block_table.stride(0),
                mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
                mid_lse.stride(0), mid_lse.stride(1),
                NUM_SPLITS=num_splits,
                BLOCK_SIZE=block_size,
                BLOCK_H=block_h,
                BLOCK_N=32,
                D0=d0,
                D1=d1,
                HAS_D1=has_d1,
                num_warps=4,
                num_stages=2,
            )
            _uattn_decode_split_reduce_kernel[(num_tokens, num_q_heads)](
                mid_out, mid_lse, out,
                head_size,
                mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
                mid_lse.stride(0), mid_lse.stride(1),
                out.stride(0), out.stride(1),
                NUM_SPLITS=num_splits,
                BLOCK_D=128,
                num_warps=2,
            )
            return out

        block_m = 64 if num_tokens >= num_seqs * 16 else 32
        block_n = 32
        max_tiles = (num_tokens // block_m) + num_seqs
        tile_seq = torch.empty((max_tiles,), dtype=torch.int32, device=q.device)
        tile_qoff = torch.empty((max_tiles,), dtype=torch.int32, device=q.device)
        _uattn_build_tile_map_v2_kernel[(1,)](
            cu_seqlens_q, tile_seq, tile_qoff,
            num_seqs, max_tiles,
            BLOCK_M=block_m,
            num_warps=4,
        )
        _uattn_paged_flash_v2_kernel[(max_tiles, num_q_heads)](
            q, k_cache, v_cache,
            cu_seqlens_q, seqused_k, block_table,
            tile_seq, tile_qoff, out,
            head_size, sm_scale_log2, q_per_kv,
            q.stride(0), q.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            block_table.stride(0),
            out.stride(0), out.stride(1),
            BLOCK_SIZE=block_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            D0=d0,
            D1=d1,
            HAS_D1=has_d1,
            num_warps=4,
            num_stages=2,
        )
        return out
