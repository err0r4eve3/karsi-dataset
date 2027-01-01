# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM, monotonic physical thresholds).
import torch
import torch.nn as nn
import triton
import triton.language as tl

# --- Specialist v0 (os-t0-base-paged_attention_decode-glm-r1-s0006) ---
@triton.jit
def spec_v0_paged_decode_attn(
    q_ptr, k_ptr, v_ptr, bt_ptr, sl_ptr, o_ptr,
    stride_qs, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kc, stride_kt, stride_ke,
    stride_vb, stride_vh, stride_vd, stride_vt,
    stride_os, stride_oh, stride_od,
    stride_bts,
    scale,
    NQ_PER_KV,
    HS: tl.constexpr, BS: tl.constexpr, KD4: tl.constexpr,
    BLOCK_N: tl.constexpr, BT_COLS: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    head = tl.program_id(1)
    kvh = (head // NQ_PER_KV).to(tl.int64)
    ctx = tl.load(sl_ptr + seq_idx).to(tl.int32)
    offs_j = tl.arange(0, HS)
    j_hi = offs_j // KD4
    j_lo = offs_j % KD4
    k_head_off = j_hi * stride_kc + j_lo * stride_ke
    q = tl.load(q_ptr + seq_idx * stride_qs + head * stride_qh + offs_j * stride_qd).to(tl.float32) * scale
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HS], dtype=tl.float32)
    for start in range(0, ctx, BLOCK_N):
        offs_p = start + tl.arange(0, BLOCK_N)
        pmask = offs_p < ctx
        col = offs_p // BS
        lmask = pmask & (col < BT_COLS)
        b = tl.load(bt_ptr + seq_idx * stride_bts + col, mask=lmask, other=0).to(tl.int64)
        toks = (offs_p % BS).to(tl.int64)
        koff = b * stride_kb + kvh * stride_kh + toks * stride_kt
        k = tl.load(
            k_ptr + koff[:, None] + k_head_off[None, :],
            mask=lmask[:, None], other=0.0,
        ).to(tl.float32)
        s = tl.sum(q[None, :] * k, axis=1)
        s = tl.where(lmask, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        voff = b * stride_vb + kvh * stride_vh + toks * stride_vt
        v = tl.load(
            v_ptr + voff[:, None] + offs_j[None, :] * stride_vd,
            mask=lmask[:, None], other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = (acc / l_safe).to(o_ptr.dtype.element_ty)
    tl.store(o_ptr + seq_idx * stride_os + head * stride_oh + offs_j * stride_od, out)


@triton.jit
def spec_v0_paged_decode_attn_split(
    q_ptr, k_ptr, v_ptr, bt_ptr, sl_ptr, sc_ptr,
    stride_qs, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kc, stride_kt, stride_ke,
    stride_vb, stride_vh, stride_vd, stride_vt,
    stride_bts,
    stride_ss, stride_sh, stride_sp,
    scale, NQ_PER_KV,
    HS: tl.constexpr, BS: tl.constexpr, KD4: tl.constexpr,
    BLOCK_N: tl.constexpr, BT_COLS: tl.constexpr, SPLITS: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    kvh = (head // NQ_PER_KV).to(tl.int64)
    ctx = tl.load(sl_ptr + seq_idx).to(tl.int32)
    chunk = (ctx + SPLITS - 1) // SPLITS
    start = split * chunk
    end = tl.minimum(start + chunk, ctx)
    offs_j = tl.arange(0, HS)
    j_hi = offs_j // KD4
    j_lo = offs_j % KD4
    k_head_off = j_hi * stride_kc + j_lo * stride_ke
    q = tl.load(q_ptr + seq_idx * stride_qs + head * stride_qh + offs_j * stride_qd).to(tl.float32) * scale
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HS], dtype=tl.float32)
    for p0 in range(start, end, BLOCK_N):
        offs_p = p0 + tl.arange(0, BLOCK_N)
        pmask = offs_p < end
        col = offs_p // BS
        lmask = pmask & (col < BT_COLS)
        b = tl.load(bt_ptr + seq_idx * stride_bts + col, mask=lmask, other=0).to(tl.int64)
        toks = (offs_p % BS).to(tl.int64)
        koff = b * stride_kb + kvh * stride_kh + toks * stride_kt
        k = tl.load(k_ptr + koff[:, None] + k_head_off[None, :], mask=lmask[:, None], other=0.0).to(tl.float32)
        s = tl.sum(q[None, :] * k, axis=1)
        s = tl.where(lmask, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        voff = b * stride_vb + kvh * stride_vh + toks * stride_vt
        v = tl.load(v_ptr + offs_j[:, None] * stride_vd + voff[None, :], mask=lmask[None, :], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[None, :] * v, axis=1)
        m_i = m_new
    sbase = seq_idx * stride_ss + head * stride_sh + split * stride_sp
    tl.store(sc_ptr + sbase, m_i)
    tl.store(sc_ptr + sbase + 1, l_i)
    tl.store(sc_ptr + sbase + 2 + offs_j, acc)


@triton.jit
def spec_v0_paged_decode_attn_combine(
    sc_ptr, o_ptr,
    stride_ss, stride_sh, stride_sp,
    stride_os, stride_oh, stride_od,
    HS: tl.constexpr, SPLITS: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    head = tl.program_id(1)
    offs_s = tl.arange(0, SPLITS)
    offs_j = tl.arange(0, HS)
    base = seq_idx * stride_ss + head * stride_sh + offs_s * stride_sp
    m = tl.load(sc_ptr + base)
    l = tl.load(sc_ptr + base + 1)
    M = tl.max(m, axis=0)
    w = tl.where(m > -float("inf"), tl.exp(m - M), 0.0)
    l_tot = tl.sum(w * l, axis=0)
    acc = tl.load(sc_ptr + base[:, None] + 2 + offs_j[None, :])
    out = tl.sum(w[:, None] * acc, axis=0)
    l_safe = tl.where(l_tot > 0.0, l_tot, 1.0)
    out = (out / l_safe).to(o_ptr.dtype.element_ty)
    tl.store(o_ptr + seq_idx * stride_os + head * stride_oh + offs_j * stride_od, out)

class BucketVariant0Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, query: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, block_tables: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        (num_seqs, num_query_heads, head_size) = query.shape
        num_kv_heads = v_cache.shape[1]
        block_size = v_cache.shape[3]
        num_queries_per_kv = num_query_heads // num_kv_heads
        scale = head_size ** (-0.5)
        output = torch.empty_like(query)
        progs = num_seqs * num_query_heads
        if progs >= 768:
            spec_v0_paged_decode_attn[(num_seqs, num_query_heads)](
                query, k_cache, v_cache, block_tables, seq_lens, output,
                query.stride(0), query.stride(1), query.stride(2),
                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3), k_cache.stride(4),
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
                output.stride(0), output.stride(1), output.stride(2),
                block_tables.stride(0),
                scale, num_queries_per_kv,
                HS=head_size, BS=block_size, KD4=k_cache.shape[4],
                BLOCK_N=16, BT_COLS=block_tables.shape[1],
                num_warps=4, num_stages=1,
            )
            return output
        splits = 4 if progs >= 256 else 8
        scratch = torch.empty((num_seqs, num_query_heads, splits, head_size + 2), dtype=torch.float32, device=query.device)
        spec_v0_paged_decode_attn_split[(num_seqs, num_query_heads, splits)](
            query, k_cache, v_cache, block_tables, seq_lens, scratch,
            query.stride(0), query.stride(1), query.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3), k_cache.stride(4),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            block_tables.stride(0),
            scratch.stride(0), scratch.stride(1), scratch.stride(2),
            scale, num_queries_per_kv,
            HS=head_size, BS=block_size, KD4=k_cache.shape[4],
            BLOCK_N=16, BT_COLS=block_tables.shape[1], SPLITS=splits,
            num_warps=4, num_stages=1,
        )
        spec_v0_paged_decode_attn_combine[(num_seqs, num_query_heads)](
            scratch, output,
            scratch.stride(0), scratch.stride(1), scratch.stride(2),
            output.stride(0), output.stride(1), output.stride(2),
            HS=head_size, SPLITS=splits,
            num_warps=4, num_stages=1,
        )
        return output

# --- Specialist v1 (os-t0-base-paged_attention_decode-glm-r1-s0011) ---
@triton.jit
def spec_v1_paged_decode_attn(
    q_ptr, k_ptr, v_ptr, bt_ptr, sl_ptr, o_ptr,
    stride_qs, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kc, stride_kt, stride_ke,
    stride_vb, stride_vh, stride_vd, stride_vt,
    stride_os, stride_oh, stride_od,
    stride_bts,
    scale,
    NQ_PER_KV,
    HS: tl.constexpr, BS: tl.constexpr, KD4: tl.constexpr,
    BLOCK_N: tl.constexpr, BT_COLS: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    head = tl.program_id(1)
    kvh = (head // NQ_PER_KV).to(tl.int64)
    ctx = tl.load(sl_ptr + seq_idx).to(tl.int32)
    offs_j = tl.arange(0, HS)
    j_hi = offs_j // KD4
    j_lo = offs_j % KD4
    k_head_off = j_hi * stride_kc + j_lo * stride_ke
    q = tl.load(q_ptr + seq_idx * stride_qs + head * stride_qh + offs_j * stride_qd).to(tl.float32) * scale
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HS], dtype=tl.float32)
    for start in range(0, ctx, BLOCK_N):
        offs_p = start + tl.arange(0, BLOCK_N)
        pmask = offs_p < ctx
        col = offs_p // BS
        lmask = pmask & (col < BT_COLS)
        b = tl.load(bt_ptr + seq_idx * stride_bts + col, mask=lmask, other=0).to(tl.int64)
        toks = (offs_p % BS).to(tl.int64)
        koff = b * stride_kb + kvh * stride_kh + toks * stride_kt
        k = tl.load(
            k_ptr + koff[:, None] + k_head_off[None, :],
            mask=lmask[:, None], other=0.0,
        ).to(tl.float32)
        s = tl.sum(q[None, :] * k, axis=1)
        s = tl.where(lmask, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        voff = b * stride_vb + kvh * stride_vh + toks * stride_vt
        v = tl.load(
            v_ptr + voff[:, None] + offs_j[None, :] * stride_vd,
            mask=lmask[:, None], other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = (acc / l_safe).to(o_ptr.dtype.element_ty)
    tl.store(o_ptr + seq_idx * stride_os + head * stride_oh + offs_j * stride_od, out)


@triton.jit
def spec_v1_paged_decode_attn_split(
    q_ptr, k_ptr, v_ptr, bt_ptr, sl_ptr, sc_ptr,
    stride_qs, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kc, stride_kt, stride_ke,
    stride_vb, stride_vh, stride_vd, stride_vt,
    stride_bts,
    stride_ss, stride_sh, stride_sp,
    scale, NQ_PER_KV,
    HS: tl.constexpr, BS: tl.constexpr, KD4: tl.constexpr,
    BLOCK_N: tl.constexpr, BT_COLS: tl.constexpr, SPLITS: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    kvh = (head // NQ_PER_KV).to(tl.int64)
    ctx = tl.load(sl_ptr + seq_idx).to(tl.int32)
    chunk = (ctx + SPLITS - 1) // SPLITS
    start = split * chunk
    end = tl.minimum(start + chunk, ctx)
    offs_j = tl.arange(0, HS)
    j_hi = offs_j // KD4
    j_lo = offs_j % KD4
    k_head_off = j_hi * stride_kc + j_lo * stride_ke
    q = tl.load(q_ptr + seq_idx * stride_qs + head * stride_qh + offs_j * stride_qd).to(tl.float32) * scale
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HS], dtype=tl.float32)
    for p0 in range(start, end, BLOCK_N):
        offs_p = p0 + tl.arange(0, BLOCK_N)
        pmask = offs_p < end
        col = offs_p // BS
        lmask = pmask & (col < BT_COLS)
        b = tl.load(bt_ptr + seq_idx * stride_bts + col, mask=lmask, other=0).to(tl.int64)
        toks = (offs_p % BS).to(tl.int64)
        koff = b * stride_kb + kvh * stride_kh + toks * stride_kt
        k = tl.load(k_ptr + koff[:, None] + k_head_off[None, :], mask=lmask[:, None], other=0.0).to(tl.float32)
        s = tl.sum(q[None, :] * k, axis=1)
        s = tl.where(lmask, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        voff = b * stride_vb + kvh * stride_vh + toks * stride_vt
        v = tl.load(v_ptr + offs_j[:, None] * stride_vd + voff[None, :], mask=lmask[None, :], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[None, :] * v, axis=1)
        m_i = m_new
    sbase = seq_idx * stride_ss + head * stride_sh + split * stride_sp
    tl.store(sc_ptr + sbase, m_i)
    tl.store(sc_ptr + sbase + 1, l_i)
    tl.store(sc_ptr + sbase + 2 + offs_j, acc)


@triton.jit
def spec_v1_paged_decode_attn_combine(
    sc_ptr, o_ptr,
    stride_ss, stride_sh, stride_sp,
    stride_os, stride_oh, stride_od,
    HS: tl.constexpr, SPLITS: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    head = tl.program_id(1)
    offs_s = tl.arange(0, SPLITS)
    offs_j = tl.arange(0, HS)
    base = seq_idx * stride_ss + head * stride_sh + offs_s * stride_sp
    m = tl.load(sc_ptr + base)
    l = tl.load(sc_ptr + base + 1)
    M = tl.max(m, axis=0)
    w = tl.where(m > -float("inf"), tl.exp(m - M), 0.0)
    l_tot = tl.sum(w * l, axis=0)
    acc = tl.load(sc_ptr + base[:, None] + 2 + offs_j[None, :])
    out = tl.sum(w[:, None] * acc, axis=0)
    l_safe = tl.where(l_tot > 0.0, l_tot, 1.0)
    out = (out / l_safe).to(o_ptr.dtype.element_ty)
    tl.store(o_ptr + seq_idx * stride_os + head * stride_oh + offs_j * stride_od, out)


@triton.jit
def spec_v1_paged_decode_gqa_split(
    q_ptr, k_ptr, v_ptr, bt_ptr, sl_ptr, sc_ptr,
    stride_qs, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kc, stride_kt, stride_ke,
    stride_vb, stride_vh, stride_vd, stride_vt,
    stride_bts,
    stride_ss, stride_sh, stride_sp,
    scale, NQ_PER_KV,
    HS: tl.constexpr, BS: tl.constexpr, KD4: tl.constexpr, DT: tl.constexpr,
    BLOCK_N: tl.constexpr, BT_COLS: tl.constexpr, SPLITS: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    kvh64 = kvh.to(tl.int64)
    ctx = tl.load(sl_ptr + seq_idx).to(tl.int32)
    chunk = (ctx + SPLITS - 1) // SPLITS
    start = split * chunk
    end = tl.minimum(start + chunk, ctx)
    offs_m = tl.arange(0, 16)
    offs_j = tl.arange(0, HS)
    j_hi = offs_j // KD4
    j_lo = offs_j % KD4
    k_head_off = j_hi * stride_kc + j_lo * stride_ke
    mmask = offs_m < NQ_PER_KV
    q2 = tl.load(
        q_ptr + seq_idx * stride_qs + (kvh * NQ_PER_KV + offs_m)[:, None] * stride_qh + offs_j[None, :] * stride_qd,
        mask=mmask[:, None], other=0.0,
    ).to(DT)
    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, HS], dtype=tl.float32)
    for p0 in range(start, end, BLOCK_N):
        offs_p = p0 + tl.arange(0, BLOCK_N)
        pmask = offs_p < end
        col = offs_p // BS
        lmask = pmask & (col < BT_COLS)
        b = tl.load(bt_ptr + seq_idx * stride_bts + col, mask=lmask, other=0).to(tl.int64)
        toks = (offs_p % BS).to(tl.int64)
        koff = b * stride_kb + kvh64 * stride_kh + toks * stride_kt
        k = tl.load(k_ptr + koff[:, None] + k_head_off[None, :], mask=lmask[:, None], other=0.0).to(DT)
        s = tl.dot(q2, tl.trans(k)) * scale
        s = tl.where(lmask[None, :], s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        voff = b * stride_vb + kvh64 * stride_vh + toks * stride_vt
        v = tl.load(v_ptr + voff[:, None] + offs_j[None, :] * stride_vd, mask=lmask[:, None], other=0.0).to(DT)
        acc = acc * alpha[:, None] + tl.dot(p.to(DT), v)
        m_i = m_new
    sbase = seq_idx * stride_ss + (kvh * NQ_PER_KV) * stride_sh + split * stride_sp
    tl.store(sc_ptr + sbase + offs_m * stride_sh, m_i, mask=mmask)
    tl.store(sc_ptr + sbase + offs_m * stride_sh + 1, l_i, mask=mmask)
    tl.store(sc_ptr + sbase + offs_m[:, None] * stride_sh + 2 + offs_j[None, :], acc, mask=mmask[:, None])


class BucketVariant1Model(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, query: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, block_tables: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        (num_seqs, num_query_heads, head_size) = query.shape
        num_kv_heads = v_cache.shape[1]
        block_size = v_cache.shape[3]
        num_queries_per_kv = num_query_heads // num_kv_heads
        scale = head_size ** (-0.5)
        output = torch.empty_like(query)
        progs = num_seqs * num_query_heads
        if progs >= 768:
            spec_v1_paged_decode_attn[(num_seqs, num_query_heads)](
                query, k_cache, v_cache, block_tables, seq_lens, output,
                query.stride(0), query.stride(1), query.stride(2),
                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3), k_cache.stride(4),
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
                output.stride(0), output.stride(1), output.stride(2),
                block_tables.stride(0),
                scale, num_queries_per_kv,
                HS=head_size, BS=block_size, KD4=k_cache.shape[4],
                BLOCK_N=16, BT_COLS=block_tables.shape[1],
                num_warps=4, num_stages=1,
            )
            return output
        kv_progs = num_seqs * num_kv_heads
        use_gqa = 1 < num_queries_per_kv <= 16
        if use_gqa:
            splits = 8 if kv_progs <= 64 else 4
        else:
            splits = 4 if progs >= 256 else 8
        scratch = torch.empty((num_seqs, num_query_heads, splits, head_size + 2), dtype=torch.float32, device=query.device)
        if use_gqa:
            dt = tl.bfloat16 if k_cache.dtype == torch.bfloat16 else tl.float16
            spec_v1_paged_decode_gqa_split[(num_seqs, num_kv_heads, splits)](
                query, k_cache, v_cache, block_tables, seq_lens, scratch,
                query.stride(0), query.stride(1), query.stride(2),
                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3), k_cache.stride(4),
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
                block_tables.stride(0),
                scratch.stride(0), scratch.stride(1), scratch.stride(2),
                scale, num_queries_per_kv,
                HS=head_size, BS=block_size, KD4=k_cache.shape[4], DT=dt,
                BLOCK_N=16, BT_COLS=block_tables.shape[1], SPLITS=splits,
                num_warps=4, num_stages=1,
            )
        else:
            spec_v1_paged_decode_attn_split[(num_seqs, num_query_heads, splits)](
                query, k_cache, v_cache, block_tables, seq_lens, scratch,
                query.stride(0), query.stride(1), query.stride(2),
                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3), k_cache.stride(4),
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
                block_tables.stride(0),
                scratch.stride(0), scratch.stride(1), scratch.stride(2),
                scale, num_queries_per_kv,
                HS=head_size, BS=block_size, KD4=k_cache.shape[4],
                BLOCK_N=16, BT_COLS=block_tables.shape[1], SPLITS=splits,
                num_warps=4, num_stages=1,
            )
        spec_v1_paged_decode_attn_combine[(num_seqs, num_query_heads)](
            scratch, output,
            scratch.stride(0), scratch.stride(1), scratch.stride(2),
            output.stride(0), output.stride(1), output.stride(2),
            HS=head_size, SPLITS=splits,
            num_warps=4, num_stages=1,
        )
        return output

BUCKET_NUMEL_THRESHOLDS = (
    (600086, 0),
    (35144338, 1),
)

def select_bucket_slot(args, kwargs) -> int:
    numel = 0
    for a in args:
        if torch.is_tensor(a):
            numel += a.numel()
    if kwargs:
        for a in kwargs.values():
            if torch.is_tensor(a):
                numel += a.numel()
    if numel <= 600086:
        return 0
    if numel <= 35144338:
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
