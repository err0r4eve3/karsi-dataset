# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM, monotonic physical thresholds).
import torch
import torch.nn as nn
import math
import triton
import triton.language as tl

# --- Specialist v0 (muse_swa_qknorm_gated_decode-long1800_r1-s0023) ---
@triton.jit
def spec_v0_muse_gqa_decode_fused_kernel(
    q_ptr, k_ptr, v_ptr, seqlens_ptr, gate_ptr, out_ptr,
    part_acc_ptr, part_m_ptr, part_l_ptr, cnt_ptr,
    B, H_q, H_kv, S, splits, groups,
    WINDOW: tl.constexpr,
    EPS: tl.constexpr,
    QSCALE_LOG2E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    pid_g = tl.program_id(0)
    s = tl.program_id(1)
    b = pid_g // H_kv
    hkv = pid_g % H_kv
    head_base = hkv * groups

    L = tl.load(seqlens_ptr + b).to(tl.int32)
    start = tl.maximum(L - WINDOW, 0)
    end = L
    valid_len = end - start
    n_tiles = (valid_len + BLOCK_N - 1) // BLOCK_N

    offs_d = tl.arange(0, D)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < groups
    q_heads = head_base + offs_m

    if s < n_tiles:
        q_ptrs = q_ptr + (b * H_q + q_heads)[:, None] * D + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        q32 = q.to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q32 * q32, axis=1) / D + EPS) * QSCALE_LOG2E
        q_inv = tl.where(mask_m, q_inv, 0.0)

        k_base = k_ptr + (b * S * H_kv + hkv) * D
        v_base = v_ptr + (b * S * H_kv + hkv) * D
        kv_stride = H_kv * D

        m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)

        n_local = (n_tiles - s + splits - 1) // splits
        t_base = start + s * BLOCK_N
        t_step = splits * BLOCK_N
        for i in range(n_local):
            t0 = t_base + i * t_step
            offs_n = t0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end
            row_offs = offs_n[:, None] * kv_stride
            k = tl.load(k_base + row_offs + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_base + row_offs + offs_d[None, :], mask=mask_n[:, None], other=0.0)

            inv_k = tl.rsqrt(tl.sum(k.to(tl.float32) * k.to(tl.float32), axis=1) / D + EPS)

            sc = tl.dot(q, tl.trans(k))
            sc = sc * (q_inv[:, None] * inv_k[None, :])
            sc = tl.where(mask_n[None, :], sc, -1.0e30)

            m_new = tl.maximum(m_i, tl.max(sc, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(sc - m_new[:, None])
            p_bf = p.to(tl.bfloat16)

            l_i = l_i * alpha + tl.sum(p_bf.to(tl.float32), axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_bf, v)
            m_i = m_new

        idx_m = (b * H_q + q_heads) * splits + s
        tl.store(part_m_ptr + idx_m, m_i, mask=mask_m, cache_modifier=".cg")
        tl.store(part_l_ptr + idx_m, l_i, mask=mask_m, cache_modifier=".cg")
        acc_ptrs = part_acc_ptr + idx_m[:, None] * D + offs_d[None, :]
        tl.store(acc_ptrs, acc, mask=mask_m[:, None], cache_modifier=".cg")

    tl.debug_barrier()
    old = tl.atomic_add(cnt_ptr + pid_g, 1, sem="acq_rel")
    if old == splits - 1:
        n_active = tl.minimum(n_tiles, splits)
        m_run = tl.full([BLOCK_M], -1.0e30, tl.float32)
        l_run = tl.zeros([BLOCK_M], tl.float32)
        acc_r = tl.zeros([BLOCK_M, D], tl.float32)
        row_base = (b * H_q + q_heads) * splits
        for j in range(n_active):
            pm = tl.load(part_m_ptr + row_base + j, mask=mask_m, other=-1.0e30, cache_modifier=".cg")
            pl = tl.load(part_l_ptr + row_base + j, mask=mask_m, other=0.0, cache_modifier=".cg")
            pa = tl.load(
                part_acc_ptr + (row_base + j)[:, None] * D + offs_d[None, :],
                mask=mask_m[:, None],
                other=0.0,
                cache_modifier=".cg",
            )
            m_new = tl.maximum(m_run, pm)
            w_run = tl.exp2(m_run - m_new)
            w_j = tl.exp2(pm - m_new)
            acc_r = acc_r * w_run[:, None] + pa * w_j[:, None]
            l_run = l_run * w_run + pl * w_j
            m_run = m_new

        inv_l = tl.where(l_run > 0.0, 1.0 / l_run, 0.0)
        ctx = acc_r * inv_l[:, None]
        out_row = (b * H_q + q_heads)[:, None] * D + offs_d[None, :]
        g = tl.load(gate_ptr + out_row, mask=mask_m[:, None], other=0.0).to(tl.float32)
        out = ctx * tl.sigmoid(g)
        tl.store(out_ptr + out_row, out.to(tl.bfloat16), mask=mask_m[:, None])
        tl.atomic_xchg(cnt_ptr + pid_g, 0)


class BucketVariant0Model(nn.Module):
    """Meta Muse-Glimmer style 16:1 GQA sliding-window decode attention
    with weightless QK-RMSNorm, extra_query_scale, and sigmoid attention output gate.
    """
    def __init__(
        self,
        num_heads: int = 32,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        window_size: int = 2048,
        extra_query_scale: float = 1.15,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.window_size = window_size
        self.extra_query_scale = extra_query_scale
        self.rms_eps = rms_eps
        self._buf_cache = {}
        self._cnt_cache = {}

    def forward(
        self,
        q: torch.Tensor,              # [B, H_q, D] bf16
        k_cache: torch.Tensor,        # [B, S, H_kv, D] bf16
        v_cache: torch.Tensor,        # [B, S, H_kv, D] bf16
        cache_seqlens: torch.Tensor,  # [B] int32, each in [1, S]
        attn_gate: torch.Tensor,      # [B, H_q * D] bf16
    ) -> torch.Tensor:
        bsz, h_q, d = q.shape
        _, max_s, h_kv, _ = k_cache.shape
        groups = h_q // h_kv
        W = int(self.window_size)
        eps = float(self.rms_eps)
        qscale_log2e = float(self.extra_query_scale) * 1.4426950408889634 / math.sqrt(d)

        BLOCK_M = max(16, triton.next_power_of_2(groups))
        BLOCK_N = 16

        base = bsz * h_kv
        max_tiles = (min(max_s, W) + BLOCK_N - 1) // BLOCK_N
        target = 192 if base > 4 else 64
        splits = max(1, (target + base - 1) // base)
        splits = int(min(splits, max_tiles))

        device = q.device
        key = (bsz, h_q, splits, d, str(device))
        bufs = self._buf_cache.get(key)
        if bufs is None:
            part_acc = torch.empty((bsz, h_q, splits, d), device=device, dtype=torch.float32)
            part_m = torch.empty((bsz, h_q, splits), device=device, dtype=torch.float32)
            part_l = torch.empty((bsz, h_q, splits), device=device, dtype=torch.float32)
            bufs = (part_acc, part_m, part_l)
            self._buf_cache[key] = bufs
        part_acc, part_m, part_l = bufs

        cnt = self._cnt_cache.get((base, str(device)))
        if cnt is None:
            cnt = torch.zeros(base, device=device, dtype=torch.int32)
            self._cnt_cache[(base, str(device))] = cnt

        out = torch.empty((bsz, h_q * d), device=device, dtype=q.dtype)

        grid1 = (base, splits)
        spec_v0_muse_gqa_decode_fused_kernel[grid1](
            q, k_cache, v_cache, cache_seqlens, attn_gate, out,
            part_acc, part_m, part_l, cnt,
            bsz, h_q, h_kv, max_s, splits, groups,
            WINDOW=W, EPS=eps, QSCALE_LOG2E=qscale_log2e,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, D=d,
            num_warps=4, num_stages=1,
        )
        return out

# --- Specialist v1 (muse_swa_qknorm_gated_decode-long1800_r1-s0024) ---
@triton.jit
def spec_v1_muse_gqa_decode_split_kernel(
    q_ptr, k_ptr, v_ptr, seqlens_ptr,
    part_acc_ptr, part_m_ptr, part_l_ptr,
    B, H_q, H_kv, S, splits, groups,
    WINDOW: tl.constexpr,
    EPS: tl.constexpr,
    QSCALE_LOG2E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    pid_g = tl.program_id(0)
    s = tl.program_id(1)
    b = pid_g // H_kv
    hkv = pid_g % H_kv
    head_base = hkv * groups

    L = tl.load(seqlens_ptr + b).to(tl.int32)
    start = tl.maximum(L - WINDOW, 0)
    end = L
    valid_len = end - start
    n_tiles = (valid_len + BLOCK_N - 1) // BLOCK_N

    if s < n_tiles:
        offs_d = tl.arange(0, D)
        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < groups
        q_heads = head_base + offs_m

        q_ptrs = q_ptr + (b * H_q + q_heads)[:, None] * D + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        q32 = q.to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q32 * q32, axis=1) / D + EPS) * QSCALE_LOG2E
        q_inv = tl.where(mask_m, q_inv, 0.0)

        k_base = k_ptr + (b * S * H_kv + hkv) * D
        v_base = v_ptr + (b * S * H_kv + hkv) * D
        kv_stride = H_kv * D

        m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)

        n_local = (n_tiles - s + splits - 1) // splits
        t_base = start + s * BLOCK_N
        t_step = splits * BLOCK_N
        for i in range(n_local):
            t0 = t_base + i * t_step
            offs_n = t0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end
            row_offs = offs_n[:, None] * kv_stride
            k = tl.load(k_base + row_offs + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_base + row_offs + offs_d[None, :], mask=mask_n[:, None], other=0.0)

            inv_k = tl.rsqrt(tl.sum(k.to(tl.float32) * k.to(tl.float32), axis=1) / D + EPS)

            sc = tl.dot(q, tl.trans(k))
            sc = sc * (q_inv[:, None] * inv_k[None, :])
            sc = tl.where(mask_n[None, :], sc, -1.0e30)

            m_new = tl.maximum(m_i, tl.max(sc, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(sc - m_new[:, None])
            p_bf = p.to(tl.bfloat16)

            l_i = l_i * alpha + tl.sum(p_bf.to(tl.float32), axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_bf, v)
            m_i = m_new

        idx_m = (b * H_q + q_heads) * splits + s
        tl.store(part_m_ptr + idx_m, m_i, mask=mask_m)
        tl.store(part_l_ptr + idx_m, l_i, mask=mask_m)
        acc_ptrs = part_acc_ptr + idx_m[:, None] * D + offs_d[None, :]
        tl.store(acc_ptrs, acc, mask=mask_m[:, None])


@triton.jit
def spec_v1_muse_gqa_decode_reduce_kernel(
    part_acc_ptr, part_m_ptr, part_l_ptr,
    gate_ptr, out_ptr, seqlens_ptr,
    H_q, splits,
    WINDOW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CHUNK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    D_SPLITS: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    dc = pid % D_SPLITS
    qpid = pid // D_SPLITS
    b = qpid // H_q
    hq = qpid % H_q

    L = tl.load(seqlens_ptr + b).to(tl.int32)
    start = tl.maximum(L - WINDOW, 0)
    valid_len = L - start
    n_tiles = (valid_len + BLOCK_N - 1) // BLOCK_N
    n_active = tl.minimum(n_tiles, splits)

    offs_d = dc * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_c = tl.arange(0, CHUNK_S)
    base = (b * H_q + hq) * splits

    m_run = tl.full([1], -1.0e30, tl.float32)
    l_run = tl.zeros([1], tl.float32)
    acc = tl.zeros([BLOCK_D], tl.float32)

    n_chunks = (n_active + CHUNK_S - 1) // CHUNK_S
    for c in range(n_chunks):
        s_offs = c * CHUNK_S + offs_c
        mask_s = s_offs < n_active
        m_c = tl.load(part_m_ptr + base + s_offs, mask=mask_s, other=-1.0e30)
        l_c = tl.load(part_l_ptr + base + s_offs, mask=mask_s, other=0.0)
        a_c = tl.load(
            part_acc_ptr + (base + s_offs[:, None]) * D + offs_d[None, :],
            mask=mask_s[:, None],
            other=0.0,
        )
        m_c_max = tl.max(m_c, axis=0)
        m_new = tl.maximum(m_run, m_c_max)
        w_run = tl.exp2(m_run - m_new)
        w_c = tl.where(mask_s, tl.exp2(m_c - m_new), 0.0)
        acc = acc * w_run + tl.sum(w_c[:, None] * a_c, axis=0)
        l_run = l_run * w_run + tl.sum(w_c * l_c, axis=0)
        m_run = m_new

    inv_l = tl.where(l_run > 0.0, 1.0 / l_run, 0.0)
    ctx = acc * inv_l
    g = tl.load(gate_ptr + (b * H_q + hq) * D + offs_d).to(tl.float32)
    out = ctx * tl.sigmoid(g)
    tl.store(out_ptr + (b * H_q + hq) * D + offs_d, out.to(tl.bfloat16))


@triton.jit
def spec_v1_muse_gqa_decode_fused_kernel(
    q_ptr, k_ptr, v_ptr, seqlens_ptr, gate_ptr, out_ptr,
    part_acc_ptr, part_m_ptr, part_l_ptr, cnt_ptr,
    B, H_q, H_kv, S, splits, groups,
    WINDOW: tl.constexpr,
    EPS: tl.constexpr,
    QSCALE_LOG2E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    pid_g = tl.program_id(0)
    s = tl.program_id(1)
    b = pid_g // H_kv
    hkv = pid_g % H_kv
    head_base = hkv * groups

    L = tl.load(seqlens_ptr + b).to(tl.int32)
    start = tl.maximum(L - WINDOW, 0)
    end = L
    valid_len = end - start
    n_tiles = (valid_len + BLOCK_N - 1) // BLOCK_N

    offs_d = tl.arange(0, D)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < groups
    q_heads = head_base + offs_m

    if s < n_tiles:
        q_ptrs = q_ptr + (b * H_q + q_heads)[:, None] * D + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        q32 = q.to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q32 * q32, axis=1) / D + EPS) * QSCALE_LOG2E
        q_inv = tl.where(mask_m, q_inv, 0.0)

        k_base = k_ptr + (b * S * H_kv + hkv) * D
        v_base = v_ptr + (b * S * H_kv + hkv) * D
        kv_stride = H_kv * D

        m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)

        n_local = (n_tiles - s + splits - 1) // splits
        t_base = start + s * BLOCK_N
        t_step = splits * BLOCK_N
        for i in range(n_local):
            t0 = t_base + i * t_step
            offs_n = t0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end
            row_offs = offs_n[:, None] * kv_stride
            k = tl.load(k_base + row_offs + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_base + row_offs + offs_d[None, :], mask=mask_n[:, None], other=0.0)

            inv_k = tl.rsqrt(tl.sum(k.to(tl.float32) * k.to(tl.float32), axis=1) / D + EPS)

            sc = tl.dot(q, tl.trans(k))
            sc = sc * (q_inv[:, None] * inv_k[None, :])
            sc = tl.where(mask_n[None, :], sc, -1.0e30)

            m_new = tl.maximum(m_i, tl.max(sc, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(sc - m_new[:, None])
            p_bf = p.to(tl.bfloat16)

            l_i = l_i * alpha + tl.sum(p_bf.to(tl.float32), axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_bf, v)
            m_i = m_new

        idx_m = (b * H_q + q_heads) * splits + s
        tl.store(part_m_ptr + idx_m, m_i, mask=mask_m, cache_modifier=".cg")
        tl.store(part_l_ptr + idx_m, l_i, mask=mask_m, cache_modifier=".cg")
        acc_ptrs = part_acc_ptr + idx_m[:, None] * D + offs_d[None, :]
        tl.store(acc_ptrs, acc, mask=mask_m[:, None], cache_modifier=".cg")

    tl.debug_barrier()
    old = tl.atomic_add(cnt_ptr + pid_g, 1, sem="acq_rel")
    if old == splits - 1:
        n_active = tl.minimum(n_tiles, splits)
        m_run = tl.full([BLOCK_M], -1.0e30, tl.float32)
        l_run = tl.zeros([BLOCK_M], tl.float32)
        acc_r = tl.zeros([BLOCK_M, D], tl.float32)
        row_base = (b * H_q + q_heads) * splits
        for j in range(n_active):
            pm = tl.load(part_m_ptr + row_base + j, mask=mask_m, other=-1.0e30, cache_modifier=".cg")
            pl = tl.load(part_l_ptr + row_base + j, mask=mask_m, other=0.0, cache_modifier=".cg")
            pa = tl.load(
                part_acc_ptr + (row_base + j)[:, None] * D + offs_d[None, :],
                mask=mask_m[:, None],
                other=0.0,
                cache_modifier=".cg",
            )
            m_new = tl.maximum(m_run, pm)
            w_run = tl.exp2(m_run - m_new)
            w_j = tl.exp2(pm - m_new)
            acc_r = acc_r * w_run[:, None] + pa * w_j[:, None]
            l_run = l_run * w_run + pl * w_j
            m_run = m_new

        inv_l = tl.where(l_run > 0.0, 1.0 / l_run, 0.0)
        ctx = acc_r * inv_l[:, None]
        out_row = (b * H_q + q_heads)[:, None] * D + offs_d[None, :]
        g = tl.load(gate_ptr + out_row, mask=mask_m[:, None], other=0.0).to(tl.float32)
        out = ctx * tl.sigmoid(g)
        tl.store(out_ptr + out_row, out.to(tl.bfloat16), mask=mask_m[:, None])
        tl.atomic_xchg(cnt_ptr + pid_g, 0)


class BucketVariant1Model(nn.Module):
    """Meta Muse-Glimmer style 16:1 GQA sliding-window decode attention
    with weightless QK-RMSNorm, extra_query_scale, and sigmoid attention output gate.
    """
    def __init__(
        self,
        num_heads: int = 32,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        window_size: int = 2048,
        extra_query_scale: float = 1.15,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.window_size = window_size
        self.extra_query_scale = extra_query_scale
        self.rms_eps = rms_eps
        self._buf_cache = {}
        self._cnt_cache = {}

    def forward(
        self,
        q: torch.Tensor,              # [B, H_q, D] bf16
        k_cache: torch.Tensor,        # [B, S, H_kv, D] bf16
        v_cache: torch.Tensor,        # [B, S, H_kv, D] bf16
        cache_seqlens: torch.Tensor,  # [B] int32, each in [1, S]
        attn_gate: torch.Tensor,      # [B, H_q * D] bf16
    ) -> torch.Tensor:
        bsz, h_q, d = q.shape
        _, max_s, h_kv, _ = k_cache.shape
        groups = h_q // h_kv
        W = int(self.window_size)
        eps = float(self.rms_eps)
        qscale_log2e = float(self.extra_query_scale) * 1.4426950408889634 / math.sqrt(d)

        BLOCK_M = max(16, triton.next_power_of_2(groups))
        BLOCK_N = 16

        base = bsz * h_kv
        max_tiles = (min(max_s, W) + BLOCK_N - 1) // BLOCK_N
        splits = max(1, (192 + base - 1) // base)
        splits = int(min(splits, max_tiles))

        device = q.device
        key = (bsz, h_q, splits, d)
        bufs = self._buf_cache.get(key)
        if bufs is None:
            part_acc = torch.empty((bsz, h_q, splits, d), device=device, dtype=torch.float32)
            part_m = torch.empty((bsz, h_q, splits), device=device, dtype=torch.float32)
            part_l = torch.empty((bsz, h_q, splits), device=device, dtype=torch.float32)
            bufs = (part_acc, part_m, part_l)
            self._buf_cache[key] = bufs
        part_acc, part_m, part_l = bufs
        out = torch.empty((bsz, h_q * d), device=device, dtype=q.dtype)

        if base >= 16:
            cnt = self._cnt_cache.get(base)
            if cnt is None:
                cnt = torch.zeros(base, device=device, dtype=torch.int32)
                self._cnt_cache[base] = cnt
            grid1 = (base, splits)
            spec_v1_muse_gqa_decode_fused_kernel[grid1](
                q, k_cache, v_cache, cache_seqlens, attn_gate, out,
                part_acc, part_m, part_l, cnt,
                bsz, h_q, h_kv, max_s, splits, groups,
                WINDOW=W, EPS=eps, QSCALE_LOG2E=qscale_log2e,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, D=d,
                num_warps=4, num_stages=1,
            )
        else:
            CHUNK_S = int(min(32, max(1, triton.next_power_of_2(splits))))
            grid1 = (base, splits)
            spec_v1_muse_gqa_decode_split_kernel[grid1](
                q, k_cache, v_cache, cache_seqlens,
                part_acc, part_m, part_l,
                bsz, h_q, h_kv, max_s, splits, groups,
                WINDOW=W, EPS=eps, QSCALE_LOG2E=qscale_log2e,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, D=d,
                num_warps=4, num_stages=1,
            )
            grid2 = (bsz * h_q,)
            spec_v1_muse_gqa_decode_reduce_kernel[grid2](
                part_acc, part_m, part_l, attn_gate, out, cache_seqlens,
                h_q, splits,
                WINDOW=W, BLOCK_N=BLOCK_N, CHUNK_S=CHUNK_S, BLOCK_D=d,
                D_SPLITS=1, D=d,
                num_warps=4, num_stages=1,
            )
        return out

# --- Specialist v2 (muse_swa_qknorm_gated_decode-long1800_r1-s0012) ---
@triton.jit
def spec_v2_muse_gqa_decode_split_kernel(
    q_ptr, k_ptr, v_ptr, seqlens_ptr,
    part_acc_ptr, part_m_ptr, part_l_ptr,
    B, H_q, H_kv, S, splits, groups,
    WINDOW: tl.constexpr,
    EPS: tl.constexpr,
    QSCALE_LOG2E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    pid_g = tl.program_id(0)
    s = tl.program_id(1)
    b = pid_g // H_kv
    hkv = pid_g % H_kv
    head_base = hkv * groups

    L = tl.load(seqlens_ptr + b).to(tl.int32)
    start = tl.maximum(L - WINDOW, 0)
    end = L
    valid_len = end - start
    n_tiles = (valid_len + BLOCK_N - 1) // BLOCK_N

    if s < n_tiles:
        offs_d = tl.arange(0, D)
        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < groups
        q_heads = head_base + offs_m

        q_ptrs = q_ptr + (b * H_q + q_heads)[:, None] * D + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        q32 = q.to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q32 * q32, axis=1) / D + EPS) * QSCALE_LOG2E
        q_inv = tl.where(mask_m, q_inv, 0.0)

        k_base = k_ptr + (b * S * H_kv + hkv) * D
        v_base = v_ptr + (b * S * H_kv + hkv) * D
        kv_stride = H_kv * D

        m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)

        n_local = (n_tiles - s + splits - 1) // splits
        t_base = start + s * BLOCK_N
        t_step = splits * BLOCK_N
        for i in range(n_local):
            t0 = t_base + i * t_step
            offs_n = t0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end
            row_offs = offs_n[:, None] * kv_stride
            k = tl.load(k_base + row_offs + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(v_base + row_offs + offs_d[None, :], mask=mask_n[:, None], other=0.0)

            inv_k = tl.rsqrt(tl.sum(k.to(tl.float32) * k.to(tl.float32), axis=1) / D + EPS)

            sc = tl.dot(q, tl.trans(k))
            sc = sc * (q_inv[:, None] * inv_k[None, :])
            sc = tl.where(mask_n[None, :], sc, -1.0e30)

            m_new = tl.maximum(m_i, tl.max(sc, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(sc - m_new[:, None])
            p_bf = p.to(tl.bfloat16)

            l_i = l_i * alpha + tl.sum(p_bf.to(tl.float32), axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_bf, v)
            m_i = m_new

        idx_m = (b * H_q + q_heads) * splits + s
        tl.store(part_m_ptr + idx_m, m_i, mask=mask_m)
        tl.store(part_l_ptr + idx_m, l_i, mask=mask_m)
        acc_ptrs = part_acc_ptr + idx_m[:, None] * D + offs_d[None, :]
        tl.store(acc_ptrs, acc, mask=mask_m[:, None])


@triton.jit
def spec_v2_muse_gqa_decode_reduce_kernel(
    part_acc_ptr, part_m_ptr, part_l_ptr,
    gate_ptr, out_ptr, seqlens_ptr,
    H_q, splits,
    WINDOW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CHUNK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    D_SPLITS: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    dc = pid % D_SPLITS
    qpid = pid // D_SPLITS
    b = qpid // H_q
    hq = qpid % H_q

    L = tl.load(seqlens_ptr + b).to(tl.int32)
    start = tl.maximum(L - WINDOW, 0)
    valid_len = L - start
    n_tiles = (valid_len + BLOCK_N - 1) // BLOCK_N
    n_active = tl.minimum(n_tiles, splits)

    offs_d = dc * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_c = tl.arange(0, CHUNK_S)
    base = (b * H_q + hq) * splits

    m_run = tl.full([1], -1.0e30, tl.float32)
    l_run = tl.zeros([1], tl.float32)
    acc = tl.zeros([BLOCK_D], tl.float32)

    n_chunks = (n_active + CHUNK_S - 1) // CHUNK_S
    for c in range(n_chunks):
        s_offs = c * CHUNK_S + offs_c
        mask_s = s_offs < n_active
        m_c = tl.load(part_m_ptr + base + s_offs, mask=mask_s, other=-1.0e30)
        l_c = tl.load(part_l_ptr + base + s_offs, mask=mask_s, other=0.0)
        a_c = tl.load(
            part_acc_ptr + (base + s_offs[:, None]) * D + offs_d[None, :],
            mask=mask_s[:, None],
            other=0.0,
        )
        m_c_max = tl.max(m_c, axis=0)
        m_new = tl.maximum(m_run, m_c_max)
        w_run = tl.exp2(m_run - m_new)
        w_c = tl.where(mask_s, tl.exp2(m_c - m_new), 0.0)
        acc = acc * w_run + tl.sum(w_c[:, None] * a_c, axis=0)
        l_run = l_run * w_run + tl.sum(w_c * l_c, axis=0)
        m_run = m_new

    inv_l = tl.where(l_run > 0.0, 1.0 / l_run, 0.0)
    ctx = acc * inv_l
    g = tl.load(gate_ptr + (b * H_q + hq) * D + offs_d).to(tl.float32)
    out = ctx * tl.sigmoid(g)
    tl.store(out_ptr + (b * H_q + hq) * D + offs_d, out.to(tl.bfloat16))


class BucketVariant2Model(nn.Module):
    """Meta Muse-Glimmer style 16:1 GQA sliding-window decode attention
    with weightless QK-RMSNorm, extra_query_scale, and sigmoid attention output gate.
    """
    def __init__(
        self,
        num_heads: int = 32,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        window_size: int = 2048,
        extra_query_scale: float = 1.15,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.window_size = window_size
        self.extra_query_scale = extra_query_scale
        self.rms_eps = rms_eps

    def forward(
        self,
        q: torch.Tensor,              # [B, H_q, D] bf16
        k_cache: torch.Tensor,        # [B, S, H_kv, D] bf16
        v_cache: torch.Tensor,        # [B, S, H_kv, D] bf16
        cache_seqlens: torch.Tensor,  # [B] int32, each in [1, S]
        attn_gate: torch.Tensor,      # [B, H_q * D] bf16
    ) -> torch.Tensor:
        bsz, h_q, d = q.shape
        _, max_s, h_kv, _ = k_cache.shape
        groups = h_q // h_kv
        W = int(self.window_size)
        eps = float(self.rms_eps)
        qscale_log2e = float(self.extra_query_scale) * 1.4426950408889634 / math.sqrt(d)

        BLOCK_M = max(16, triton.next_power_of_2(groups))
        BLOCK_N = 16
        BLOCK_D = 64 if (d % 64 == 0) else d
        D_SPLITS = d // BLOCK_D

        base = bsz * h_kv
        max_tiles = (min(max_s, W) + BLOCK_N - 1) // BLOCK_N
        splits = max(1, (192 + base - 1) // base)
        splits = int(min(splits, max_tiles, 32))

        device = q.device
        part_acc = torch.empty((bsz, h_q, splits, d), device=device, dtype=torch.float32)
        part_m = torch.empty((bsz, h_q, splits), device=device, dtype=torch.float32)
        part_l = torch.empty((bsz, h_q, splits), device=device, dtype=torch.float32)
        out = torch.empty((bsz, h_q * d), device=device, dtype=q.dtype)

        grid1 = (base, splits)
        spec_v2_muse_gqa_decode_split_kernel[grid1](
            q, k_cache, v_cache, cache_seqlens,
            part_acc, part_m, part_l,
            bsz, h_q, h_kv, max_s, splits, groups,
            WINDOW=W, EPS=eps, QSCALE_LOG2E=qscale_log2e,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, D=d,
            num_warps=8, num_stages=1,
        )
        grid2 = (bsz * h_q * D_SPLITS,)
        spec_v2_muse_gqa_decode_reduce_kernel[grid2](
            part_acc, part_m, part_l, attn_gate, out, cache_seqlens,
            h_q, splits,
            WINDOW=W, BLOCK_N=BLOCK_N, CHUNK_S=32, BLOCK_D=BLOCK_D,
            D_SPLITS=D_SPLITS, D=d,
            num_warps=8, num_stages=1,
        )
        return out

BUCKET_NUMEL_THRESHOLDS = (
    (6311938, 2),
    (21020678, 1),
)

def select_bucket_slot(args, kwargs) -> int:
    numel = 0
    for a in args:
        if torch.is_tensor(a):
            numel += a.numel()
    if numel == 0 and kwargs:
        for a in kwargs.values():
            if torch.is_tensor(a):
                numel += a.numel()
    if numel <= 6311938:
        return 2
    if numel <= 21020678:
        return 1
    return 0

class Model(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.v0 = BucketVariant0Model(*args, **kwargs)
        self.v1 = BucketVariant1Model(*args, **kwargs)
        self.v2 = BucketVariant2Model(*args, **kwargs)

    def forward(self, *args, **kwargs):
        slot = select_bucket_slot(args, kwargs)
        if slot == 2:
            return self.v2(*args, **kwargs)
        if slot == 1:
            return self.v1(*args, **kwargs)
        return self.v0(*args, **kwargs)
