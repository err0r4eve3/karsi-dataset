import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mla_decode_fused_kernel(
    q_ptr,
    kv_ptr,
    seq_lens_ptr,
    out_ptr,
    stride_qb: tl.int64,
    stride_qh: tl.int64,
    stride_kvn: tl.int64,
    stride_ob: tl.int64,
    stride_oh: tl.int64,
    sm_scale_log2,
    NHEAD: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_b = tl.program_id(1)

    kv_start = tl.zeros([], dtype=tl.int64)
    for j in range(0, pid_b):
        kv_start += tl.load(seq_lens_ptr + j).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + pid_b).to(tl.int32)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < NHEAD
    offs_nope = tl.arange(0, BLOCK_NOPE)
    mask_nope = offs_nope < D_NOPE
    offs_rope = tl.arange(0, BLOCK_ROPE)
    mask_rope = offs_rope < D_ROPE

    q_base = q_ptr + pid_b.to(tl.int64) * stride_qb + offs_h[:, None].to(tl.int64) * stride_qh
    q_nope = tl.load(
        q_base + offs_nope[None, :],
        mask=mask_h[:, None] & mask_nope[None, :],
        other=0.0,
    )
    q_rope = tl.load(
        q_base + D_NOPE + offs_rope[None, :],
        mask=mask_h[:, None] & mask_rope[None, :],
        other=0.0,
    )

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_NOPE], dtype=tl.float32)

    for start_n in range(0, seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seq_len
        kv_row_ptrs = kv_ptr + (kv_start + offs_n[:, None].to(tl.int64)) * stride_kvn

        c_kv = tl.load(
            kv_row_ptrs + offs_nope[None, :],
            mask=mask_n[:, None] & mask_nope[None, :],
            other=0.0,
        )
        k_rope = tl.load(
            kv_row_ptrs + D_NOPE + offs_rope[None, :],
            mask=mask_n[:, None] & mask_rope[None, :],
            other=0.0,
        )

        qk = tl.dot(q_nope, tl.trans(c_kv))
        qk = tl.dot(q_rope, tl.trans(k_rope), qk)
        qk = qk * sm_scale_log2
        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_new == float("-inf"), 0.0, tl.math.exp2(m_i - m_new))
        p = tl.where(mask_n[None, :], tl.math.exp2(qk - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(q_nope.dtype), c_kv, acc)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = (acc * inv_l[:, None]).to(out_ptr.dtype.element_ty)

    out_base = out_ptr + pid_b.to(tl.int64) * stride_ob + offs_h[:, None].to(tl.int64) * stride_oh
    tl.store(
        out_base + offs_nope[None, :],
        out,
        mask=mask_h[:, None] & mask_nope[None, :],
    )


@triton.jit
def _mla_split_kv_kernel(
    q_ptr,
    kv_ptr,
    seq_lens_ptr,
    part_out_ptr,
    part_lse_ptr,
    stride_qb: tl.int64,
    stride_qh: tl.int64,
    stride_kvn: tl.int64,
    stride_pob: tl.int64,
    stride_pos: tl.int64,
    stride_poh: tl.int64,
    stride_plb: tl.int64,
    stride_pls: tl.int64,
    sm_scale_log2,
    NUM_SPLITS: tl.constexpr,
    NHEAD: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2)

    kv_start = tl.zeros([], dtype=tl.int64)
    for j in range(0, pid_b):
        kv_start += tl.load(seq_lens_ptr + j).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + pid_b).to(tl.int32)

    split_size = (seq_len + NUM_SPLITS - 1) // NUM_SPLITS
    split_start = pid_s * split_size
    split_end = tl.minimum(split_start + split_size, seq_len)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < NHEAD

    lse_base = part_lse_ptr + pid_b.to(tl.int64) * stride_plb + pid_s.to(tl.int64) * stride_pls
    if split_start >= split_end:
        tl.store(lse_base + offs_h, float("-inf"), mask=mask_h)
        return

    offs_nope = tl.arange(0, BLOCK_NOPE)
    mask_nope = offs_nope < D_NOPE
    offs_rope = tl.arange(0, BLOCK_ROPE)
    mask_rope = offs_rope < D_ROPE

    q_base = q_ptr + pid_b.to(tl.int64) * stride_qb + offs_h[:, None].to(tl.int64) * stride_qh
    q_nope = tl.load(
        q_base + offs_nope[None, :],
        mask=mask_h[:, None] & mask_nope[None, :],
        other=0.0,
    )
    q_rope = tl.load(
        q_base + D_NOPE + offs_rope[None, :],
        mask=mask_h[:, None] & mask_rope[None, :],
        other=0.0,
    )

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_NOPE], dtype=tl.float32)

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end
        kv_row_ptrs = kv_ptr + (kv_start + offs_n[:, None].to(tl.int64)) * stride_kvn

        c_kv = tl.load(
            kv_row_ptrs + offs_nope[None, :],
            mask=mask_n[:, None] & mask_nope[None, :],
            other=0.0,
        )
        k_rope = tl.load(
            kv_row_ptrs + D_NOPE + offs_rope[None, :],
            mask=mask_n[:, None] & mask_rope[None, :],
            other=0.0,
        )

        qk = tl.dot(q_nope, tl.trans(c_kv))
        qk = tl.dot(q_rope, tl.trans(k_rope), qk)
        qk = qk * sm_scale_log2
        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_new == float("-inf"), 0.0, tl.math.exp2(m_i - m_new))
        p = tl.where(mask_n[None, :], tl.math.exp2(qk - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(q_nope.dtype), c_kv, acc)
        m_i = m_new

    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = acc * inv_l[:, None]

    tl.store(lse_base + offs_h, lse, mask=mask_h)
    po_base = (
        part_out_ptr
        + pid_b.to(tl.int64) * stride_pob
        + pid_s.to(tl.int64) * stride_pos
        + offs_h[:, None].to(tl.int64) * stride_poh
    )
    tl.store(
        po_base + offs_nope[None, :],
        out,
        mask=mask_h[:, None] & mask_nope[None, :],
    )


@triton.jit
def _mla_split_kv_reduce_kernel(
    part_out_ptr,
    part_lse_ptr,
    out_ptr,
    stride_pob: tl.int64,
    stride_pos: tl.int64,
    stride_poh: tl.int64,
    stride_plb: tl.int64,
    stride_pls: tl.int64,
    stride_ob: tl.int64,
    stride_oh: tl.int64,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    D_NOPE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < NUM_SPLITS
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D_NOPE

    lse_ptrs = (
        part_lse_ptr
        + pid_b.to(tl.int64) * stride_plb
        + offs_s.to(tl.int64) * stride_pls
        + pid_h.to(tl.int64)
    )
    lse = tl.load(lse_ptrs, mask=mask_s, other=float("-inf"))
    m_max = tl.max(lse, axis=0)
    w = tl.where(mask_s & (m_max != float("-inf")), tl.math.exp2(lse - m_max), 0.0)
    w_sum = tl.sum(w, axis=0)
    inv_w = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
    w = w * inv_w

    valid_s = mask_s & (lse != float("-inf"))
    po_ptrs = (
        part_out_ptr
        + pid_b.to(tl.int64) * stride_pob
        + offs_s[:, None].to(tl.int64) * stride_pos
        + pid_h.to(tl.int64) * stride_poh
        + offs_d[None, :]
    )
    part = tl.load(po_ptrs, mask=valid_s[:, None] & mask_d[None, :], other=0.0)
    acc = tl.sum(part * w[:, None], axis=0)

    out_ptrs = (
        out_ptr
        + pid_b.to(tl.int64) * stride_ob
        + pid_h.to(tl.int64) * stride_oh
        + offs_d
    )
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_d)


class Model(nn.Module):

    def __init__(self, nhead: int, kv_lora_rank: int, qk_rope_head_dim: int) -> None:
        super().__init__()
        self.nhead = nhead
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = kv_lora_rank + qk_rope_head_dim
        self.v_head_dim = kv_lora_rank
        self.sm_scale_log2 = (1.0 / math.sqrt(self.qk_head_dim)) * 1.4426950408889634
        self.block_nope = triton.next_power_of_2(kv_lora_rank)
        self.block_rope = triton.next_power_of_2(qk_rope_head_dim)

    def forward(self, q: torch.Tensor, kv_cache: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        if q.stride(-1) != 1:
            q = q.contiguous()
        if kv_cache.stride(-1) != 1:
            kv_cache = kv_cache.contiguous()
        if seq_lens.stride(0) != 1:
            seq_lens = seq_lens.contiguous()

        batch_size = seq_lens.shape[0]
        total_kv = kv_cache.shape[0]
        out = torch.empty(batch_size, self.nhead, self.v_head_dim, dtype=q.dtype, device=q.device)

        BLOCK_H = 16
        BLOCK_N = 32
        num_h_blocks = triton.cdiv(self.nhead, BLOCK_H)
        base_ctas = batch_size * num_h_blocks
        avg_seq = max(1, total_kv // max(1, batch_size))
        max_splits_by_seq = max(1, avg_seq // BLOCK_N)
        desired_splits = triton.cdiv(58, base_ctas)
        num_splits = min(max_splits_by_seq, desired_splits, 16)

        if num_splits <= 1:
            grid = (num_h_blocks, batch_size)
            _mla_decode_fused_kernel[grid](
                q,
                kv_cache,
                seq_lens,
                out,
                q.stride(0),
                q.stride(1),
                kv_cache.stride(0),
                out.stride(0),
                out.stride(1),
                self.sm_scale_log2,
                NHEAD=self.nhead,
                D_NOPE=self.kv_lora_rank,
                D_ROPE=self.qk_rope_head_dim,
                BLOCK_NOPE=self.block_nope,
                BLOCK_ROPE=self.block_rope,
                BLOCK_H=BLOCK_H,
                BLOCK_N=BLOCK_N,
                num_warps=4,
                num_stages=2,
            )
            return out

        part_out = torch.empty(
            batch_size, num_splits, self.nhead, self.v_head_dim,
            dtype=torch.float32, device=q.device,
        )
        part_lse = torch.empty(
            batch_size, num_splits, self.nhead,
            dtype=torch.float32, device=q.device,
        )

        grid_split = (num_h_blocks, num_splits, batch_size)
        _mla_split_kv_kernel[grid_split](
            q,
            kv_cache,
            seq_lens,
            part_out,
            part_lse,
            q.stride(0),
            q.stride(1),
            kv_cache.stride(0),
            part_out.stride(0),
            part_out.stride(1),
            part_out.stride(2),
            part_lse.stride(0),
            part_lse.stride(1),
            self.sm_scale_log2,
            NUM_SPLITS=num_splits,
            NHEAD=self.nhead,
            D_NOPE=self.kv_lora_rank,
            D_ROPE=self.qk_rope_head_dim,
            BLOCK_NOPE=self.block_nope,
            BLOCK_ROPE=self.block_rope,
            BLOCK_H=BLOCK_H,
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=2,
        )

        BLOCK_D = 128
        BLOCK_S = triton.next_power_of_2(num_splits)
        grid_reduce = (triton.cdiv(self.v_head_dim, BLOCK_D), self.nhead, batch_size)
        _mla_split_kv_reduce_kernel[grid_reduce](
            part_out,
            part_lse,
            out,
            part_out.stride(0),
            part_out.stride(1),
            part_out.stride(2),
            part_lse.stride(0),
            part_lse.stride(1),
            out.stride(0),
            out.stride(1),
            NUM_SPLITS=num_splits,
            BLOCK_S=BLOCK_S,
            D_NOPE=self.kv_lora_rank,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return out
