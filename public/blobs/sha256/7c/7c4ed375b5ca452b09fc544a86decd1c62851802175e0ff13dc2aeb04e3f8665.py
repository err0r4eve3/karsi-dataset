import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mla_decode_stage1_kernel(
    Q_ptr,
    KV_ptr,
    SeqLens_ptr,
    Out_ptr,
    Lse_ptr,
    stride_qb,
    stride_qh,
    stride_kvn,
    stride_ob,
    stride_os,
    stride_oh,
    stride_lb,
    stride_lh,
    stride_ls,
    sm_scale,
    H,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    D_NOPE_PAD: tl.constexpr,
    D_ROPE_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_D_ALIGNED: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_s = tl.program_id(2)

    kv_base = 0
    for j in range(0, pid_b):
        kv_base += tl.load(SeqLens_ptr + j)
    seq_len = tl.load(SeqLens_ptr + pid_b)

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    if NUM_SPLITS == 1:
        split_start = 0
        split_end = seq_len
    else:
        tokens_per_split = tl.cdiv(seq_len, NUM_SPLITS)
        tokens_per_split = tl.cdiv(tokens_per_split, BLOCK_N) * BLOCK_N
        split_start = pid_s * tokens_per_split
        split_end = tl.minimum(split_start + tokens_per_split, seq_len)

    d_nope_offs = tl.arange(0, D_NOPE_PAD)
    d_rope_offs = tl.arange(0, D_ROPE_PAD)

    if split_start >= split_end:
        if NUM_SPLITS > 1:
            lse_ptrs = (
                Lse_ptr
                + pid_b.to(tl.int64) * stride_lb
                + h_offs.to(tl.int64) * stride_lh
                + pid_s.to(tl.int64) * stride_ls
            )
            tl.store(lse_ptrs, tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32), mask=h_mask)
        else:
            o_ptrs = (
                Out_ptr
                + pid_b.to(tl.int64) * stride_ob
                + h_offs[:, None].to(tl.int64) * stride_oh
                + d_nope_offs[None, :]
            )
            if IS_D_ALIGNED:
                tl.store(o_ptrs, tl.zeros((BLOCK_H, D_NOPE_PAD), dtype=tl.bfloat16), mask=h_mask[:, None])
            else:
                d_nope_mask = d_nope_offs < D_NOPE
                tl.store(
                    o_ptrs,
                    tl.zeros((BLOCK_H, D_NOPE_PAD), dtype=tl.bfloat16),
                    mask=h_mask[:, None] & d_nope_mask[None, :],
                )
        return

    q_base = Q_ptr + pid_b.to(tl.int64) * stride_qb + h_offs[:, None].to(tl.int64) * stride_qh
    if IS_D_ALIGNED:
        q_nope = tl.load(q_base + d_nope_offs[None, :], mask=h_mask[:, None], other=0.0)
        q_rope = tl.load(q_base + (D_NOPE + d_rope_offs[None, :]), mask=h_mask[:, None], other=0.0)
    else:
        d_nope_mask = d_nope_offs < D_NOPE
        d_rope_mask = d_rope_offs < D_ROPE
        q_nope = tl.load(q_base + d_nope_offs[None, :], mask=h_mask[:, None] & d_nope_mask[None, :], other=0.0)
        q_rope = tl.load(q_base + (D_NOPE + d_rope_offs[None, :]), mask=h_mask[:, None] & d_rope_mask[None, :], other=0.0)

    n_offs_base = tl.arange(0, BLOCK_N)
    kv_batch_ptr = KV_ptr + kv_base.to(tl.int64) * stride_kvn
    kv_row_ptrs = kv_batch_ptr + (split_start + n_offs_base)[:, None].to(tl.int64) * stride_kvn
    kv_step = tl.cast(BLOCK_N, tl.int64) * stride_kvn

    m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, D_NOPE_PAD), dtype=tl.float32)

    for start_n in range(split_start, split_end, BLOCK_N):
        n_offs = start_n + n_offs_base
        n_mask = n_offs < split_end

        if IS_D_ALIGNED:
            k_nope = tl.load(kv_row_ptrs + d_nope_offs[None, :], mask=n_mask[:, None], other=0.0)
            k_rope = tl.load(kv_row_ptrs + (D_NOPE + d_rope_offs[None, :]), mask=n_mask[:, None], other=0.0)
        else:
            d_nope_mask = d_nope_offs < D_NOPE
            d_rope_mask = d_rope_offs < D_ROPE
            k_nope = tl.load(kv_row_ptrs + d_nope_offs[None, :], mask=n_mask[:, None] & d_nope_mask[None, :], other=0.0)
            k_rope = tl.load(kv_row_ptrs + (D_NOPE + d_rope_offs[None, :]), mask=n_mask[:, None] & d_rope_mask[None, :], other=0.0)

        qk = tl.dot(q_nope, tl.trans(k_nope))
        qk = tl.dot(q_rope, tl.trans(k_rope), acc=qk)
        qk = qk * sm_scale
        qk = tl.where(n_mask[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), k_nope, acc=acc)
        m_i = m_new

        kv_row_ptrs += kv_step

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    acc = acc * inv_l[:, None]

    if NUM_SPLITS == 1:
        o_ptrs = (
            Out_ptr
            + pid_b.to(tl.int64) * stride_ob
            + h_offs[:, None].to(tl.int64) * stride_oh
            + d_nope_offs[None, :]
        )
        if IS_D_ALIGNED:
            tl.store(o_ptrs, acc.to(tl.bfloat16), mask=h_mask[:, None])
        else:
            d_nope_mask = d_nope_offs < D_NOPE
            tl.store(o_ptrs, acc.to(tl.bfloat16), mask=h_mask[:, None] & d_nope_mask[None, :])
    else:
        o_ptrs = (
            Out_ptr
            + pid_b.to(tl.int64) * stride_ob
            + pid_s.to(tl.int64) * stride_os
            + h_offs[:, None].to(tl.int64) * stride_oh
            + d_nope_offs[None, :]
        )
        if IS_D_ALIGNED:
            tl.store(o_ptrs, acc.to(tl.float16), mask=h_mask[:, None])
        else:
            d_nope_mask = d_nope_offs < D_NOPE
            tl.store(o_ptrs, acc.to(tl.float16), mask=h_mask[:, None] & d_nope_mask[None, :])

        lse = tl.where(l_i > 0.0, m_i + tl.log2(l_i), -float("inf"))
        lse_ptrs = (
            Lse_ptr
            + pid_b.to(tl.int64) * stride_lb
            + h_offs.to(tl.int64) * stride_lh
            + pid_s.to(tl.int64) * stride_ls
        )
        tl.store(lse_ptrs, lse, mask=h_mask)


@triton.jit
def _mla_decode_combine_kernel(
    PartO_ptr,
    PartLse_ptr,
    Out_ptr,
    stride_pob,
    stride_pos,
    stride_poh,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_ob,
    stride_oh,
    D_NOPE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid_d = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D_NOPE
    s_offs = tl.arange(0, NUM_SPLITS)

    lse_base = PartLse_ptr + pid_b.to(tl.int64) * stride_lb + pid_h.to(tl.int64) * stride_lh
    lse = tl.load(lse_base + s_offs.to(tl.int64) * stride_ls)
    max_lse = tl.max(lse, axis=0)

    o_ptrs = (
        Out_ptr
        + pid_b.to(tl.int64) * stride_ob
        + pid_h.to(tl.int64) * stride_oh
        + d_offs
    )

    if max_lse == -float("inf"):
        tl.store(o_ptrs, tl.zeros((BLOCK_D,), dtype=tl.bfloat16), mask=d_mask)
        return

    valid = lse > -1e30
    w = tl.where(valid, tl.exp2(lse - max_lse), 0.0)
    w_sum = tl.sum(w, axis=0)
    w = tl.where(w_sum > 0.0, w / w_sum, 0.0)

    po_ptrs = (
        PartO_ptr
        + pid_b.to(tl.int64) * stride_pob
        + s_offs[:, None].to(tl.int64) * stride_pos
        + pid_h.to(tl.int64) * stride_poh
        + d_offs[None, :]
    )
    po = tl.load(po_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
    acc = tl.sum(po * w[:, None], axis=0)
    tl.store(o_ptrs, acc.to(tl.bfloat16), mask=d_mask)


class Model(nn.Module):

    def __init__(self, nhead: int, kv_lora_rank: int, qk_rope_head_dim: int) -> None:
        super().__init__()
        self.nhead = nhead
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = kv_lora_rank + qk_rope_head_dim
        self.v_head_dim = kv_lora_rank
        self.sm_scale = (1.0 / math.sqrt(self.qk_head_dim)) * 1.4426950408889634

    def forward(self, q: torch.Tensor, kv_cache: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        if q.stride(-1) != 1:
            q = q.contiguous()
        if kv_cache.stride(-1) != 1:
            kv_cache = kv_cache.contiguous()

        batch_size = seq_lens.shape[0]
        H = self.nhead
        D_NOPE = self.kv_lora_rank
        D_ROPE = self.qk_rope_head_dim
        D_NOPE_PAD = triton.next_power_of_2(D_NOPE)
        D_ROPE_PAD = triton.next_power_of_2(D_ROPE)
        is_d_aligned = (D_NOPE == D_NOPE_PAD) and (D_ROPE == D_ROPE_PAD)

        BLOCK_H = 16
        grid_h = triton.cdiv(H, BLOCK_H)
        base_ctas = batch_size * grid_h

        if base_ctas >= 24:
            num_splits = 1
            block_n = 32
            num_stages = 3
            num_warps = 4
            block_d = 512
        elif base_ctas >= 4:
            num_splits = 8
            block_n = 16
            num_stages = 3
            num_warps = 4
            block_d = 512
        else:
            num_splits = 16
            block_n = 16
            num_stages = 3
            num_warps = 4
            block_d = 256

        out = torch.empty((batch_size, H, D_NOPE), dtype=q.dtype, device=q.device)

        if num_splits == 1:
            grid = (grid_h, batch_size, 1)
            _mla_decode_stage1_kernel[grid](
                q,
                kv_cache,
                seq_lens,
                out,
                out,
                q.stride(0),
                q.stride(1),
                kv_cache.stride(0),
                out.stride(0),
                0,
                out.stride(1),
                0,
                0,
                0,
                self.sm_scale,
                H,
                D_NOPE=D_NOPE,
                D_ROPE=D_ROPE,
                D_NOPE_PAD=D_NOPE_PAD,
                D_ROPE_PAD=D_ROPE_PAD,
                BLOCK_H=BLOCK_H,
                BLOCK_N=block_n,
                NUM_SPLITS=1,
                IS_D_ALIGNED=is_d_aligned,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        else:
            part_o = torch.empty((batch_size, num_splits, H, D_NOPE), dtype=torch.float16, device=q.device)
            part_lse = torch.empty((batch_size, H, num_splits), dtype=torch.float32, device=q.device)
            grid1 = (grid_h, batch_size, num_splits)
            _mla_decode_stage1_kernel[grid1](
                q,
                kv_cache,
                seq_lens,
                part_o,
                part_lse,
                q.stride(0),
                q.stride(1),
                kv_cache.stride(0),
                part_o.stride(0),
                part_o.stride(1),
                part_o.stride(2),
                part_lse.stride(0),
                part_lse.stride(1),
                part_lse.stride(2),
                self.sm_scale,
                H,
                D_NOPE=D_NOPE,
                D_ROPE=D_ROPE,
                D_NOPE_PAD=D_NOPE_PAD,
                D_ROPE_PAD=D_ROPE_PAD,
                BLOCK_H=BLOCK_H,
                BLOCK_N=block_n,
                NUM_SPLITS=num_splits,
                IS_D_ALIGNED=is_d_aligned,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            grid2 = (triton.cdiv(D_NOPE, block_d), H, batch_size)
            _mla_decode_combine_kernel[grid2](
                part_o,
                part_lse,
                out,
                part_o.stride(0),
                part_o.stride(1),
                part_o.stride(2),
                part_lse.stride(0),
                part_lse.stride(1),
                part_lse.stride(2),
                out.stride(0),
                out.stride(1),
                D_NOPE=D_NOPE,
                BLOCK_D=block_d,
                NUM_SPLITS=num_splits,
                num_warps=4,
            )

        return out
