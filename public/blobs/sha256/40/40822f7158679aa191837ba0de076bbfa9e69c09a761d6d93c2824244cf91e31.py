import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mla_decode_split_stage1_kernel(
    q_ptr,
    kv_ptr,
    seqlens_ptr,
    mid_out_ptr,
    mid_lse_ptr,
    B,
    sm_scale_log2,
    sq_b,
    sq_h,
    sk_t,
    smo_b,
    smo_h,
    smo_s,
    sml_b,
    sml_h,
    NHEAD: tl.constexpr,
    LORA_RANK: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_PE: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_hg = tl.program_id(1).to(tl.int64)
    pid_s = tl.program_id(2).to(tl.int64)

    b_offs = tl.arange(0, BLOCK_B)
    lens_all = tl.load(seqlens_ptr + b_offs, mask=b_offs < B, other=0).to(tl.int64)
    kv_start = tl.sum(tl.where(b_offs < pid_b, lens_all, 0), axis=0)
    seq_len = tl.load(seqlens_ptr + pid_b).to(tl.int64)

    h_offs = pid_hg * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < NHEAD

    total_tiles = (seq_len + BLOCK_N - 1) // BLOCK_N
    tiles_per_split = (total_tiles + NUM_SPLITS - 1) // NUM_SPLITS
    t_start = pid_s * tiles_per_split * BLOCK_N
    t_end = tl.minimum(seq_len, (pid_s + 1) * tiles_per_split * BLOCK_N)

    if t_start >= t_end:
        tl.store(mid_lse_ptr + pid_b * sml_b + h_offs * sml_h + pid_s, float("-inf"), mask=h_mask)
        return

    d0 = tl.arange(0, BLOCK_D)
    d1 = d0 + BLOCK_D
    d2 = d0 + 2 * BLOCK_D
    d3 = d0 + 3 * BLOCK_D
    pe_offs = LORA_RANK + tl.arange(0, BLOCK_PE)

    q_base = q_ptr + pid_b * sq_b + h_offs[:, None] * sq_h
    qn0 = tl.load(q_base + d0[None, :], mask=h_mask[:, None], other=0.0)
    qn1 = tl.load(q_base + d1[None, :], mask=h_mask[:, None], other=0.0)
    qn2 = tl.load(q_base + d2[None, :], mask=h_mask[:, None], other=0.0)
    qn3 = tl.load(q_base + d3[None, :], mask=h_mask[:, None], other=0.0)
    qp = tl.load(q_base + pe_offs[None, :], mask=h_mask[:, None] & (tl.arange(0, BLOCK_PE)[None, :] < ROPE_DIM), other=0.0)

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)

    in_dtype = q_ptr.dtype.element_ty
    n_base = tl.arange(0, BLOCK_N)
    for start_n in range(t_start, t_end, BLOCK_N):
        offs_n = start_n + n_base
        n_valid = offs_n < t_end
        kv_rows = kv_ptr + (kv_start + offs_n[:, None]) * sk_t

        kc0 = tl.load(kv_rows + d0[None, :], mask=n_valid[:, None], other=0.0)
        kc1 = tl.load(kv_rows + d1[None, :], mask=n_valid[:, None], other=0.0)
        kc2 = tl.load(kv_rows + d2[None, :], mask=n_valid[:, None], other=0.0)
        kc3 = tl.load(kv_rows + d3[None, :], mask=n_valid[:, None], other=0.0)
        kp = tl.load(kv_rows + pe_offs[None, :], mask=n_valid[:, None] & (tl.arange(0, BLOCK_PE)[None, :] < ROPE_DIM), other=0.0)

        qk = tl.dot(qn0, tl.trans(kc0))
        qk += tl.dot(qn1, tl.trans(kc1))
        qk += tl.dot(qn2, tl.trans(kc2))
        qk += tl.dot(qn3, tl.trans(kc3))
        qk += tl.dot(qp, tl.trans(kp))
        qk = tl.where(n_valid[None, :], qk * sm_scale_log2, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        acc2 = acc2 * alpha[:, None]
        acc3 = acc3 * alpha[:, None]

        p_hi = p.to(in_dtype)
        p_lo = (p - p_hi.to(tl.float32)).to(in_dtype)
        acc0 += tl.dot(p_hi, kc0) + tl.dot(p_lo, kc0)
        acc1 += tl.dot(p_hi, kc1) + tl.dot(p_lo, kc1)
        acc2 += tl.dot(p_hi, kc2) + tl.dot(p_lo, kc2)
        acc3 += tl.dot(p_hi, kc3) + tl.dot(p_lo, kc3)
        m_i = m_ij

    inv_l = 1.0 / l_i
    lse = m_i + tl.log2(l_i)
    tl.store(mid_lse_ptr + pid_b * sml_b + h_offs * sml_h + pid_s, lse, mask=h_mask)

    mo_base = mid_out_ptr + pid_b * smo_b + h_offs[:, None] * smo_h + pid_s * smo_s
    tl.store(mo_base + d0[None, :], acc0 * inv_l[:, None], mask=h_mask[:, None])
    tl.store(mo_base + d1[None, :], acc1 * inv_l[:, None], mask=h_mask[:, None])
    tl.store(mo_base + d2[None, :], acc2 * inv_l[:, None], mask=h_mask[:, None])
    tl.store(mo_base + d3[None, :], acc3 * inv_l[:, None], mask=h_mask[:, None])


@triton.jit
def _mla_decode_split_stage2_kernel(
    mid_out_ptr,
    mid_lse_ptr,
    out_ptr,
    smo_b,
    smo_h,
    smo_s,
    sml_b,
    sml_h,
    so_b,
    so_h,
    LORA_RANK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_VD: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    s_offs = tl.arange(0, NUM_SPLITS)
    lse = tl.load(mid_lse_ptr + pid_b * sml_b + pid_h * sml_h + s_offs)
    lse_max = tl.max(lse, axis=0)

    if lse_max == float("-inf"):
        d_offs = tl.arange(0, BLOCK_VD)
        tl.store(out_ptr + pid_b * so_b + pid_h * so_h + d_offs, 0.0, mask=d_offs < LORA_RANK)
        return

    w = tl.where(lse > float("-inf"), tl.exp2(lse - lse_max), 0.0)
    w_sum = tl.sum(w, axis=0)
    w_norm = w / w_sum

    d_offs = tl.arange(0, BLOCK_VD)
    d_mask = d_offs < LORA_RANK
    s_valid = (lse > float("-inf"))[:, None]
    vals = tl.load(
        mid_out_ptr + pid_b * smo_b + pid_h * smo_h + s_offs[:, None] * smo_s + d_offs[None, :],
        mask=s_valid & d_mask[None, :],
        other=0.0,
    )
    out = tl.sum(vals * w_norm[:, None], axis=0)
    tl.store(out_ptr + pid_b * so_b + pid_h * so_h + d_offs, out.to(out_ptr.dtype.element_ty), mask=d_mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class Model(nn.Module):
    def __init__(self, nhead: int, kv_lora_rank: int, qk_rope_head_dim: int) -> None:
        super().__init__()
        self.nhead = int(nhead)
        self.kv_lora_rank = int(kv_lora_rank)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.qk_head_dim = self.kv_lora_rank + self.qk_rope_head_dim
        self.sm_scale_log2 = float((self.qk_head_dim ** -0.5) * 1.4426950408889634)
        self.block_h = 16
        self.num_hgroups = (self.nhead + self.block_h - 1) // self.block_h
        self.block_pe = _next_pow2(max(16, self.qk_rope_head_dim))
        self.block_vd = _next_pow2(max(16, self.kv_lora_rank))

    def forward(self, q: torch.Tensor, kv_cache: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        bsz = seq_lens.shape[0]
        out = torch.empty((bsz, self.nhead, self.kv_lora_rank), dtype=q.dtype, device=q.device)
        if bsz == 0:
            return out
        block_b = _next_pow2(max(2, bsz))
        base_ctas = bsz * self.num_hgroups
        num_splits = 8 if base_ctas <= 8 else (4 if base_ctas <= 16 else 2)

        mid_out = torch.empty((bsz, self.nhead, num_splits, self.kv_lora_rank), dtype=torch.float32, device=q.device)
        mid_lse = torch.empty((bsz, self.nhead, num_splits), dtype=torch.float32, device=q.device)

        _mla_decode_split_stage1_kernel[(bsz, self.num_hgroups, num_splits)](
            q,
            kv_cache,
            seq_lens,
            mid_out,
            mid_lse,
            bsz,
            self.sm_scale_log2,
            q.stride(0),
            q.stride(1),
            kv_cache.stride(0),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            NHEAD=self.nhead,
            LORA_RANK=self.kv_lora_rank,
            ROPE_DIM=self.qk_rope_head_dim,
            NUM_SPLITS=num_splits,
            BLOCK_B=block_b,
            BLOCK_H=self.block_h,
            BLOCK_N=32,
            BLOCK_D=128,
            BLOCK_PE=self.block_pe,
            num_warps=4,
        )
        _mla_decode_split_stage2_kernel[(bsz, self.nhead)](
            mid_out,
            mid_lse,
            out,
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            out.stride(0),
            out.stride(1),
            LORA_RANK=self.kv_lora_rank,
            NUM_SPLITS=num_splits,
            BLOCK_VD=self.block_vd,
            num_warps=4,
        )
        return out
