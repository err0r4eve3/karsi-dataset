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
        self.block_h = 16
        self.block_n = 64 if self.block_nope <= 512 else 32
        self.num_h_blocks = (nhead + self.block_h - 1) // self.block_h
        self._q_s0 = nhead * self.qk_head_dim
        self._q_s1 = self.qk_head_dim
        self._kv_s0 = self.qk_head_dim
        self._o_s0 = nhead * self.v_head_dim
        self._o_s1 = self.v_head_dim
        self._contig_aligned = ((self._q_s0 | self._q_s1 | self._kv_s0 | self._o_s0 | self._o_s1) & 15) == 0
        self._get_stream = triton.runtime.driver.active.get_current_stream
        self._empty = torch.empty
        self._fast_run = None
        self._fast_fn = None
        self._fast_meta = None
        self._fast_dev_obj = None
        self._fast_dev_idx = -1
        self._fast_qdt = None
        self._fast_kvdt = None
        self._fast_sldt = None

    def forward(self, q: torch.Tensor, kv_cache: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        run = self._fast_run
        if (
            run is not None
            and q.is_contiguous()
            and kv_cache.is_contiguous()
            and seq_lens.is_contiguous()
            and q.dtype is self._fast_qdt
            and kv_cache.dtype is self._fast_kvdt
            and seq_lens.dtype is self._fast_sldt
            and q.device == self._fast_dev_obj
        ):
            qp = q.data_ptr()
            kvp = kv_cache.data_ptr()
            slp = seq_lens.data_ptr()
            if ((qp | kvp | slp) & 15) == 0:
                batch_size = seq_lens.shape[0]
                out = self._empty(
                    (batch_size, self.nhead, self.v_head_dim),
                    dtype=self._fast_qdt,
                    device=self._fast_dev_obj,
                )
                run(
                    self.num_h_blocks,
                    batch_size,
                    1,
                    self._get_stream(self._fast_dev_idx),
                    self._fast_fn,
                    self._fast_meta,
                    None,
                    None,
                    None,
                    qp,
                    kvp,
                    slp,
                    out.data_ptr(),
                    self._q_s0,
                    self._q_s1,
                    self._kv_s0,
                    self._o_s0,
                    self._o_s1,
                    self.sm_scale_log2,
                )
                return out

        q_s0, q_s1, q_s2 = q.stride()
        if q_s2 != 1:
            q = q.contiguous()
            q_s0, q_s1, _ = q.stride()
        kv_s0, _, kv_s2 = kv_cache.stride()
        if kv_s2 != 1:
            kv_cache = kv_cache.contiguous()
            kv_s0 = kv_cache.stride(0)
        if seq_lens.stride(0) != 1:
            seq_lens = seq_lens.contiguous()

        batch_size = seq_lens.shape[0]
        out = self._empty(
            (batch_size, self.nhead, self.v_head_dim),
            dtype=q.dtype,
            device=q.device,
        )

        comp = _mla_decode_fused_kernel[(self.num_h_blocks, batch_size)](
            q,
            kv_cache,
            seq_lens,
            out,
            q_s0,
            q_s1,
            kv_s0,
            self._o_s0,
            self._o_s1,
            self.sm_scale_log2,
            NHEAD=self.nhead,
            D_NOPE=self.kv_lora_rank,
            D_ROPE=self.qk_rope_head_dim,
            BLOCK_NOPE=self.block_nope,
            BLOCK_ROPE=self.block_rope,
            BLOCK_H=self.block_h,
            BLOCK_N=self.block_n,
            num_warps=4,
            num_stages=2,
            maxnreg=255,
        )
        if (
            self._contig_aligned
            and q.is_contiguous()
            and kv_cache.is_contiguous()
            and seq_lens.is_contiguous()
            and ((q.data_ptr() | kv_cache.data_ptr() | seq_lens.data_ptr()) & 15) == 0
        ):
            self._fast_run = comp.run
            self._fast_fn = comp.function
            self._fast_meta = comp.packed_metadata
            self._fast_dev_obj = q.device
            self._fast_dev_idx = q.device.index
            self._fast_qdt = q.dtype
            self._fast_kvdt = kv_cache.dtype
            self._fast_sldt = seq_lens.dtype
        return out
