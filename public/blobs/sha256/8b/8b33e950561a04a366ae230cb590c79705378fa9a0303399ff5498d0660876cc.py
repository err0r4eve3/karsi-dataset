# Fused Triton MLA decode attention for RX 7900 XTX (gfx1100).
# v2: head-grouped (G=16) tensor-core (WMMA bf16) fused decode attention:
#   - 16 heads share each KV load (8x less K/V traffic for nhead=128)
#   - scores S = Q @ K^T via chunked tl.dot (bf16 in, fp32 acc)
#   - online softmax over KV blocks
#   - V weighted sum via split-precision tl.dot (P = P_hi + P_lo in bf16) for
#     fp32-like accuracy
#   - split-KV across sequence + fused combine kernel to fill the 96 CUs
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mla_dot_kernel(
    q_ptr, kv_ptr, out_ptr, part_ptr, m_ptr, l_ptr, lens_ptr,
    stride_qb, stride_qh, stride_kvt,
    stride_ob, stride_oh,
    N_BATCH,
    N_HEADS,
    BLOCK_B: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    DIRECT: tl.constexpr,
    G: tl.constexpr,
    KV_LORA_RANK: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    LAT_CHUNKS: tl.constexpr,
    ROPE_CHUNKS: tl.constexpr,
    HAS_SECOND: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid_g = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_s = tl.program_id(2)

    # sequence length and batch start offset (no host sync / cumsum kernel)
    offs_b = tl.arange(0, BLOCK_B)
    lens_v = tl.load(lens_ptr + offs_b, mask=offs_b < N_BATCH, other=0).to(tl.int32)
    seq_len = tl.load(lens_ptr + pid_b).to(tl.int32)
    seq_start = tl.sum(tl.where(offs_b < pid_b, lens_v, 0), axis=0)

    if NUM_SPLITS > 1:
        chunk = (seq_len + NUM_SPLITS - 1) // NUM_SPLITS
        s_start = pid_s * chunk
        s_end = tl.minimum(s_start + chunk, seq_len)
    else:
        s_start = 0
        s_end = seq_len

    offs_g = tl.arange(0, G)
    head_ids = pid_g * G + offs_g
    head_mask = head_ids < N_HEADS
    offs64 = tl.arange(0, 64)

    q_base = q_ptr + pid_b * stride_qb
    m_i = tl.full([G, 1], float("-inf"), tl.float32)
    l_i = tl.zeros([G, 1], dtype=tl.float32)
    acc0 = tl.zeros([G, 256], dtype=tl.float32)
    if HAS_SECOND:
        acc1 = tl.zeros([G, 256], dtype=tl.float32)

    kv_batch = kv_ptr + seq_start * stride_kvt

    for start_n in range(s_start, s_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seq_len
        row_kv = kv_batch + offs_n[:, None] * stride_kvt

        scores = tl.zeros([G, BLOCK_N], dtype=tl.float32)
        for i in tl.static_range(0, LAT_CHUNKS):
            d0 = i * 64
            d = d0 + offs64
            d_mask = d < KV_LORA_RANK
            q_c = tl.load(q_base + head_ids[:, None] * stride_qh + d[None, :],
                          mask=head_mask[:, None] & d_mask[None, :], other=0.0)
            k_c = tl.load(row_kv + d[None, :],
                          mask=mask_n[:, None] & d_mask[None, :], other=0.0)
            scores += tl.dot(q_c, tl.trans(k_c))
        for i in tl.static_range(0, ROPE_CHUNKS):
            d0 = KV_LORA_RANK + i * 64
            d = d0 + offs64
            d_mask = offs64 < (ROPE_DIM - i * 64)
            q_c = tl.load(q_base + head_ids[:, None] * stride_qh + d[None, :],
                          mask=head_mask[:, None] & d_mask[None, :], other=0.0)
            k_c = tl.load(row_kv + d[None, :],
                          mask=mask_n[:, None] & d_mask[None, :], other=0.0)
            scores += tl.dot(q_c, tl.trans(k_c))

        scores = scores * SCALE
        scores = tl.where(mask_n[None, :], scores, float("-inf"))
        row_max = tl.max(scores, axis=1, keep_dims=True)
        m_new = tl.maximum(m_i, row_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1, keep_dims=True)

        p_hi = p.to(tl.bfloat16)
        p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)

        dv0 = tl.arange(0, 256)
        v0 = tl.load(row_kv + dv0[None, :],
                     mask=mask_n[:, None] & (dv0[None, :] < KV_LORA_RANK), other=0.0)
        acc0 = acc0 * alpha + tl.dot(p_hi, v0) + tl.dot(p_lo, v0)
        if HAS_SECOND:
            dv1 = 256 + tl.arange(0, 256)
            v1 = tl.load(row_kv + dv1[None, :],
                         mask=mask_n[:, None] & (dv1[None, :] < KV_LORA_RANK), other=0.0)
            acc1 = acc1 * alpha + tl.dot(p_hi, v1) + tl.dot(p_lo, v1)
        m_i = m_new

    if DIRECT:
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out_base = out_ptr + pid_b * stride_ob + head_ids[:, None] * stride_oh
        dv0 = tl.arange(0, 256)
        o0 = (acc0 * inv_l).to(out_ptr.dtype.element_ty)
        tl.store(out_base + dv0[None, :], o0,
                 mask=head_mask[:, None] & (dv0[None, :] < KV_LORA_RANK))
        if HAS_SECOND:
            dv1 = 256 + tl.arange(0, 256)
            o1 = (acc1 * inv_l).to(out_ptr.dtype.element_ty)
            tl.store(out_base + dv1[None, :], o1,
                     mask=head_mask[:, None] & (dv1[None, :] < KV_LORA_RANK))
    else:
        idx = (pid_b * NUM_GROUPS + pid_g) * NUM_SPLITS + pid_s
        p_base = part_ptr + idx * (G * KV_LORA_RANK)
        dv0 = tl.arange(0, 256)
        tl.store(p_base + offs_g[:, None] * KV_LORA_RANK + dv0[None, :], acc0,
                 mask=dv0[None, :] < KV_LORA_RANK)
        if HAS_SECOND:
            dv1 = 256 + tl.arange(0, 256)
            tl.store(p_base + offs_g[:, None] * KV_LORA_RANK + dv1[None, :], acc1,
                     mask=dv1[None, :] < KV_LORA_RANK)
        tl.store(m_ptr + idx * G + offs_g[:, None], m_i)
        tl.store(l_ptr + idx * G + offs_g[:, None], l_i)


@triton.jit
def _mla_combine_kernel(
    part_ptr, m_ptr, l_ptr, out_ptr,
    stride_ob, stride_oh,
    N_HEADS,
    NUM_GROUPS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    KV_LORA_RANK: tl.constexpr,
    HAS_SECOND: tl.constexpr,
):
    pid_g = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_g = tl.arange(0, G)
    head_ids = pid_g * G + offs_g
    head_mask = head_ids < N_HEADS

    m_i = tl.full([G, 1], float("-inf"), tl.float32)
    l_i = tl.zeros([G, 1], dtype=tl.float32)
    acc0 = tl.zeros([G, 256], dtype=tl.float32)
    if HAS_SECOND:
        acc1 = tl.zeros([G, 256], dtype=tl.float32)

    for s in tl.static_range(0, NUM_SPLITS):
        idx = (pid_b * NUM_GROUPS + pid_g) * NUM_SPLITS + s
        m_s = tl.load(m_ptr + idx * G + offs_g)[:, None]
        l_s = tl.load(l_ptr + idx * G + offs_g)[:, None]
        m_new = tl.maximum(m_i, m_s)
        safe_alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        safe_beta = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_s - m_new))
        p_base = part_ptr + idx * (G * KV_LORA_RANK)
        dv0 = tl.arange(0, 256)
        p0 = tl.load(p_base + offs_g[:, None] * KV_LORA_RANK + dv0[None, :],
                     mask=dv0[None, :] < KV_LORA_RANK, other=0.0)
        acc0 = acc0 * safe_alpha + safe_beta * p0
        if HAS_SECOND:
            dv1 = 256 + tl.arange(0, 256)
            p1 = tl.load(p_base + offs_g[:, None] * KV_LORA_RANK + dv1[None, :],
                         mask=dv1[None, :] < KV_LORA_RANK, other=0.0)
            acc1 = acc1 * safe_alpha + safe_beta * p1
        l_i = l_i * safe_alpha + safe_beta * l_s
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_base = out_ptr + pid_b * stride_ob + head_ids[:, None] * stride_oh
    dv0 = tl.arange(0, 256)
    o0 = (acc0 * inv_l).to(out_ptr.dtype.element_ty)
    tl.store(out_base + dv0[None, :], o0,
             mask=head_mask[:, None] & (dv0[None, :] < KV_LORA_RANK))
    if HAS_SECOND:
        dv1 = 256 + tl.arange(0, 256)
        o1 = (acc1 * inv_l).to(out_ptr.dtype.element_ty)
        tl.store(out_base + dv1[None, :], o1,
                 mask=head_mask[:, None] & (dv1[None, :] < KV_LORA_RANK))


@triton.jit
def _mla_elementwise_kernel(
    q_ptr, kv_ptr, out_ptr,
    starts_ptr, lens_ptr,
    stride_qb, stride_qh, stride_kvt,
    stride_ob, stride_oh,
    kv_lora_rank: tl.constexpr,
    rope_dim: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_b = tl.program_id(1)
    seq_start = tl.load(starts_ptr + pid_b)
    seq_len = tl.load(lens_ptr + pid_b)

    offs_l = tl.arange(0, BLOCK_L)
    offs_r = tl.arange(0, BLOCK_R)
    mask_l = offs_l < kv_lora_rank
    mask_r = offs_r < rope_dim

    q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh
    q_l = tl.load(q_base + offs_l, mask=mask_l, other=0.0).to(tl.float32)
    q_r = tl.load(q_base + kv_lora_rank + offs_r, mask=mask_r, other=0.0).to(tl.float32)

    m_i = tl.full([1], float("-inf"), tl.float32)
    l_i = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([BLOCK_L], dtype=tl.float32)

    kv_batch = kv_ptr + seq_start * stride_kvt
    for start_n in range(0, seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seq_len
        row_off = offs_n[:, None] * stride_kvt
        k_l = tl.load(kv_batch + row_off + offs_l[None, :],
                      mask=mask_n[:, None] & mask_l[None, :], other=0.0).to(tl.float32)
        s = tl.sum(k_l * q_l[None, :], axis=1)
        k_r = tl.load(kv_batch + row_off + (kv_lora_rank + offs_r)[None, :],
                      mask=mask_n[:, None] & mask_r[None, :], other=0.0).to(tl.float32)
        s += tl.sum(k_r * q_r[None, :], axis=1)
        s = tl.where(mask_n, s * SCALE, float("-inf"))
        row_max = tl.max(s, axis=0, keep_dims=True)
        m_new = tl.maximum(m_i, row_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0, keep_dims=True)
        acc = acc * alpha + tl.sum(p[:, None] * k_l, axis=0)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = acc * inv_l
    out_base = out_ptr + pid_b * stride_ob + pid_h * stride_oh
    tl.store(out_base + offs_l, out.to(out_ptr.dtype.element_ty), mask=mask_l)


class Model(nn.Module):

    def __init__(self, nhead: int, kv_lora_rank: int, qk_rope_head_dim: int) -> None:
        super().__init__()
        self.nhead = nhead
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = kv_lora_rank + qk_rope_head_dim
        self.v_head_dim = kv_lora_rank

    def _reference_forward(self, q, kv_cache, seq_lens):
        batch_size = seq_lens.shape[0]
        out = torch.empty(batch_size, self.nhead, self.v_head_dim, dtype=torch.float32, device=q.device)
        seq_lens_list = seq_lens.tolist()
        kv_offset = 0
        for i in range(batch_size):
            seq_len = int(seq_lens_list[i])
            kvc_i = kv_cache[kv_offset:kv_offset + seq_len].float()
            q_i = q[i].float().unsqueeze(0).unsqueeze(2)
            k_i = kvc_i.permute(1, 0, 2).expand(self.nhead, seq_len, self.qk_head_dim).unsqueeze(0)
            v_i = kvc_i[..., :self.kv_lora_rank].permute(1, 0, 2).expand(self.nhead, seq_len, self.v_head_dim).unsqueeze(0)
            o_i = F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=False)
            out[i] = o_i.squeeze(0).squeeze(1)
            kv_offset += seq_len
        return out.to(q.dtype)

    def forward(self, q: torch.Tensor, kv_cache: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        batch_size = seq_lens.shape[0]
        out = torch.empty(batch_size, self.nhead, self.v_head_dim, dtype=q.dtype, device=q.device)
        if batch_size == 0:
            return out
        R = self.kv_lora_rank
        RO = self.qk_rope_head_dim
        scale = 1.0 / math.sqrt(R + RO)
        if R > 512 or R <= 0 or RO <= 0:
            return self._reference_forward(q, kv_cache, seq_lens)

        q = q.contiguous()
        kv_cache = kv_cache.contiguous()
        lens = seq_lens.to(device=q.device)

        if q.dtype == torch.bfloat16 and kv_cache.dtype == torch.bfloat16:
            G = 16
            BN = 64
            groups = (self.nhead + G - 1) // G
            total_tokens = kv_cache.shape[0]
            avg_len = total_tokens // max(batch_size, 1)
            need = (192 + batch_size * groups - 1) // (batch_size * groups)
            max_by_len = max(1, avg_len // BN)
            splits = max(1, min(16, need, max_by_len))
            has_second = R > 256
            num_groups = groups
            block_b = triton.next_power_of_2(batch_size)
            lat_chunks = (R + 63) // 64
            rope_chunks = (RO + 63) // 64
            if splits == 1:
                grid = (groups, batch_size, 1)
                _mla_dot_kernel[grid](
                    q, kv_cache, out, out, out, out, lens,
                    q.stride(0), q.stride(1), kv_cache.stride(0),
                    out.stride(0), out.stride(1),
                    batch_size, self.nhead,
                    BLOCK_B=block_b, NUM_GROUPS=num_groups, NUM_SPLITS=1, DIRECT=True,
                    G=G, KV_LORA_RANK=R, ROPE_DIM=RO,
                    LAT_CHUNKS=lat_chunks, ROPE_CHUNKS=rope_chunks,
                    HAS_SECOND=has_second, BLOCK_N=BN, SCALE=scale,
                    num_warps=4, num_stages=1,
                )
            else:
                part = torch.empty((batch_size, groups, splits, G, R), dtype=torch.float32, device=q.device)
                mbuf = torch.empty((batch_size, groups, splits, G), dtype=torch.float32, device=q.device)
                lbuf = torch.empty((batch_size, groups, splits, G), dtype=torch.float32, device=q.device)
                grid = (groups, batch_size, splits)
                _mla_dot_kernel[grid](
                    q, kv_cache, out, part, mbuf, lbuf, lens,
                    q.stride(0), q.stride(1), kv_cache.stride(0),
                    out.stride(0), out.stride(1),
                    batch_size, self.nhead,
                    BLOCK_B=block_b, NUM_GROUPS=num_groups, NUM_SPLITS=splits, DIRECT=False,
                    G=G, KV_LORA_RANK=R, ROPE_DIM=RO,
                    LAT_CHUNKS=lat_chunks, ROPE_CHUNKS=rope_chunks,
                    HAS_SECOND=has_second, BLOCK_N=BN, SCALE=scale,
                    num_warps=4, num_stages=1,
                )
                _mla_combine_kernel[(groups, batch_size)](
                    part, mbuf, lbuf, out,
                    out.stride(0), out.stride(1),
                    self.nhead,
                    NUM_GROUPS=num_groups, NUM_SPLITS=splits, G=G,
                    KV_LORA_RANK=R, HAS_SECOND=has_second,
                    num_warps=4, num_stages=1,
                )
            return out

        # generic elementwise fallback (fp16 / fp32 etc.)
        starts = torch.zeros(batch_size + 1, dtype=torch.int32, device=q.device)
        starts[1:] = torch.cumsum(lens.to(torch.int32), 0)
        BLOCK_L = triton.next_power_of_2(R)
        BLOCK_R = triton.next_power_of_2(max(RO, 1))
        _mla_elementwise_kernel[(self.nhead, batch_size)](
            q, kv_cache, out, starts, lens.to(torch.int32),
            q.stride(0), q.stride(1), kv_cache.stride(0),
            out.stride(0), out.stride(1),
            kv_lora_rank=R, rope_dim=RO,
            BLOCK_L=BLOCK_L, BLOCK_R=BLOCK_R, BLOCK_N=16,
            SCALE=scale, num_warps=8, num_stages=1,
        )
        return out
