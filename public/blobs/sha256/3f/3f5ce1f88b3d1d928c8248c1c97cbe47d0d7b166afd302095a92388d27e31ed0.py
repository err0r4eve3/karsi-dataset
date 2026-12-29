import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmoe_tile_hist_kernel(
    ids_ptr,
    counts_ptr,
    N,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TILE_N: tl.constexpr,
):
    gid = tl.program_id(0).to(tl.int64)
    offs = gid * TILE_N + tl.arange(0, TILE_N)
    valid = offs < N
    raw = tl.load(ids_ptr + offs, mask=valid, other=E).to(tl.int32)
    safe = tl.where(valid & (raw >= 0) & (raw < E), raw, E)
    hist = tl.histogram(safe, BLOCK_E)
    e_offs = tl.arange(0, BLOCK_E)
    tl.store(counts_ptr + gid * E + e_offs, hist, mask=e_offs < E)


@triton.jit
def _fmoe_col_scan_kernel(
    counts_ptr,
    rel_offs_ptr,
    tot_e_ptr,
    G,
    E: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    eid = tl.program_id(0).to(tl.int64)
    g_offs = tl.arange(0, BLOCK_G)
    g_mask = g_offs < G
    col = tl.load(counts_ptr + g_offs.to(tl.int64) * E + eid, mask=g_mask, other=0).to(tl.int32)
    tot = tl.sum(col, axis=0)
    tl.store(tot_e_ptr + eid, tot)
    excl = tl.cumsum(col, axis=0) - col
    tl.store(rel_offs_ptr + g_offs.to(tl.int64) * E + eid, excl, mask=g_mask)


@triton.jit
def _fmoe_expert_prefix_kernel(
    tot_e_ptr,
    exp_base_ptr,
    exp_start_blk_ptr,
    exp_end_blk_ptr,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    e1d = tl.arange(0, BLOCK_E)
    e_valid = e1d < E
    tot_e = tl.load(tot_e_ptr + e1d, mask=e_valid, other=0).to(tl.int32)
    n_blks = tl.where(e_valid & (tot_e > 0), (tot_e + BLOCK_M - 1) // BLOCK_M, 0)
    padded_e = n_blks * BLOCK_M

    cum_pad = tl.cumsum(padded_e, axis=0)
    tl.store(exp_base_ptr + e1d, cum_pad - padded_e, mask=e_valid)

    cum_blk = tl.cumsum(n_blks, axis=0)
    tl.store(exp_start_blk_ptr + e1d, cum_blk - n_blks, mask=e_valid)
    tl.store(exp_end_blk_ptr + e1d, cum_blk, mask=e_valid)


@triton.jit
def _fmoe_fill_expert_blocks_kernel(
    exp_start_blk_ptr,
    exp_end_blk_ptr,
    expert_ids_ptr,
    MAX_BLKS_PER_EXP: tl.constexpr,
):
    eid = tl.program_id(0).to(tl.int32)
    s_blk = tl.load(exp_start_blk_ptr + eid)
    e_blk = tl.load(exp_end_blk_ptr + eid)
    cnt = e_blk - s_blk
    for off0 in range(0, MAX_BLKS_PER_EXP, 256):
        offs = off0 + tl.arange(0, 256)
        tl.store(expert_ids_ptr + s_blk + offs, eid, mask=offs < cnt)


@triton.jit
def _fmoe_det_scatter_kernel(
    ids_ptr,
    exp_base_ptr,
    rel_offs_ptr,
    sorted_out_ptr,
    N,
    E: tl.constexpr,
    TILE_N: tl.constexpr,
):
    gid = tl.program_id(0).to(tl.int64)
    local_i = tl.arange(0, TILE_N)
    g_offs = gid * TILE_N + local_i
    valid = g_offs < N
    ids = tl.load(ids_ptr + g_offs, mask=valid, other=-1).to(tl.int32)

    same_prev = (ids[:, None] == ids[None, :]) & (local_i[None, :] < local_i[:, None])
    intra_rank = tl.sum(same_prev.to(tl.int32), axis=1)
    in_range = valid & (ids >= 0) & (ids < E)
    safe_e = tl.where(in_range, ids, 0)
    ebase = tl.load(exp_base_ptr + safe_e, mask=in_range, other=0)
    rbase = tl.load(rel_offs_ptr + gid * E + safe_e, mask=in_range, other=0)
    tl.store(sorted_out_ptr + ebase + rbase + intra_rank, g_offs.to(tl.int32), mask=in_range)


@triton.jit
def _fmoe_decode_direct_s1_kernel(
    x_ptr,
    w1_ptr,
    ids_ptr,
    act_out_ptr,
    N_pairs,
    H,
    I,
    sx_t,
    sx_h,
    sw1_e,
    sw1_n,
    sw1_k,
    sact_m,
    sact_i,
    TOP_K: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pair_id = tl.program_id(0).to(tl.int64)
    pid_i = tl.program_id(1).to(tl.int64)
    if pair_id >= N_pairs:
        return

    eid = tl.load(ids_ptr + pair_id).to(tl.int64)
    tok_id = pair_id // TOP_K
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    i_valid = offs_i < I
    offs_k = tl.arange(0, BLOCK_K)

    acc_g = tl.zeros([BLOCK_I], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_I], dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        k_offs = k0 + offs_k
        k_mask = k_offs < H
        xv = tl.load(x_ptr + tok_id * sx_t + k_offs * sx_h, mask=k_mask, other=0.0).to(tl.float32)
        wg = tl.load(w1_ptr + eid * sw1_e + offs_i[:, None] * sw1_n + k_offs[None, :] * sw1_k, mask=i_valid[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        wu = tl.load(w1_ptr + eid * sw1_e + (I + offs_i)[:, None] * sw1_n + k_offs[None, :] * sw1_k, mask=i_valid[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        acc_g += tl.sum(wg * xv[None, :], axis=1)
        acc_u += tl.sum(wu * xv[None, :], axis=1)

    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(act_out_ptr + pair_id * sact_m + offs_i * sact_i, act, mask=i_valid)


@triton.jit
def _fmoe_decode_direct_s2_atomic_kernel(
    act_ptr,
    w2_ptr,
    ids_ptr,
    tw_ptr,
    out_ptr,
    N_pairs,
    H,
    I,
    sact_m,
    sact_i,
    sw2_e,
    sw2_h,
    sw2_i,
    so_t,
    so_h,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pair_id = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if pair_id >= N_pairs:
        return

    eid = tl.load(ids_ptr + pair_id).to(tl.int64)
    tw = tl.load(tw_ptr + pair_id).to(tl.float32)
    tok_id = pair_id // TOP_K

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_valid = offs_h < H
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k0 in range(0, I, BLOCK_K):
        k_offs = k0 + offs_k
        k_mask = k_offs < I
        av = tl.load(act_ptr + pair_id * sact_m + k_offs * sact_i, mask=k_mask, other=0.0)
        wv = tl.load(w2_ptr + eid * sw2_e + offs_h[:, None] * sw2_h + k_offs[None, :] * sw2_i, mask=h_valid[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(wv * av[None, :], axis=1)

    tl.atomic_add(out_ptr + tok_id * so_t + offs_h * so_h, acc * tw, mask=h_valid)


@triton.jit
def _fmoe_stage1_swiglu_v2_kernel(
    x_ptr,
    w1_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    act_out_ptr,
    N_pairs,
    H,
    I,
    sx_t,
    sx_h,
    sw1_e,
    sw1_n,
    sw1_k,
    sact_m,
    sact_i,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_i = tl.program_id(1).to(tl.int64)

    eid = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if eid < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_ids_ptr + offs_m).to(tl.int64)
    m_valid = pair_ids < N_pairs
    tok_ids = tl.where(m_valid, pair_ids // TOP_K, 0)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    i_valid = offs_i < I
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + tok_ids[:, None] * sx_t + offs_k[None, :] * sx_h
    wg_ptrs = w1_ptr + eid * sw1_e + offs_i[None, :] * sw1_n + offs_k[:, None] * sw1_k
    wu_ptrs = w1_ptr + eid * sw1_e + (I + offs_i)[None, :] * sw1_n + offs_k[:, None] * sw1_k

    acc_g = tl.zeros([BLOCK_M, BLOCK_I], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_I], dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        k_rem = H - k0
        k_mask = offs_k < k_rem
        x_tile = tl.load(x_ptrs, mask=m_valid[:, None] & k_mask[None, :], other=0.0)
        wg_tile = tl.load(wg_ptrs, mask=i_valid[None, :] & k_mask[:, None], other=0.0)
        wu_tile = tl.load(wu_ptrs, mask=i_valid[None, :] & k_mask[:, None], other=0.0)
        acc_g += tl.dot(x_tile, wg_tile)
        acc_u += tl.dot(x_tile, wu_tile)
        x_ptrs += BLOCK_K * sx_h
        wg_ptrs += BLOCK_K * sw1_k
        wu_ptrs += BLOCK_K * sw1_k

    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    safe_pair = tl.where(m_valid, pair_ids, 0)
    tl.store(
        act_out_ptr + safe_pair[:, None] * sact_m + offs_i[None, :] * sact_i,
        act,
        mask=m_valid[:, None] & i_valid[None, :],
    )


@triton.jit
def _fmoe_stage2_atomic_epilogue_kernel(
    act_ptr,
    w2_ptr,
    tw_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    out_ptr,
    N_pairs,
    H,
    I,
    sact_m,
    sact_i,
    sw2_e,
    sw2_h,
    sw2_i,
    so_t,
    so_h,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    eid = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if eid < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_ids_ptr + offs_m).to(tl.int64)
    m_valid = pair_ids < N_pairs
    safe_pair = tl.where(m_valid, pair_ids, 0)
    tok_ids = safe_pair // TOP_K

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_valid = offs_h < H
    offs_k = tl.arange(0, BLOCK_K)

    act_ptrs = act_ptr + safe_pair[:, None] * sact_m + offs_k[None, :] * sact_i
    w2_ptrs = w2_ptr + eid * sw2_e + offs_h[None, :] * sw2_h + offs_k[:, None] * sw2_i

    w_dtype = w2_ptr.dtype.element_ty
    acc = tl.zeros([BLOCK_M, BLOCK_H], dtype=tl.float32)
    for k0 in range(0, I, BLOCK_K):
        k_rem = I - k0
        k_mask = offs_k < k_rem
        act_f32 = tl.load(act_ptrs, mask=m_valid[:, None] & k_mask[None, :], other=0.0)
        w2_tile = tl.load(w2_ptrs, mask=h_valid[None, :] & k_mask[:, None], other=0.0)
        act_hi = act_f32.to(w_dtype)
        act_lo = (act_f32 - act_hi.to(tl.float32)).to(w_dtype)
        acc += tl.dot(act_hi, w2_tile) + tl.dot(act_lo, w2_tile)
        act_ptrs += BLOCK_K * sact_i
        w2_ptrs += BLOCK_K * sw2_i

    tw = tl.load(tw_ptr + safe_pair, mask=m_valid, other=0.0).to(tl.float32)
    scaled = acc * tw[:, None]
    tl.atomic_add(
        out_ptr + tok_ids[:, None] * so_t + offs_h[None, :] * so_h,
        scaled,
        mask=m_valid[:, None] & h_valid[None, :],
    )


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class Model(nn.Module):
    def __init__(self, num_experts: int, intermediate_size: int, top_k: int) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.intermediate_size = int(intermediate_size)
        self.top_k = int(top_k)
        self.block_e_hist = _next_pow2(max(2, self.num_experts + 1))
        self.block_e_scan = _next_pow2(max(2, self.num_experts))

    def forward(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        T, H = hidden_states.shape
        I = self.intermediate_size
        dev = hidden_states.device
        if T == 0:
            return torch.empty((0, H), dtype=torch.float32, device=dev)

        flat_ids = topk_ids.contiguous().view(-1)
        flat_tw = topk_weights.contiguous().view(-1)
        n_pairs = flat_ids.numel()

        out = torch.zeros((T, H), dtype=torch.float32, device=dev)
        act_buf = torch.empty((n_pairs, I), dtype=torch.float32, device=dev)

        # Decode fast path (e.g. T=1..4, n_pairs <= 16): skip 5-kernel sorting entirely and stream expert GEMVs in parallel!
        if n_pairs <= 16:
            bi = 32
            _fmoe_decode_direct_s1_kernel[(n_pairs, (I + bi - 1) // bi)](
                hidden_states,
                w1,
                flat_ids,
                act_buf,
                n_pairs,
                H,
                I,
                hidden_states.stride(0),
                hidden_states.stride(1),
                w1.stride(0),
                w1.stride(1),
                w1.stride(2),
                act_buf.stride(0),
                act_buf.stride(1),
                TOP_K=self.top_k,
                BLOCK_I=bi,
                BLOCK_K=128,
                num_warps=4,
            )
            bh = 32
            _fmoe_decode_direct_s2_atomic_kernel[(n_pairs, (H + bh - 1) // bh)](
                act_buf,
                w2,
                flat_ids,
                flat_tw,
                out,
                n_pairs,
                H,
                I,
                act_buf.stride(0),
                act_buf.stride(1),
                w2.stride(0),
                w2.stride(1),
                w2.stride(2),
                out.stride(0),
                out.stride(1),
                TOP_K=self.top_k,
                BLOCK_H=bh,
                BLOCK_K=128,
                num_warps=4,
            )
            return out

        # Choose BLOCK_M adaptively by average tokens per expert so 128-expert medium batches don't waste 75% padding!
        avg_per_exp = n_pairs // max(1, self.num_experts)
        block_m = 32 if avg_per_exp < 48 else 64
        tile_n = 64
        g = (n_pairs + tile_n - 1) // tile_n
        block_g = _next_pow2(max(2, g))

        counts = torch.empty((g, self.num_experts), dtype=torch.int32, device=dev)
        rel_offs = torch.empty((g, self.num_experts), dtype=torch.int32, device=dev)
        tot_e = torch.empty((self.num_experts,), dtype=torch.int32, device=dev)
        exp_base = torch.empty((self.num_experts,), dtype=torch.int32, device=dev)
        exp_start = torch.empty((self.num_experts,), dtype=torch.int32, device=dev)
        exp_end = torch.empty((self.num_experts,), dtype=torch.int32, device=dev)

        _fmoe_tile_hist_kernel[(g,)](
            flat_ids, counts, n_pairs, E=self.num_experts, BLOCK_E=self.block_e_hist, TILE_N=tile_n, num_warps=2
        )
        _fmoe_col_scan_kernel[(self.num_experts,)](
            counts, rel_offs, tot_e, g, E=self.num_experts, BLOCK_G=block_g, num_warps=4 if block_g >= 256 else 2
        )
        _fmoe_expert_prefix_kernel[(1,)](
            tot_e, exp_base, exp_start, exp_end, E=self.num_experts, BLOCK_E=self.block_e_scan, BLOCK_M=block_m, num_warps=2
        )

        max_blocks = (n_pairs + block_m - 1) // block_m + self.num_experts
        max_pad = max_blocks * block_m
        sorted_buf = torch.full((max_pad,), n_pairs, dtype=torch.int32, device=dev)
        expert_buf = torch.full((max_blocks,), -1, dtype=torch.int32, device=dev)

        max_blks_per_exp = ((n_pairs + block_m - 1) // block_m) + 1
        _fmoe_fill_expert_blocks_kernel[(self.num_experts,)](
            exp_start, exp_end, expert_buf, MAX_BLKS_PER_EXP=max_blks_per_exp, num_warps=2
        )
        _fmoe_det_scatter_kernel[(g,)](
            flat_ids, exp_base, rel_offs, sorted_buf, n_pairs, E=self.num_experts, TILE_N=tile_n, num_warps=2
        )

        block_i = 64
        _fmoe_stage1_swiglu_v2_kernel[(max_blocks, (I + block_i - 1) // block_i)](
            hidden_states,
            w1,
            sorted_buf,
            expert_buf,
            act_buf,
            n_pairs,
            H,
            I,
            hidden_states.stride(0),
            hidden_states.stride(1),
            w1.stride(0),
            w1.stride(1),
            w1.stride(2),
            act_buf.stride(0),
            act_buf.stride(1),
            TOP_K=self.top_k,
            BLOCK_M=block_m,
            BLOCK_I=block_i,
            BLOCK_K=32,
            num_warps=4,
            num_stages=3,
        )

        block_h = 128 if H >= 128 else 64
        _fmoe_stage2_atomic_epilogue_kernel[(max_blocks, (H + block_h - 1) // block_h)](
            act_buf,
            w2,
            flat_tw,
            sorted_buf,
            expert_buf,
            out,
            n_pairs,
            H,
            I,
            act_buf.stride(0),
            act_buf.stride(1),
            w2.stride(0),
            w2.stride(1),
            w2.stride(2),
            out.stride(0),
            out.stride(1),
            TOP_K=self.top_k,
            BLOCK_M=block_m,
            BLOCK_H=block_h,
            BLOCK_K=32,
            num_warps=4,
            num_stages=3,
        )
        return out
