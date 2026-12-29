import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _encode_e4m3fnuz_rne(x):
    xc = tl.minimum(240.0, tl.maximum(-240.0, x))
    ax = tl.abs(xc)
    sign_bit = tl.where(xc < 0.0, 0x80, 0)
    abits = ax.to(tl.int32, bitcast=True)
    sub_magic = ((ax * 1024.0 + 12582912.0).to(tl.int32, bitcast=True)) - 0x4B400000
    lsb = (abits >> 20) & 1
    rounded = abits + 0x7FFFF + lsb
    r_exp = ((rounded >> 23) & 0xFF) - 119
    r_mant = (rounded >> 20) & 0x7
    norm_code7 = tl.minimum(0x7F, tl.maximum(0, (r_exp << 3) | r_mant))
    code7 = tl.where(ax < 0.0078125, sub_magic, norm_code7)
    return tl.where(code7 == 0, 0, sign_bit | code7).to(tl.uint8)


@triton.jit
def _decode_e4m3fnuz_f32(u_u8):
    u = u_u8.to(tl.int32)
    sign_f = tl.where((u & 0x80) != 0, -1.0, 1.0)
    exp = (u >> 3) & 0xF
    mant = u & 0x7
    scale_norm = ((exp + 116) << 23).to(tl.float32, bitcast=True)
    mag = tl.where(exp > 0, (8 + mant).to(tl.float32) * scale_norm, mant.to(tl.float32) * 0.0009765625)
    return tl.where((exp == 0) & (mant == 0), 0.0, sign_f * mag)


@triton.jit
def _unpack_e4m3fnuz_to_bf16_elem_kernel(u8_ptr, bf16_ptr, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elems
    u16 = tl.load(u8_ptr + offs, mask=m, other=0).to(tl.uint16)
    sign16 = (u16 & 0x80) << 8
    raw = (sign16 | (((u16 & 0x7F) << 4) + 0x3B80)).to(tl.bfloat16, bitcast=True)
    sub_bias = (sign16 | 0x3B80).to(tl.bfloat16, bitcast=True)
    diff = raw - sub_bias
    bf = tl.where((u16 & 0x78) == 0, diff + diff, raw)
    tl.store(bf16_ptr + offs, bf, mask=m)


@triton.jit
def _fp8m_tile_hist_kernel(ids_ptr, counts_ptr, N, E: tl.constexpr, BLOCK_E: tl.constexpr, TILE_N: tl.constexpr):
    gid = tl.program_id(0).to(tl.int64)
    offs = gid * TILE_N + tl.arange(0, TILE_N)
    valid = offs < N
    raw = tl.load(ids_ptr + offs, mask=valid, other=E).to(tl.int32)
    safe = tl.where(valid & (raw >= 0) & (raw < E), raw, E)
    hist = tl.histogram(safe, BLOCK_E)
    e_offs = tl.arange(0, BLOCK_E)
    tl.store(counts_ptr + gid * E + e_offs, hist, mask=e_offs < E)


@triton.jit
def _fp8m_col_scan_kernel(counts_ptr, rel_offs_ptr, tot_e_ptr, G, E: tl.constexpr, BLOCK_G: tl.constexpr):
    eid = tl.program_id(0).to(tl.int64)
    g_offs = tl.arange(0, BLOCK_G)
    g_mask = g_offs < G
    col = tl.load(counts_ptr + g_offs.to(tl.int64) * E + eid, mask=g_mask, other=0).to(tl.int32)
    tot = tl.sum(col, axis=0)
    tl.store(tot_e_ptr + eid, tot)
    excl = tl.cumsum(col, axis=0) - col
    tl.store(rel_offs_ptr + g_offs.to(tl.int64) * E + eid, excl, mask=g_mask)


@triton.jit
def _fp8m_expert_prefix_kernel(tot_e_ptr, exp_base_ptr, exp_start_ptr, exp_end_ptr, E: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_M: tl.constexpr):
    e1d = tl.arange(0, BLOCK_E)
    e_valid = e1d < E
    tot_e = tl.load(tot_e_ptr + e1d, mask=e_valid, other=0).to(tl.int32)
    n_blks = tl.where(e_valid & (tot_e > 0), (tot_e + BLOCK_M - 1) // BLOCK_M, 0)
    padded_e = n_blks * BLOCK_M
    cum_pad = tl.cumsum(padded_e, axis=0)
    tl.store(exp_base_ptr + e1d, cum_pad - padded_e, mask=e_valid)
    cum_blk = tl.cumsum(n_blks, axis=0)
    tl.store(exp_start_ptr + e1d, cum_blk - n_blks, mask=e_valid)
    tl.store(exp_end_ptr + e1d, cum_blk, mask=e_valid)


@triton.jit
def _fp8m_fill_expert_blocks_kernel(exp_start_ptr, exp_end_ptr, expert_ids_ptr, MAX_BLKS_PER_EXP: tl.constexpr):
    eid = tl.program_id(0).to(tl.int32)
    s_blk = tl.load(exp_start_ptr + eid)
    e_blk = tl.load(exp_end_ptr + eid)
    cnt = e_blk - s_blk
    for off0 in range(0, MAX_BLKS_PER_EXP, 256):
        offs = off0 + tl.arange(0, 256)
        tl.store(expert_ids_ptr + s_blk + offs, eid, mask=offs < cnt)


@triton.jit
def _fp8m_det_scatter_kernel(ids_ptr, exp_base_ptr, rel_offs_ptr, sorted_out_ptr, N, E: tl.constexpr, TILE_N: tl.constexpr):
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
def _fp8m_cast_f32_to_fnuz_kernel(f32_ptr, u8_ptr, total_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_elems
    v = tl.load(f32_ptr + offs, mask=mask, other=0.0)
    enc = tl.where((v != v) | (tl.abs(v) >= 248.0), 0x80, _encode_e4m3fnuz_rne(v).to(tl.int32)).to(tl.uint8)
    tl.store(u8_ptr + offs, enc, mask=mask)


@triton.jit
def _fp8m_decode_direct_s1_kernel(
    x_u8_ptr,
    as_ptr,
    w1_u8_ptr,
    fc1s_ptr,
    ids_ptr,
    act_out_ptr,
    N_pairs,
    I,
    num_h_blks,
    sx_t,
    sx_h,
    sas_t,
    sas_k,
    sw1_e,
    sw1_n,
    sw1_k,
    s1s_e,
    s1s_n,
    s1s_k,
    sact_m,
    sact_i,
    TOP_K: tl.constexpr,
    BLK_N: tl.constexpr,
    BLK_K: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pair_id = tl.program_id(0).to(tl.int64)
    pid_i = tl.program_id(1).to(tl.int64)
    if pair_id >= N_pairs:
        return
    eid = tl.load(ids_ptr + pair_id).to(tl.int64)
    tok_id = pair_id // TOP_K

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    i_valid = offs_i < I
    g_nblk = offs_i // BLK_N
    u_nblk = (I + offs_i) // BLK_N
    offs_k = tl.arange(0, BLK_K)

    acc_g = tl.zeros([BLOCK_I], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_I], dtype=tl.float32)
    for kb in range(0, num_h_blks):
        k_cols = kb * BLK_K + offs_k
        xv = _decode_e4m3fnuz_f32(tl.load(x_u8_ptr + tok_id * sx_t + k_cols * sx_h))
        wg = _decode_e4m3fnuz_f32(tl.load(w1_u8_ptr + eid * sw1_e + offs_i[:, None] * sw1_n + k_cols[None, :] * sw1_k, mask=i_valid[:, None], other=0))
        wu = _decode_e4m3fnuz_f32(tl.load(w1_u8_ptr + eid * sw1_e + (I + offs_i)[:, None] * sw1_n + k_cols[None, :] * sw1_k, mask=i_valid[:, None], other=0))
        a_sc = tl.load(as_ptr + tok_id * sas_t + kb * sas_k)
        wg_sc = tl.load(fc1s_ptr + eid * s1s_e + g_nblk * s1s_n + kb * s1s_k, mask=i_valid, other=0.0)
        wu_sc = tl.load(fc1s_ptr + eid * s1s_e + u_nblk * s1s_n + kb * s1s_k, mask=i_valid, other=0.0)
        acc_g += tl.sum(wg * xv[None, :], axis=1) * (a_sc * wg_sc)
        acc_u += tl.sum(wu * xv[None, :], axis=1) * (a_sc * wu_sc)

    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(act_out_ptr + pair_id * sact_m + offs_i * sact_i, act, mask=i_valid)


@triton.jit
def _fp8m_decode_direct_s2_kernel(
    act_ptr,
    w2_u8_ptr,
    fc2s_ptr,
    ids_ptr,
    tw_ptr,
    out_f32_ptr,
    N_pairs,
    H,
    num_i_blks,
    sact_m,
    sact_i,
    sw2_e,
    sw2_h,
    sw2_i,
    s2s_e,
    s2s_h,
    s2s_i,
    so_t,
    so_h,
    TOP_K: tl.constexpr,
    BLK_N: tl.constexpr,
    BLK_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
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
    h_blk = offs_h // BLK_K
    offs_k = tl.arange(0, BLK_N)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for ib in range(0, num_i_blks):
        i_cols = ib * BLK_N + offs_k
        av = tl.load(act_ptr + pair_id * sact_m + i_cols * sact_i)
        wv = _decode_e4m3fnuz_f32(tl.load(w2_u8_ptr + eid * sw2_e + offs_h[:, None] * sw2_h + i_cols[None, :] * sw2_i, mask=h_valid[:, None], other=0))
        w2_sc = tl.load(fc2s_ptr + eid * s2s_e + h_blk * s2s_h + ib * s2s_i, mask=h_valid, other=0.0)
        acc += tl.sum(wv * av[None, :], axis=1) * w2_sc

    tl.atomic_add(out_f32_ptr + tok_id * so_t + offs_h * so_h, acc * tw, mask=h_valid)


@triton.jit
def _fp8m_s1_bf16_cpasync_kernel(
    x_bf_ptr,
    as_ptr,
    w1_bf_ptr,
    fc1s_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    act_out_ptr,
    N_pairs,
    I,
    num_h_blks,
    sx_t,
    sas_t,
    sas_k,
    sw1_e,
    sw1_n,
    s1s_e,
    s1s_n,
    s1s_k,
    sact_m,
    sact_i,
    TOP_K: tl.constexpr,
    BLK_N: tl.constexpr,
    BLK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_I: tl.constexpr,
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
    g_nblk = (pid_i * BLOCK_I) // BLK_N
    u_nblk = (I + pid_i * BLOCK_I) // BLK_N

    acc_g = tl.zeros([BLOCK_M, BLOCK_I], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_I], dtype=tl.float32)
    offs_k = tl.arange(0, BLK_K)

    x_ptrs = x_bf_ptr + tok_ids[:, None] * sx_t + offs_k[None, :]
    wg_ptrs = w1_bf_ptr + eid * sw1_e + offs_i[:, None] * sw1_n + offs_k[None, :]
    wu_ptrs = w1_bf_ptr + eid * sw1_e + (I + offs_i)[:, None] * sw1_n + offs_k[None, :]

    for kb in range(0, num_h_blks):
        x_bf = tl.load(x_ptrs, mask=m_valid[:, None], other=0.0)
        wg_bf = tl.load(wg_ptrs, mask=i_valid[:, None], other=0.0)
        wu_bf = tl.load(wu_ptrs, mask=i_valid[:, None], other=0.0)
        a_sc = tl.load(as_ptr + tok_ids * sas_t + kb * sas_k, mask=m_valid, other=0.0)
        wg_sc = tl.load(fc1s_ptr + eid * s1s_e + g_nblk * s1s_n + kb * s1s_k)
        wu_sc = tl.load(fc1s_ptr + eid * s1s_e + u_nblk * s1s_n + kb * s1s_k)
        acc_g += tl.dot(x_bf, tl.trans(wg_bf)) * (a_sc[:, None] * wg_sc)
        acc_u += tl.dot(x_bf, tl.trans(wu_bf)) * (a_sc[:, None] * wu_sc)
        x_ptrs += BLK_K
        wg_ptrs += BLK_K
        wu_ptrs += BLK_K

    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    safe_pair = tl.where(m_valid, pair_ids, 0)
    tl.store(act_out_ptr + safe_pair[:, None] * sact_m + offs_i[None, :] * sact_i, act, mask=m_valid[:, None] & i_valid[None, :])


@triton.jit
def _fp8m_s2_bf16_cpasync_kernel(
    act_f32_ptr,
    w2_bf_ptr,
    fc2s_ptr,
    tw_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    out_f32_ptr,
    N_pairs,
    H,
    num_i_blks,
    sact_m,
    sw2_e,
    sw2_h,
    s2s_e,
    s2s_h,
    s2s_i,
    so_t,
    so_h,
    TOP_K: tl.constexpr,
    BLK_N: tl.constexpr,
    BLK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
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
    h_blk_scalar = (pid_h * BLOCK_H) // BLK_K
    offs_k = tl.arange(0, BLK_N)

    acc = tl.zeros([BLOCK_M, BLOCK_H], dtype=tl.float32)
    act_ptrs = act_f32_ptr + safe_pair[:, None] * sact_m + offs_k[None, :]
    w2_ptrs = w2_bf_ptr + eid * sw2_e + offs_h[:, None] * sw2_h + offs_k[None, :]

    for ib in range(0, num_i_blks):
        act_f32 = tl.load(act_ptrs, mask=m_valid[:, None], other=0.0)
        w2_bf_t = tl.trans(tl.load(w2_ptrs, mask=h_valid[:, None], other=0.0))
        act_hi = act_f32.to(tl.bfloat16)
        act_lo = (act_f32 - act_hi.to(tl.float32)).to(tl.bfloat16)
        w2_sc = tl.load(fc2s_ptr + eid * s2s_e + h_blk_scalar * s2s_h + ib * s2s_i)
        sub = tl.dot(act_hi, w2_bf_t)
        sub = tl.dot(act_lo, w2_bf_t, sub)
        acc += sub * w2_sc
        act_ptrs += BLK_N
        w2_ptrs += BLK_N

    tw = tl.load(tw_ptr + safe_pair, mask=m_valid, other=0.0).to(tl.float32)
    tl.atomic_add(out_f32_ptr + tok_ids[:, None] * so_t + offs_h[None, :] * so_h, acc * tw[:, None], mask=m_valid[:, None] & h_valid[None, :])


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class Model(nn.Module):
    def __init__(
        self, num_experts: int, intermediate_size: int, top_k: int, scale_block_n: int = 128, scale_block_k: int = 128
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.intermediate_size = int(intermediate_size)
        self.top_k = int(top_k)
        self.scale_block_n = int(scale_block_n)
        self.scale_block_k = int(scale_block_k)
        self.block_e_hist = _next_pow2(max(2, self.num_experts + 1))
        self.block_e_scan = _next_pow2(max(2, self.num_experts))

    def forward(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        a_scale: torch.Tensor,
        fc1_scale: torch.Tensor,
        fc2_scale: torch.Tensor,
    ) -> torch.Tensor:
        T, H = hidden_states.shape
        I = self.intermediate_size
        dev = hidden_states.device
        out_u8 = torch.empty((T, H), dtype=torch.uint8, device=dev)
        if T == 0:
            return out_u8.view(hidden_states.dtype)

        x_u8 = hidden_states.contiguous().view(torch.uint8)
        w1_u8 = w1.contiguous().view(torch.uint8)
        w2_u8 = w2.contiguous().view(torch.uint8)
        flat_ids = topk_ids.contiguous().view(-1)
        flat_tw = topk_weights.contiguous().view(-1)
        n_pairs = flat_ids.numel()
        out_f32 = torch.zeros((T, H), dtype=torch.float32, device=dev)

        if n_pairs <= 32:
            act_f32 = torch.empty((n_pairs, I), dtype=torch.float32, device=dev)
            bi = 32
            _fp8m_decode_direct_s1_kernel[(n_pairs, (I + bi - 1) // bi)](
                x_u8, a_scale, w1_u8, fc1_scale, flat_ids, act_f32,
                n_pairs, I, H // self.scale_block_k,
                x_u8.stride(0), x_u8.stride(1), a_scale.stride(0), a_scale.stride(1),
                w1_u8.stride(0), w1_u8.stride(1), w1_u8.stride(2),
                fc1_scale.stride(0), fc1_scale.stride(1), fc1_scale.stride(2),
                act_f32.stride(0), act_f32.stride(1),
                TOP_K=self.top_k, BLK_N=self.scale_block_n, BLK_K=self.scale_block_k, BLOCK_I=bi,
                num_warps=4,
            )
            bh = 32
            _fp8m_decode_direct_s2_kernel[(n_pairs, (H + bh - 1) // bh)](
                act_f32, w2_u8, fc2_scale, flat_ids, flat_tw, out_f32,
                n_pairs, H, I // self.scale_block_n,
                act_f32.stride(0), act_f32.stride(1),
                w2_u8.stride(0), w2_u8.stride(1), w2_u8.stride(2),
                fc2_scale.stride(0), fc2_scale.stride(1), fc2_scale.stride(2),
                out_f32.stride(0), out_f32.stride(1),
                TOP_K=self.top_k, BLK_N=self.scale_block_n, BLK_K=self.scale_block_k, BLOCK_H=bh,
                num_warps=4,
            )
            tot = T * H
            _fp8m_cast_f32_to_fnuz_kernel[((tot + 511) // 512,)](out_f32, out_u8, tot, BLOCK=512, num_warps=4)
            return out_u8.view(hidden_states.dtype)

        avg_per_exp = n_pairs // max(1, self.num_experts)
        block_m = 32 if avg_per_exp < 180 else 64
        tile_n = 64
        g = (n_pairs + tile_n - 1) // tile_n
        block_g = _next_pow2(max(2, g))

        counts = torch.empty((g, self.num_experts), dtype=torch.int32, device=dev)
        rel_offs = torch.empty((g, self.num_experts), dtype=torch.int32, device=dev)
        tot_e = torch.empty((self.num_experts,), dtype=torch.int32, device=dev)
        exp_base = torch.empty((self.num_experts,), dtype=torch.int32, device=dev)
        exp_start = torch.empty((self.num_experts,), dtype=torch.int32, device=dev)
        exp_end = torch.empty((self.num_experts,), dtype=torch.int32, device=dev)

        _fp8m_tile_hist_kernel[(g,)](flat_ids, counts, n_pairs, E=self.num_experts, BLOCK_E=self.block_e_hist, TILE_N=tile_n, num_warps=2)
        _fp8m_col_scan_kernel[(self.num_experts,)](counts, rel_offs, tot_e, g, E=self.num_experts, BLOCK_G=block_g, num_warps=4 if block_g >= 256 else 2)
        _fp8m_expert_prefix_kernel[(1,)](tot_e, exp_base, exp_start, exp_end, E=self.num_experts, BLOCK_E=self.block_e_scan, BLOCK_M=block_m, num_warps=2)

        max_blocks = (n_pairs + block_m - 1) // block_m + self.num_experts
        sorted_buf = torch.full((max_blocks * block_m,), n_pairs, dtype=torch.int32, device=dev)
        expert_buf = torch.full((max_blocks,), -1, dtype=torch.int32, device=dev)

        _fp8m_fill_expert_blocks_kernel[(self.num_experts,)](exp_start, exp_end, expert_buf, MAX_BLKS_PER_EXP=((n_pairs + block_m - 1) // block_m) + 1, num_warps=2)
        _fp8m_det_scatter_kernel[(g,)](flat_ids, exp_base, rel_offs, sorted_buf, n_pairs, E=self.num_experts, TILE_N=tile_n, num_warps=2)

        # Stage 1: Staged lossless BF16 pre-unpack (freed immediately after Stage 1 to cap peak VRAM <= 3 GiB)
        x_bf = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        w1_bf = torch.empty(w1_u8.shape, dtype=torch.bfloat16, device=dev)
        _unpack_e4m3fnuz_to_bf16_elem_kernel[(triton.cdiv(x_u8.numel(), 1024),)](x_u8, x_bf, x_u8.numel(), BLOCK=1024, num_warps=4)
        _unpack_e4m3fnuz_to_bf16_elem_kernel[(triton.cdiv(w1_u8.numel(), 1024),)](w1_u8, w1_bf, w1_u8.numel(), BLOCK=1024, num_warps=8)

        act_f32 = torch.empty((n_pairs, I), dtype=torch.float32, device=dev)
        block_i = 64
        _fp8m_s1_bf16_cpasync_kernel[(max_blocks, (I + block_i - 1) // block_i)](
            x_bf, a_scale, w1_bf, fc1_scale, sorted_buf, expert_buf, act_f32,
            n_pairs, I, H // self.scale_block_k,
            x_bf.stride(0), a_scale.stride(0), a_scale.stride(1),
            w1_bf.stride(0), w1_bf.stride(1),
            fc1_scale.stride(0), fc1_scale.stride(1), fc1_scale.stride(2),
            act_f32.stride(0), act_f32.stride(1),
            TOP_K=self.top_k, BLK_N=self.scale_block_n, BLK_K=self.scale_block_k,
            BLOCK_M=block_m, BLOCK_I=block_i,
            num_warps=4, num_stages=2,
        )
        del x_bf, w1_bf

        # Stage 2: Staged lossless BF16 pre-unpack for w2 (<= 1.5 GiB) + Dual-BF16 residual MMA
        w2_bf = torch.empty(w2_u8.shape, dtype=torch.bfloat16, device=dev)
        _unpack_e4m3fnuz_to_bf16_elem_kernel[(triton.cdiv(w2_u8.numel(), 1024),)](w2_u8, w2_bf, w2_u8.numel(), BLOCK=1024, num_warps=8)

        block_h = 64
        _fp8m_s2_bf16_cpasync_kernel[(max_blocks, (H + block_h - 1) // block_h)](
            act_f32, w2_bf, fc2_scale, flat_tw, sorted_buf, expert_buf, out_f32,
            n_pairs, H, I // self.scale_block_n,
            act_f32.stride(0),
            w2_bf.stride(0), w2_bf.stride(1),
            fc2_scale.stride(0), fc2_scale.stride(1), fc2_scale.stride(2),
            out_f32.stride(0), out_f32.stride(1),
            TOP_K=self.top_k, BLK_N=self.scale_block_n, BLK_K=self.scale_block_k,
            BLOCK_M=block_m, BLOCK_H=block_h,
            num_warps=4, num_stages=2,
        )
        del act_f32, w2_bf

        tot = T * H
        _fp8m_cast_f32_to_fnuz_kernel[((tot + 1023) // 1024,)](out_f32, out_u8, tot, BLOCK=1024, num_warps=8)
        return out_u8.view(hidden_states.dtype)
