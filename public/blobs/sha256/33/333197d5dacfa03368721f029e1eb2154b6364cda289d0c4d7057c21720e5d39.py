import torch
import torch.nn as nn
import triton
import triton.language as tl

ROWS_MED = 8
NW_MED = 2
ROWS_LARGE_128 = 8
NW_LARGE_128 = 2
ROWS_LARGE_256 = 4
NW_LARGE_256 = 1


@triton.jit
def _moe_gating_hier_topk_kernel(
    x_ptr,
    out_w_ptr,
    out_i_ptr,
    T,
    stride_xr,
    stride_wr,
    stride_ir,
    CHUNKS: tl.constexpr,
    CHUNK_SZ: tl.constexpr,
    TOP_K: tl.constexpr,
):
    row_id = tl.program_id(0)
    BLOCK_N: tl.constexpr = CHUNKS * CHUNK_SZ
    col_ids = tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + row_id.to(tl.int64) * stride_xr + col_ids).to(tl.float32)

    row_max = tl.max(x, axis=0)
    safe_max = tl.where(row_max == -float("inf"), 0.0, row_max)
    e = tl.exp(x - safe_max)
    row_sum = tl.sum(e, axis=0)
    inv_sum = tl.where(row_sum > 0.0, 1.0 / row_sum, 0.0)
    probs = e * inv_sum

    probs_u32 = probs.to(tl.uint32, bitcast=True)
    keys = (probs_u32.to(tl.uint64) << 32) | (BLOCK_N - 1 - col_ids).to(tl.uint64)
    k2 = tl.reshape(keys, [CHUNKS, CHUNK_SZ])
    t1 = tl.topk(k2, TOP_K, dim=1)
    t1_flat = tl.reshape(t1, [CHUNKS * TOP_K])
    tk = tl.topk(t1_flat, TOP_K, dim=0)

    vals = (tk >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    idxs = (BLOCK_N - 1 - (tk & 0xFFFFFFFF)).to(tl.int32)
    k_ids = tl.arange(0, TOP_K)
    tl.store(out_w_ptr + row_id.to(tl.int64) * stride_wr + k_ids, vals)
    tl.store(out_i_ptr + row_id.to(tl.int64) * stride_ir + k_ids, idxs)


@triton.jit
def _moe_gating_topk_1d_kernel(
    x_ptr,
    out_w_ptr,
    out_i_ptr,
    T,
    N,
    stride_xr,
    stride_wr,
    stride_ir,
    BLOCK_N: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    IS_POW2_N: tl.constexpr,
    IS_POW2_K: tl.constexpr,
):
    row_id = tl.program_id(0)
    col_ids = tl.arange(0, BLOCK_N)
    x_ptrs = x_ptr + row_id.to(tl.int64) * stride_xr + col_ids
    if IS_POW2_N:
        x = tl.load(x_ptrs).to(tl.float32)
    else:
        col_mask = col_ids < N
        x = tl.load(x_ptrs, mask=col_mask, other=-float("inf")).to(tl.float32)

    row_max = tl.max(x, axis=0)
    safe_max = tl.where(row_max == -float("inf"), 0.0, row_max)
    e = tl.exp(x - safe_max)
    if not IS_POW2_N:
        e = tl.where(col_mask, e, 0.0)
    row_sum = tl.sum(e, axis=0)
    inv_sum = tl.where(row_sum > 0.0, 1.0 / row_sum, 0.0)
    probs = e * inv_sum

    probs_u32 = probs.to(tl.uint32, bitcast=True)
    inv_col = (BLOCK_N - 1 - col_ids).to(tl.uint64)
    keys = (probs_u32.to(tl.uint64) << 32) | inv_col
    if not IS_POW2_N:
        keys = tl.where(col_mask, keys, tl.full([BLOCK_N], 0, dtype=tl.uint64))

    tk = tl.topk(keys, TOP_K_PAD, dim=0)
    vals = (tk >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    idxs = (BLOCK_N - 1 - (tk & 0xFFFFFFFF)).to(tl.int32)

    k_ids = tl.arange(0, TOP_K_PAD)
    w_ptrs = out_w_ptr + row_id.to(tl.int64) * stride_wr + k_ids
    i_ptrs = out_i_ptr + row_id.to(tl.int64) * stride_ir + k_ids
    if IS_POW2_K:
        tl.store(w_ptrs, vals)
        tl.store(i_ptrs, idxs)
    else:
        km = k_ids < TOP_K
        tl.store(w_ptrs, vals, mask=km)
        tl.store(i_ptrs, idxs, mask=km)


@triton.jit
def _moe_gating_2d_f32_kernel(
    x_ptr,
    out_w_ptr,
    out_i_ptr,
    T,
    N,
    stride_xr,
    stride_wr,
    stride_ir,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    IS_POW2_N: tl.constexpr,
    IS_POW2_K: tl.constexpr,
):
    pid = tl.program_id(0)
    row_ids = pid * ROWS + tl.arange(0, ROWS)
    col_ids = tl.arange(0, BLOCK_N)
    row_mask = row_ids < T

    x_ptrs = x_ptr + row_ids[:, None].to(tl.int64) * stride_xr + col_ids[None, :]
    if IS_POW2_N:
        x = tl.load(x_ptrs, mask=row_mask[:, None], other=-float("inf")).to(tl.float32)
    else:
        col_mask = col_ids < N
        x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=-float("inf")).to(tl.float32)

    row_max = tl.max(x, axis=1)
    safe_max = tl.where(row_max == -float("inf"), 0.0, row_max)
    e = tl.exp(x - safe_max[:, None])
    if not IS_POW2_N:
        e = tl.where(col_mask[None, :], e, 0.0)
    row_sum = tl.sum(e, axis=1)
    inv_sum = tl.where(row_sum > 0.0, 1.0 / row_sum, 0.0)
    probs = e * inv_sum[:, None]
    if not IS_POW2_N:
        probs = tl.where(col_mask[None, :], probs, -1.0)

    k_ids = tl.arange(0, TOP_K_PAD)
    out_w = tl.zeros([ROWS, TOP_K_PAD], dtype=tl.float32)
    out_i = tl.zeros([ROWS, TOP_K_PAD], dtype=tl.int32)
    for k in tl.static_range(TOP_K):
        bv = tl.max(probs, axis=1)
        bi = tl.min(tl.where(probs == bv[:, None], col_ids[None, :], BLOCK_N), axis=1)
        km = (k_ids[None, :] == k)
        out_w = tl.where(km, bv[:, None], out_w)
        out_i = tl.where(km, bi[:, None], out_i)
        if k < TOP_K - 1:
            probs = tl.where(col_ids[None, :] == bi[:, None], -1.0, probs)

    w_ptrs = out_w_ptr + row_ids[:, None].to(tl.int64) * stride_wr + k_ids[None, :]
    i_ptrs = out_i_ptr + row_ids[:, None].to(tl.int64) * stride_ir + k_ids[None, :]
    if IS_POW2_K:
        tl.store(w_ptrs, out_w, mask=row_mask[:, None])
        tl.store(i_ptrs, out_i, mask=row_mask[:, None])
    else:
        sm = row_mask[:, None] & (k_ids[None, :] < TOP_K)
        tl.store(w_ptrs, out_w, mask=sm)
        tl.store(i_ptrs, out_i, mask=sm)


@triton.jit
def _moe_gating_softmax_grouped_topk_kernel(
    x_ptr,
    out_w_ptr,
    out_i_ptr,
    T,
    N,
    stride_xr,
    stride_wr,
    stride_ir,
    NUM_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    G_PAD: tl.constexpr,
    GS_PAD: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    TOP_K: tl.constexpr,
):
    row_id = tl.program_id(0)
    if row_id >= T:
        return

    g_ids = tl.arange(0, G_PAD)
    gs_ids = tl.arange(0, GS_PAD)
    g_mask = g_ids < NUM_GROUPS
    gs_mask = gs_ids < GROUP_SIZE
    col_ids = g_ids[:, None] * GROUP_SIZE + gs_ids[None, :]
    valid_mask = g_mask[:, None] & gs_mask[None, :] & (col_ids < N)

    x_ptrs = x_ptr + row_id.to(tl.int64) * stride_xr + col_ids
    x = tl.load(x_ptrs, mask=valid_mask, other=-float("inf")).to(tl.float32)

    row_max = tl.max(x)
    safe_max = tl.where(row_max == -float("inf"), 0.0, row_max)
    e = tl.where(valid_mask, tl.exp(x - safe_max), 0.0)
    row_sum = tl.sum(e)
    inv_sum = tl.where(row_sum > 0.0, 1.0 / row_sum, 0.0)
    probs = e * inv_sum

    probs_for_g = tl.where(valid_mask, probs, -1.0)
    g_max = tl.max(probs_for_g, axis=1)
    g_max_u32 = tl.where(g_mask, g_max, 0.0).to(tl.uint32, bitcast=True)
    inv_g = (G_PAD - 1 - g_ids).to(tl.int64)
    g_keys = tl.where(g_mask, (g_max_u32.to(tl.int64) << 32) | inv_g, -1)

    keep_g = tl.zeros([G_PAD], dtype=tl.int1)
    for _ in tl.static_range(TOPK_GROUP):
        best_gk = tl.max(g_keys, axis=0)
        best_g = (G_PAD - 1 - (best_gk & 0xFFFFFFFF)).to(tl.int32)
        keep_g = keep_g | (g_ids == best_g)
        g_keys = tl.where(g_ids == best_g, -1, g_keys)

    masked_probs = tl.where(keep_g[:, None] & valid_mask, probs, 0.0)
    mp_u32 = masked_probs.to(tl.uint32, bitcast=True)
    max_col = G_PAD * GS_PAD
    inv_c = (max_col - 1 - col_ids).to(tl.int64)
    keys = tl.where(valid_mask, (mp_u32.to(tl.int64) << 32) | inv_c, -1)

    w_base = out_w_ptr + row_id.to(tl.int64) * stride_wr
    i_base = out_i_ptr + row_id.to(tl.int64) * stride_ir
    for k in tl.static_range(TOP_K):
        best_key = tl.max(keys)
        best_bits = (best_key >> 32).to(tl.uint32)
        best_val = best_bits.to(tl.float32, bitcast=True)
        best_idx = (max_col - 1 - (best_key & 0xFFFFFFFF)).to(tl.int32)
        tl.store(w_base + k, best_val)
        tl.store(i_base + k, best_idx)
        if k < TOP_K - 1:
            keys = tl.where(col_ids == best_idx, -1, keys)


class Model(nn.Module):
    def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_expert_groups = num_expert_groups
        self.topk_group = topk_group

    def forward(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        x = gating_output
        if x.stride(-1) != 1:
            x = x.contiguous()
        T, N = x.shape
        out_w = torch.empty((T, self.top_k), dtype=torch.float32, device=x.device)
        out_i = torch.empty((T, self.top_k), dtype=torch.int32, device=x.device)
        if T == 0:
            return {"topk_weights": out_w, "topk_ids": out_i}

        if self.num_expert_groups > 0 and self.topk_group > 0:
            group_size = N // self.num_expert_groups
            g_pad = max(1, triton.next_power_of_2(self.num_expert_groups))
            gs_pad = max(1, triton.next_power_of_2(group_size))
            _moe_gating_softmax_grouped_topk_kernel[(T,)](
                x, out_w, out_i,
                T, N,
                x.stride(0), out_w.stride(0), out_i.stride(0),
                NUM_GROUPS=self.num_expert_groups,
                GROUP_SIZE=group_size,
                G_PAD=g_pad,
                GS_PAD=gs_pad,
                TOPK_GROUP=self.topk_group,
                TOP_K=self.top_k,
                num_warps=4,
            )
            return {"topk_weights": out_w, "topk_ids": out_i}

        if T <= 600 and N == 128 and self.top_k == 8:
            _moe_gating_hier_topk_kernel[(T,)](
                x, out_w, out_i,
                T,
                x.stride(0), out_w.stride(0), out_i.stride(0),
                CHUNKS=4,
                CHUNK_SZ=32,
                TOP_K=8,
                num_warps=1,
            )
            return {"topk_weights": out_w, "topk_ids": out_i}

        block_n = max(16, triton.next_power_of_2(N))
        is_pow2_n = (block_n == N)
        top_k_pad = max(1, triton.next_power_of_2(self.top_k))
        is_pow2_k = (top_k_pad == self.top_k)

        if T <= 2500 and N <= 128 and top_k_pad <= block_n and is_pow2_n:
            _moe_gating_topk_1d_kernel[(T,)](
                x, out_w, out_i,
                T, N,
                x.stride(0), out_w.stride(0), out_i.stride(0),
                BLOCK_N=block_n,
                TOP_K=self.top_k,
                TOP_K_PAD=top_k_pad,
                IS_POW2_N=is_pow2_n,
                IS_POW2_K=is_pow2_k,
                num_warps=1,
            )
            return {"topk_weights": out_w, "topk_ids": out_i}

        if N <= 128:
            if T <= 5000:
                rows, nw = ROWS_MED, NW_MED
            else:
                rows, nw = ROWS_LARGE_128, NW_LARGE_128
        else:
            rows, nw = ROWS_LARGE_256, NW_LARGE_256

        grid = (triton.cdiv(T, rows),)
        _moe_gating_2d_f32_kernel[grid](
            x, out_w, out_i,
            T, N,
            x.stride(0), out_w.stride(0), out_i.stride(0),
            ROWS=rows,
            BLOCK_N=block_n,
            TOP_K=self.top_k,
            TOP_K_PAD=top_k_pad,
            IS_POW2_N=is_pow2_n,
            IS_POW2_K=is_pow2_k,
            num_warps=nw,
        )
        return {"topk_weights": out_w, "topk_ids": out_i}
