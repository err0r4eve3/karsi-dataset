import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cs_fused_1cta_kernel(
    ids_ptr,
    counts_ptr,
    cumsum_ptr,
    sorted_out_ptr,
    N,
    E: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_N)
    valid = offs < N
    raw = tl.load(ids_ptr + offs, mask=valid, other=E).to(tl.int32)
    in_range = valid & (raw >= 0) & (raw < E)
    safe = tl.where(in_range, raw, E)

    hist = tl.histogram(safe, BLOCK_E)
    e_offs = tl.arange(0, BLOCK_E)
    e_valid = e_offs < E
    valid_hist = tl.where(e_valid, hist, 0)
    tl.store(counts_ptr + e_offs, valid_hist, mask=e_valid)

    incl = tl.cumsum(valid_hist, axis=0)
    tl.store(cumsum_ptr, 0)
    tl.store(cumsum_ptr + 1 + e_offs, incl, mask=e_valid)

    # Exact global stable rank for N <= 128 in a single CTA without barriers or atomics:
    # rank(i) = |{j in valid : ids[j] < ids[i] or (ids[j] == ids[i] and j < i)}|
    pred = in_range[None, :] & (
        (safe[None, :] < safe[:, None]) | ((safe[None, :] == safe[:, None]) & (offs[None, :] < offs[:, None]))
    )
    pos = tl.sum(pred.to(tl.int32), axis=1)
    tl.store(sorted_out_ptr + pos, offs, mask=in_range)


@triton.jit
def _cs_tile_hist_kernel(
    ids_ptr,
    tile_counts_ptr,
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
    tl.store(tile_counts_ptr + gid * E + e_offs, hist, mask=e_offs < E)


@triton.jit
def _cs_col_scan_kernel(
    tile_counts_ptr,
    rel_offs_ptr,
    tot_counts_ptr,
    G,
    E: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    eid = tl.program_id(0).to(tl.int64)
    g_offs = tl.arange(0, BLOCK_G)
    g_mask = g_offs < G
    col = tl.load(tile_counts_ptr + g_offs.to(tl.int64) * E + eid, mask=g_mask, other=0).to(tl.int32)
    tot = tl.sum(col, axis=0)
    tl.store(tot_counts_ptr + eid, tot)
    excl = tl.cumsum(col, axis=0) - col
    tl.store(rel_offs_ptr + g_offs.to(tl.int64) * E + eid, excl, mask=g_mask)


@triton.jit
def _cs_prefix_cumsum_kernel(
    tot_counts_ptr,
    cumsum_ptr,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    e_offs = tl.arange(0, BLOCK_E)
    e_valid = e_offs < E
    cnt = tl.load(tot_counts_ptr + e_offs, mask=e_valid, other=0).to(tl.int32)
    incl = tl.cumsum(cnt, axis=0)
    tl.store(cumsum_ptr, 0)
    tl.store(cumsum_ptr + 1 + e_offs, incl, mask=e_valid)


@triton.jit
def _cs_det_scatter_kernel(
    ids_ptr,
    cumsum_ptr,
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
    ebase = tl.load(cumsum_ptr + safe_e, mask=in_range, other=0)
    rbase = tl.load(rel_offs_ptr + gid * E + safe_e, mask=in_range, other=0)
    tl.store(sorted_out_ptr + ebase + rbase + intra_rank, g_offs.to(tl.int32), mask=in_range)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class Model(nn.Module):
    def __init__(self, num_experts: int = 128, block_size: int = 128) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.block_size = int(block_size)
        self.block_e_hist = _next_pow2(max(2, self.num_experts + 1))
        self.block_e_scan = _next_pow2(max(2, self.num_experts))

    def forward(self, topk_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        flat_ids = topk_ids.contiguous().view(-1)
        n = flat_ids.numel()
        dev = topk_ids.device
        if n == 0:
            return {
                "sorted_token_ids": torch.empty((0,), dtype=torch.int32, device=dev),
                "expert_token_counts": torch.zeros((self.num_experts,), dtype=torch.int32, device=dev),
                "cumsum": torch.zeros((self.num_experts + 1,), dtype=torch.int32, device=dev),
            }

        counts = torch.empty((self.num_experts,), dtype=torch.int32, device=dev)
        cumsum = torch.empty((self.num_experts + 1,), dtype=torch.int32, device=dev)
        sorted_ids = torch.empty((n,), dtype=torch.int32, device=dev)

        if n <= 128:
            block_n = _next_pow2(max(8, n))
            _cs_fused_1cta_kernel[(1,)](
                flat_ids,
                counts,
                cumsum,
                sorted_ids,
                n,
                E=self.num_experts,
                BLOCK_N=block_n,
                BLOCK_E=self.block_e_hist,
                num_warps=2 if block_n <= 64 else 4,
            )
            return {
                "sorted_token_ids": sorted_ids,
                "expert_token_counts": counts,
                "cumsum": cumsum,
            }

        tile_n = 64
        g = (n + tile_n - 1) // tile_n
        block_g = _next_pow2(max(2, g))
        tile_counts = torch.empty((g, self.num_experts), dtype=torch.int32, device=dev)
        rel_offs = torch.empty((g, self.num_experts), dtype=torch.int32, device=dev)

        _cs_tile_hist_kernel[(g,)](
            flat_ids, tile_counts, n, E=self.num_experts, BLOCK_E=self.block_e_hist, TILE_N=tile_n, num_warps=2
        )
        _cs_col_scan_kernel[(self.num_experts,)](
            tile_counts, rel_offs, counts, g, E=self.num_experts, BLOCK_G=block_g, num_warps=4 if block_g >= 256 else 2
        )
        _cs_prefix_cumsum_kernel[(1,)](
            counts, cumsum, E=self.num_experts, BLOCK_E=self.block_e_scan, num_warps=2
        )
        _cs_det_scatter_kernel[(g,)](
            flat_ids, cumsum, rel_offs, sorted_ids, n, E=self.num_experts, TILE_N=tile_n, num_warps=2
        )
        return {
            "sorted_token_ids": sorted_ids,
            "expert_token_counts": counts,
            "cumsum": cumsum,
        }
