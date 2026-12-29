import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _moe_gating_topk_kernel(
    x_ptr,
    out_w_ptr,
    out_i_ptr,
    T,
    N,
    stride_xr,
    stride_xc,
    stride_wr,
    stride_ir,
    BLOCK_N: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    IS_EXACT_N: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offs = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = row_offs < T
    col_offs = tl.arange(0, BLOCK_N)

    if IS_CONTIGUOUS:
        x_ptrs = x_ptr + row_offs[:, None].to(tl.int64) * stride_xr + col_offs[None, :].to(tl.int64)
    else:
        x_ptrs = (
            x_ptr
            + row_offs[:, None].to(tl.int64) * stride_xr
            + col_offs[None, :].to(tl.int64) * stride_xc
        )

    if IS_EXACT_N:
        x = tl.load(x_ptrs, mask=row_mask[:, None], other=-float("inf")).to(tl.float32)
    else:
        col_mask = col_offs < N
        x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=-float("inf")).to(tl.float32)

    row_max = tl.max(x, axis=1, keep_dims=True)
    row_max_safe = tl.where(row_max == -float("inf"), 0.0, row_max)
    log2e = 1.4426950408889634
    exp_x = tl.math.exp2(x * log2e - row_max_safe * log2e)
    if not IS_EXACT_N:
        exp_x = tl.where(col_offs[None, :] < N, exp_x, 0.0)

    row_sum = tl.sum(exp_x, axis=1, keep_dims=True)
    inv_sum = 1.0 / tl.where(row_sum > 0.0, row_sum, 1.0)

    exp_bits = exp_x.to(tl.uint32, bitcast=True).to(tl.uint64)
    inv_id = (0xFFFF - col_offs).to(tl.uint64)
    packed = (exp_bits << 32) | inv_id[None, :]
    if not IS_EXACT_N:
        packed = tl.where(col_offs[None, :] < N, packed, tl.zeros_like(packed))

    top_packed = tl.topk(packed, K_PAD, dim=1, descending=True)
    top_exp_bits = (top_packed >> 32).to(tl.uint32)
    top_exp = top_exp_bits.to(tl.float32, bitcast=True)
    top_w = top_exp * inv_sum
    top_ids = (0xFFFF - (top_packed & 0xFFFF)).to(tl.int32)

    k_offs = tl.arange(0, K_PAD)
    out_mask = row_mask[:, None] & (k_offs[None, :] < TOP_K)
    tl.store(
        out_w_ptr + row_offs[:, None].to(tl.int64) * stride_wr + k_offs[None, :].to(tl.int64),
        top_w,
        mask=out_mask,
    )
    tl.store(
        out_i_ptr + row_offs[:, None].to(tl.int64) * stride_ir + k_offs[None, :].to(tl.int64),
        top_ids,
        mask=out_mask,
    )


@triton.jit
def _moe_gating_am7_kernel(
    x_ptr,
    out_w_ptr,
    out_i_ptr,
    T,
    N,
    stride_xr,
    stride_xc,
    stride_wr,
    stride_ir,
    BLOCK_N: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    IS_EXACT_N: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offs = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = row_offs < T
    col_offs = tl.arange(0, BLOCK_N)

    if IS_CONTIGUOUS:
        x_ptrs = x_ptr + row_offs[:, None].to(tl.int64) * stride_xr + col_offs[None, :].to(tl.int64)
    else:
        x_ptrs = (
            x_ptr
            + row_offs[:, None].to(tl.int64) * stride_xr
            + col_offs[None, :].to(tl.int64) * stride_xc
        )

    if IS_EXACT_N:
        x = tl.load(x_ptrs, mask=row_mask[:, None], other=-float("inf")).to(tl.float32)
    else:
        col_mask = col_offs < N
        x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=-float("inf")).to(tl.float32)

    # Fuse k=0 selection directly into softmax row_max reduction (no uint64 packing!)
    row_max, id0 = tl.max(x, axis=1, return_indices=True)
    row_max_safe = tl.where(row_max == -float("inf"), 0.0, row_max)
    log2e = 1.4426950408889634
    exp_x = tl.math.exp2(x * log2e - row_max_safe[:, None] * log2e)
    if not IS_EXACT_N:
        exp_x = tl.where(col_offs[None, :] < N, exp_x, 0.0)

    row_sum = tl.sum(exp_x, axis=1, keep_dims=True)
    inv_sum = 1.0 / tl.where(row_sum > 0.0, row_sum, 1.0)

    k_offs = tl.arange(0, K_PAD)
    id0_i32 = id0[:, None].to(tl.int32)
    w0 = tl.where(row_max == -float("inf"), 0.0, 1.0)[:, None] * inv_sum
    acc_w = tl.where(k_offs[None, :] == 0, w0, 0.0)
    acc_i = tl.where(k_offs[None, :] == 0, id0_i32, 0)

    if IS_EXACT_N:
        exp_x = tl.where(col_offs[None, :] == id0_i32, -1.0, exp_x)
    else:
        exp_x = tl.where((col_offs[None, :] == id0_i32) | (col_offs[None, :] >= N), -1.0, exp_x)

    for k in tl.static_range(1, TOP_K):
        bw, bi = tl.max(exp_x, axis=1, return_indices=True)
        bw2 = bw[:, None] * inv_sum
        bi2 = bi[:, None].to(tl.int32)
        acc_w = tl.where(k_offs[None, :] == k, bw2, acc_w)
        acc_i = tl.where(k_offs[None, :] == k, bi2, acc_i)
        exp_x = tl.where(col_offs[None, :] == bi2, -1.0, exp_x)

    out_mask = row_mask[:, None] & (k_offs[None, :] < TOP_K)
    tl.store(
        out_w_ptr + row_offs[:, None].to(tl.int64) * stride_wr + k_offs[None, :].to(tl.int64),
        acc_w,
        mask=out_mask,
    )
    tl.store(
        out_i_ptr + row_offs[:, None].to(tl.int64) * stride_ir + k_offs[None, :].to(tl.int64),
        acc_i,
        mask=out_mask,
    )


@triton.jit
def _moe_gating_grouped_topk_kernel(
    x_ptr,
    out_w_ptr,
    out_i_ptr,
    T,
    N,
    stride_xr,
    stride_xc,
    stride_wr,
    stride_ir,
    BLOCK_N: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    IS_EXACT_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= T:
        return
    col_offs = tl.arange(0, BLOCK_N)
    x_ptrs = x_ptr + row.to(tl.int64) * stride_xr + col_offs.to(tl.int64) * stride_xc
    if IS_EXACT_N:
        x = tl.load(x_ptrs).to(tl.float32)
    else:
        x = tl.load(x_ptrs, mask=col_offs < N, other=-float("inf")).to(tl.float32)

    row_max = tl.max(x, axis=0)
    row_max_safe = tl.where(row_max == -float("inf"), 0.0, row_max)
    exp_x = tl.exp(x - row_max_safe)
    if not IS_EXACT_N:
        exp_x = tl.where(col_offs < N, exp_x, 0.0)
    row_sum = tl.sum(exp_x, axis=0)
    inv_sum = 1.0 / tl.where(row_sum > 0.0, row_sum, 1.0)
    scores = exp_x * inv_sum

    group_id = col_offs // GROUP_SIZE
    keep_mask = tl.zeros([BLOCK_N], dtype=tl.int1)
    used_groups = tl.zeros([BLOCK_N], dtype=tl.int1)
    for _ in tl.static_range(TOPK_GROUP):
        cand_scores = tl.where((col_offs < N) & (~used_groups), scores, -1.0)
        cand_bits = tl.where(
            cand_scores >= 0.0,
            cand_scores.to(tl.uint32, bitcast=True).to(tl.uint64) + 1,
            tl.zeros([BLOCK_N], dtype=tl.uint64),
        )
        g_inv = (0xFFFF - group_id).to(tl.uint64)
        g_packed = (cand_bits << 16) | g_inv
        best = tl.max(g_packed, axis=0)
        best_g = (0xFFFF - (best & 0xFFFF)).to(tl.int32)
        in_best_g = (group_id == best_g) & (col_offs < N)
        keep_mask = keep_mask | in_best_g
        used_groups = used_groups | in_best_g

    masked_scores = tl.where(keep_mask, scores, 0.0)
    score_bits = masked_scores.to(tl.uint32, bitcast=True).to(tl.uint64)
    inv_id = (0xFFFF - col_offs).to(tl.uint64)
    packed = (score_bits << 32) | inv_id
    if not IS_EXACT_N:
        packed = tl.where(col_offs < N, packed, tl.zeros_like(packed))

    top_packed = tl.topk(packed, K_PAD, dim=0, descending=True)
    top_w = (top_packed >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    top_ids = (0xFFFF - (top_packed & 0xFFFF)).to(tl.int32)

    k_offs = tl.arange(0, K_PAD)
    out_mask = k_offs < TOP_K
    tl.store(out_w_ptr + row.to(tl.int64) * stride_wr + k_offs.to(tl.int64), top_w, mask=out_mask)
    tl.store(out_i_ptr + row.to(tl.int64) * stride_ir + k_offs.to(tl.int64), top_ids, mask=out_mask)


class Model(nn.Module):

    def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_expert_groups = num_expert_groups
        self.topk_group = topk_group

    def forward(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        T, N = gating_output.shape
        top_k = self.top_k
        out_w = torch.empty((T, top_k), dtype=torch.float32, device=gating_output.device)
        out_i = torch.empty((T, top_k), dtype=torch.int32, device=gating_output.device)
        if T == 0:
            return {"topk_weights": out_w, "topk_ids": out_i}

        block_n = triton.next_power_of_2(N)
        k_pad = triton.next_power_of_2(top_k)
        stride_xr, stride_xc = gating_output.stride()
        stride_wr = out_w.stride(0)
        stride_ir = out_i.stride(0)
        is_exact_n = block_n == N

        if self.num_expert_groups > 0 and self.topk_group > 0:
            group_size = N // self.num_expert_groups
            num_warps = 1 if block_n <= 128 else 2
            _moe_gating_grouped_topk_kernel[(T,)](
                gating_output,
                out_w,
                out_i,
                T,
                N,
                stride_xr,
                stride_xc,
                stride_wr,
                stride_ir,
                BLOCK_N=block_n,
                TOP_K=top_k,
                K_PAD=k_pad,
                NUM_GROUPS=self.num_expert_groups,
                TOPK_GROUP=self.topk_group,
                GROUP_SIZE=group_size,
                IS_EXACT_N=is_exact_n,
                num_warps=num_warps,
            )
            return {"topk_weights": out_w, "topk_ids": out_i}

        is_contig = stride_xc == 1

        # Hybrid dispatch:
        # - Large N (>128) or large T (>4083) with small top_k: fused-k0 argmax (no uint64, no cross-warp topk barriers, 4 rows/warp ILP on N=128)
        # - Small/medium N<=128, T<=4083: uint64-packed tl.topk (32 regs, lowest latency)
        if top_k <= 16 and (block_n > 128 or T > 4083):
            if block_n <= 128:
                rows_per_cta = 16
                num_warps = 4
            else:
                rows_per_cta = 8
                num_warps = 8
            grid = (triton.cdiv(T, rows_per_cta),)
            _moe_gating_am7_kernel[grid](
                gating_output,
                out_w,
                out_i,
                T,
                N,
                stride_xr,
                stride_xc,
                stride_wr,
                stride_ir,
                BLOCK_N=block_n,
                ROWS_PER_CTA=rows_per_cta,
                TOP_K=top_k,
                K_PAD=k_pad,
                IS_EXACT_N=is_exact_n,
                IS_CONTIGUOUS=is_contig,
                num_warps=num_warps,
            )
            return {"topk_weights": out_w, "topk_ids": out_i}

        if T <= 256:
            rows_per_cta = 1
            num_warps = 1
        else:
            rows_per_cta = 4
            num_warps = 4

        grid = (triton.cdiv(T, rows_per_cta),)
        _moe_gating_topk_kernel[grid](
            gating_output,
            out_w,
            out_i,
            T,
            N,
            stride_xr,
            stride_xc,
            stride_wr,
            stride_ir,
            BLOCK_N=block_n,
            ROWS_PER_CTA=rows_per_cta,
            TOP_K=top_k,
            K_PAD=k_pad,
            IS_EXACT_N=is_exact_n,
            IS_CONTIGUOUS=is_contig,
            num_warps=num_warps,
        )
        return {"topk_weights": out_w, "topk_ids": out_i}
