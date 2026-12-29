import torch
import torch.nn as nn
import triton
import triton.language as tl

# Top-level tunable constants for sweep
BLOCK_R_128 = 1
BLOCK_R_256 = 1
NW_128 = 1
NW_256 = 2
NUM_STAGES = 2


@triton.jit
def _moe_topk_gating_softmax_kernel(
    x_ptr,
    w_ptr,
    i_ptr,
    N,
    stride_xn,
    stride_xe,
    stride_wn,
    stride_in,
    NE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INF: tl.constexpr = -float("inf")

    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < NE

    if BLOCK_R == 1:
        row = pid
        if row >= N:
            return
        row_x_ptr = x_ptr + row * stride_xn + offs_e * stride_xe
        x = tl.load(row_x_ptr, mask=mask_e, other=NEG_INF).to(tl.float32)

        row_max = tl.max(x, axis=0)
        exps = tl.exp2((x - row_max) * LOG2E)
        exps = tl.where(mask_e, exps, 0.0)
        inv_denom = 1.0 / tl.sum(exps, axis=0)

        if NUM_GROUPS > 0 and TOPK_GROUP > 0:
            group_size: tl.constexpr = NE // NUM_GROUPS
            group_ids = offs_e // group_size
            # Compute group max directly on raw logits x
            group_active = tl.zeros([BLOCK_E], dtype=tl.int1)
            # We track masked groups via raw logits
            xg = x
            for _g in tl.static_range(TOPK_GROUP):
                _, best_e_idx = tl.max(xg, axis=0, return_indices=True)
                best_g = best_e_idx // group_size
                in_best_g = (group_ids == best_g) & mask_e
                group_active = group_active | in_best_g
                xg = tl.where(in_best_g, NEG_INF, xg)
            work = tl.where(group_active, x, NEG_INF)
        else:
            work = x

        row_w_ptr = w_ptr + row * stride_wn
        row_i_ptr = i_ptr + row * stride_in
        for k in tl.static_range(TOP_K):
            val, idx = tl.max(work, axis=0, return_indices=True)
            work = tl.where(offs_e == idx, NEG_INF, work)
            w = tl.exp2((val - row_max) * LOG2E) * inv_denom
            tl.store(row_w_ptr + k, w)
            tl.store(row_i_ptr + k, idx.to(tl.int32))
    else:
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_r = rows < N
        ptrs = x_ptr + rows[:, None] * stride_xn + offs_e[None, :] * stride_xe
        mask = mask_r[:, None] & mask_e[None, :]
        x = tl.load(ptrs, mask=mask, other=NEG_INF).to(tl.float32)

        row_max = tl.max(x, axis=1)
        exps = tl.exp2((x - row_max[:, None]) * LOG2E)
        exps = tl.where(mask, exps, 0.0)
        inv_denom = 1.0 / tl.sum(exps, axis=1)

        if NUM_GROUPS > 0 and TOPK_GROUP > 0:
            group_size: tl.constexpr = NE // NUM_GROUPS
            group_ids = offs_e[None, :] // group_size
            group_active = tl.zeros([BLOCK_R, BLOCK_E], dtype=tl.int1)
            xg = x
            for _g in tl.static_range(TOPK_GROUP):
                _, best_e_idx = tl.max(xg, axis=1, return_indices=True)
                best_g = (best_e_idx // group_size)[:, None]
                in_best_g = (group_ids == best_g) & mask_e[None, :]
                group_active = group_active | in_best_g
                xg = tl.where(in_best_g, NEG_INF, xg)
            work = tl.where(group_active, x, NEG_INF)
        else:
            work = x

        for k in tl.static_range(TOP_K):
            val, idx = tl.max(work, axis=1, return_indices=True)
            work = tl.where(offs_e[None, :] == idx[:, None], NEG_INF, work)
            w = tl.exp2((val - row_max) * LOG2E) * inv_denom
            tl.store(w_ptr + rows * stride_wn + k, w, mask=mask_r)
            tl.store(i_ptr + rows * stride_in + k, idx.to(tl.int32), mask=mask_r)


class Model(nn.Module):

    def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_expert_groups = num_expert_groups
        self.topk_group = topk_group

    def forward(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        n, ne = gating_output.shape
        out_w = torch.empty((n, self.top_k), dtype=torch.float32, device=gating_output.device)
        out_i = torch.empty((n, self.top_k), dtype=torch.int32, device=gating_output.device)
        if n == 0:
            return {"topk_weights": out_w, "topk_ids": out_i}

        block_e = triton.next_power_of_2(ne)
        if block_e <= 128:
            block_r = BLOCK_R_128
            nw = NW_128
        elif block_e <= 256:
            block_r = BLOCK_R_256
            nw = NW_256
        else:
            block_r = 1
            nw = 4

        grid = (triton.cdiv(n, block_r),)
        _moe_topk_gating_softmax_kernel[grid](
            gating_output,
            out_w,
            out_i,
            n,
            gating_output.stride(0),
            gating_output.stride(1),
            out_w.stride(0),
            out_i.stride(0),
            NE=ne,
            BLOCK_E=block_e,
            TOP_K=self.top_k,
            NUM_GROUPS=self.num_expert_groups,
            TOPK_GROUP=self.topk_group,
            BLOCK_R=block_r,
            num_warps=nw,
            num_stages=NUM_STAGES,
        )
        return {"topk_weights": out_w, "topk_ids": out_i}
