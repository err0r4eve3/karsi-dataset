import torch
import torch.nn as nn
import triton
import triton.language as tl

# Top-level tunable constants for sweep
BLOCK_M_128 = 4
NW_128 = 4
BLOCK_M_256 = 2
NW_256 = 4
BLOCK_M_SMALL = 1
NW_SMALL = 1
NUM_STAGES = 1


@triton.jit
def _moe_topk_softmax_kernel(
    x_ptr,
    w_ptr,
    idx_ptr,
    n_rows,
    n_experts,
    stride_xm,
    stride_wm,
    stride_im,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_GROUPS: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_e = tl.arange(0, BLOCK_E)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_e[None, :]
    if EVEN_M and EVEN_E:
        x = tl.load(x_ptrs).to(tl.float32)
        mask_m = tl.full([BLOCK_M], 1, dtype=tl.int1)
    else:
        mask_m = offs_m < n_rows
        if EVEN_E:
            x = tl.load(x_ptrs, mask=mask_m[:, None], other=-float("inf")).to(tl.float32)
        else:
            mask_e = offs_e < n_experts
            x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_e[None, :], other=-float("inf")).to(tl.float32)

    row_max = tl.max(x, axis=1)[:, None]
    x_shift = (x - row_max).to(tl.float64)
    exps_f64 = tl.math.exp(x_shift)
    if not EVEN_E:
        mask_e = offs_e < n_experts
        exps_f64 = tl.where(mask_e[None, :], exps_f64, 0.0)
    row_sum_f64 = tl.sum(exps_f64, axis=1)[:, None]
    # 1 fp64 division per row instead of BLOCK_E fp64 divisions per row
    inv_sum_f64 = 1.0 / row_sum_f64
    probs = (exps_f64 * inv_sum_f64).to(tl.float32)

    if HAS_GROUPS:
        g_probs = tl.reshape(probs, (BLOCK_M, NUM_GROUPS, GROUP_SIZE))
        group_scores = tl.max(g_probs, axis=2)
        offs_g = tl.arange(0, NUM_GROUPS)
        keep_g = tl.full((BLOCK_M, NUM_GROUPS), 0, dtype=tl.int1)
        for _ in tl.static_range(TOPK_GROUP):
            best_gv = tl.max(group_scores, axis=1)
            best_g = tl.min(
                tl.where(group_scores == best_gv[:, None], offs_g[None, :], NUM_GROUPS),
                axis=1,
            )
            is_best = offs_g[None, :] == best_g[:, None]
            keep_g = keep_g | is_best
            group_scores = tl.where(is_best, -1.0, group_scores)
        keep_e = tl.reshape(
            tl.broadcast_to(keep_g[:, :, None], (BLOCK_M, NUM_GROUPS, GROUP_SIZE)),
            (BLOCK_M, BLOCK_E),
        )
        probs = tl.where(keep_e, probs, 0.0)

    if not EVEN_E:
        mask_e = offs_e < n_experts
        probs = tl.where(mask_e[None, :], probs, -1.0)

    w_base = w_ptr + offs_m * stride_wm
    i_base = idx_ptr + offs_m * stride_im

    for k in tl.static_range(TOP_K):
        best_val = tl.max(probs, axis=1)
        best_idx = tl.min(
            tl.where(probs == best_val[:, None], offs_e[None, :], BLOCK_E),
            axis=1,
        )
        if EVEN_M:
            tl.store(w_base + k, best_val)
            tl.store(i_base + k, best_idx)
        else:
            tl.store(w_base + k, best_val, mask=mask_m)
            tl.store(i_base + k, best_idx, mask=mask_m)
        probs = tl.where(offs_e[None, :] == best_idx[:, None], -1.0, probs)


class Model(nn.Module):
    def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_expert_groups = num_expert_groups
        self.topk_group = topk_group

    def forward(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        n_rows, n_experts = gating_output.shape
        if gating_output.stride(1) != 1:
            gating_output = gating_output.contiguous()
        topk_weights = torch.empty((n_rows, self.top_k), dtype=torch.float32, device=gating_output.device)
        topk_ids = torch.empty((n_rows, self.top_k), dtype=torch.int32, device=gating_output.device)

        has_groups = self.num_expert_groups > 0 and self.topk_group > 0
        block_e = triton.next_power_of_2(n_experts)
        even_e = block_e == n_experts

        if has_groups:
            num_groups = self.num_expert_groups
            group_size = n_experts // num_groups
            topk_group = self.topk_group
        else:
            num_groups = 1
            group_size = block_e
            topk_group = 1

        if n_rows < 64:
            block_m = BLOCK_M_SMALL
            num_warps = NW_SMALL
        elif block_e <= 128:
            block_m = BLOCK_M_128
            num_warps = NW_128
        else:
            block_m = BLOCK_M_256
            num_warps = NW_256

        even_m = (n_rows % block_m) == 0
        grid = (triton.cdiv(n_rows, block_m),)
        _moe_topk_softmax_kernel[grid](
            gating_output,
            topk_weights,
            topk_ids,
            n_rows,
            n_experts,
            gating_output.stride(0),
            topk_weights.stride(0),
            topk_ids.stride(0),
            TOP_K=self.top_k,
            BLOCK_M=block_m,
            BLOCK_E=block_e,
            HAS_GROUPS=has_groups,
            NUM_GROUPS=num_groups,
            TOPK_GROUP=topk_group,
            GROUP_SIZE=group_size,
            EVEN_M=even_m,
            EVEN_E=even_e,
            num_warps=num_warps,
            num_stages=NUM_STAGES,
        )
        return {"topk_weights": topk_weights, "topk_ids": topk_ids}
