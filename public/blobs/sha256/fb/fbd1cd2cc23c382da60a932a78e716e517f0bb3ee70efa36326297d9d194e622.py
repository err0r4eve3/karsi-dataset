import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _moe_topk_gating_softmax_kernel(
    x_ptr,
    w_ptr,
    id_ptr,
    stride_xm,
    stride_wm,
    stride_im,
    n_rows,
    num_experts,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    USE_GROUPS: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    row_id = tl.program_id(0)
    if row_id >= n_rows:
        return

    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < num_experts

    row_x_ptr = x_ptr + row_id.to(tl.int64) * stride_xm
    x = tl.load(row_x_ptr + offs_e, mask=mask_e, other=-float("inf")).to(tl.float32)

    m = tl.max(x, axis=0)
    m = tl.where(m == -float("inf"), 0.0, m)
    exp_x = tl.exp(x - m)
    exp_x = tl.where(mask_e, exp_x, 0.0)
    sum_exp = tl.sum(exp_x, axis=0)
    scores = exp_x / sum_exp

    if USE_GROUPS:
        # Grouped routing: reshape scores to (NUM_GROUPS, GROUP_SIZE)
        # Note: only valid when num_experts == BLOCK_E and NUM_GROUPS * GROUP_SIZE == BLOCK_E
        g_scores = tl.reshape(scores, (NUM_GROUPS, GROUP_SIZE))
        g_max = tl.max(g_scores, axis=1)
        g_offs = tl.arange(0, NUM_GROUPS)
        g_keep = tl.zeros((NUM_GROUPS,), dtype=tl.int1)
        g_work = g_max
        for _ in tl.static_range(TOPK_GROUP):
            _, g_idx = tl.max(g_work, axis=0, return_indices=True)
            g_keep = g_keep | (g_offs == g_idx)
            g_work = tl.where(g_offs == g_idx, -float("inf"), g_work)
        g_keep_2d = tl.broadcast_to(g_keep[:, None], (NUM_GROUPS, GROUP_SIZE))
        keep_mask = tl.reshape(g_keep_2d, (BLOCK_E,))
        scores = tl.where(keep_mask, scores, 0.0)

    work = tl.where(mask_e, scores, -float("inf"))
    row_w_ptr = w_ptr + row_id.to(tl.int64) * stride_wm
    row_i_ptr = id_ptr + row_id.to(tl.int64) * stride_im

    for k in tl.static_range(TOP_K):
        val, idx = tl.max(work, axis=0, return_indices=True)
        tl.store(row_w_ptr + k, val)
        tl.store(row_i_ptr + k, idx.to(tl.int32))
        work = tl.where(offs_e == idx, -float("inf"), work)


class Model(nn.Module):

    def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_expert_groups = num_expert_groups
        self.topk_group = topk_group

    def forward(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        if gating_output.ndim != 2 or not gating_output.is_cuda:
            return self._fallback(gating_output)

        n_rows, num_experts = gating_output.shape
        if n_rows == 0 or self.top_k <= 0 or self.top_k > num_experts:
            return self._fallback(gating_output)

        use_groups = self.num_expert_groups > 0 and self.topk_group > 0
        block_e = triton.next_power_of_2(num_experts)

        if use_groups:
            if (
                num_experts != block_e
                or num_experts % self.num_expert_groups != 0
                or (self.num_expert_groups & (self.num_expert_groups - 1)) != 0
            ):
                return self._fallback(gating_output)
            group_size = num_experts // self.num_expert_groups
        else:
            group_size = 1

        x = gating_output if gating_output.stride(1) == 1 else gating_output.contiguous()
        topk_weights = torch.empty((n_rows, self.top_k), dtype=torch.float32, device=x.device)
        topk_ids = torch.empty((n_rows, self.top_k), dtype=torch.int32, device=x.device)

        num_warps = 2 if block_e <= 128 else 4
        _moe_topk_gating_softmax_kernel[(n_rows,)](
            x,
            topk_weights,
            topk_ids,
            x.stride(0),
            topk_weights.stride(0),
            topk_ids.stride(0),
            n_rows,
            num_experts,
            TOP_K=self.top_k,
            BLOCK_E=block_e,
            USE_GROUPS=use_groups,
            NUM_GROUPS=self.num_expert_groups if use_groups else 1,
            TOPK_GROUP=self.topk_group if use_groups else 1,
            GROUP_SIZE=group_size,
            num_warps=num_warps,
        )
        return {"topk_weights": topk_weights, "topk_ids": topk_ids}

    def _fallback(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        scores = torch.softmax(gating_output.float(), dim=-1)
        if self.num_expert_groups > 0 and self.topk_group > 0:
            n, ne = scores.shape
            group_size = ne // self.num_expert_groups
            grouped = scores.view(n, self.num_expert_groups, group_size)
            group_scores = grouped.amax(dim=-1)
            _, top_groups = torch.topk(group_scores, k=self.topk_group, dim=-1)
            mask = torch.zeros(n, self.num_expert_groups, dtype=torch.bool, device=scores.device)
            mask.scatter_(1, top_groups, True)
            mask = mask.unsqueeze(-1).expand(-1, -1, group_size).reshape(n, ne)
            scores = scores.masked_fill(~mask, 0.0)
        topk_weights, topk_ids = torch.topk(scores, k=self.top_k, dim=-1)
        return {"topk_weights": topk_weights, "topk_ids": topk_ids.to(torch.int32)}
