import torch
import torch.nn as nn
import triton
import triton.language as tl

# Top-level tunable constants for campaign sweep
BLOCK_M_128 = 4
BLOCK_M_256 = 4
NW_128 = 4
NW_256 = 4
NUM_STAGES = 1


@triton.jit
def _moe_topk_gating_softmax_kernel(
    x_ptr,
    out_w_ptr,
    out_i_ptr,
    N,
    stride_xn,
    stride_wn,
    stride_in,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_GROUPS: tl.constexpr,
    IS_POW2_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0)
    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INF: tl.constexpr = float("-inf")
    SENTINEL_IDX: tl.constexpr = 2147483647

    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < N
    offs = tl.arange(0, BLOCK_E)
    e_mask = offs < E
    use_e_mask: tl.constexpr = E != BLOCK_E

    ptrs = x_ptr + rows[:, None] * stride_xn + offs[None, :]
    if use_e_mask:
        load_mask = r_mask[:, None] & e_mask[None, :]
        x = tl.load(ptrs, mask=load_mask, other=NEG_INF).to(tl.float32)
    else:
        x = tl.load(ptrs, mask=r_mask[:, None], other=NEG_INF).to(tl.float32)

    # Softmax stats over ALL unmasked experts (fused FMA for exp2 argument)
    row_max = tl.max(x, axis=1)
    neg_max_log2 = -row_max[:, None] * LOG2E
    exp_x = tl.exp2(x * LOG2E + neg_max_log2)
    if use_e_mask:
        exp_x = tl.where(e_mask[None, :], exp_x, 0.0)
    inv_sum_exp = 1.0 / tl.sum(exp_x, axis=1)

    # Optional group-max top-k filtering on raw pre-exp fp32 logits (lowest-index tie-break)
    if HAS_GROUPS:
        if IS_POW2_GROUPS:
            x_g = tl.reshape(x, (BLOCK_M, NUM_GROUPS, GROUP_SIZE))
            g_max = tl.max(x_g, axis=2)
            g_offs = tl.arange(0, NUM_GROUPS)
            keep_g = tl.zeros((BLOCK_M, NUM_GROUPS), dtype=tl.int32)
            for _ in tl.static_range(TOPK_GROUP):
                best_gv = tl.max(g_max, axis=1)
                tie_g = tl.where(g_max == best_gv[:, None], g_offs[None, :], SENTINEL_IDX)
                best_g = tl.min(tie_g, axis=1)
                is_best_g = g_offs[None, :] == best_g[:, None]
                keep_g = keep_g | is_best_g.to(tl.int32)
                g_max = tl.where(is_best_g, NEG_INF, g_max)
            keep_elem = tl.reshape(
                tl.broadcast_to(keep_g[:, :, None], (BLOCK_M, NUM_GROUPS, GROUP_SIZE)),
                (BLOCK_M, BLOCK_E),
            )
            x_sel = tl.where(keep_elem != 0, x, NEG_INF)
        else:
            g_offs_full = offs // GROUP_SIZE
            used_mask = tl.zeros((BLOCK_M, BLOCK_E), dtype=tl.int32)
            keep_elem = tl.zeros((BLOCK_M, BLOCK_E), dtype=tl.int32)
            for _ in tl.static_range(TOPK_GROUP):
                cand_x = tl.where(used_mask == 0, x, NEG_INF)
                if use_e_mask:
                    cand_x = tl.where(e_mask[None, :], cand_x, NEG_INF)
                best_cv = tl.max(cand_x, axis=1)
                tie_c = tl.where(cand_x == best_cv[:, None], g_offs_full[None, :], SENTINEL_IDX)
                best_g = tl.min(tie_c, axis=1)
                in_best_g = (g_offs_full[None, :] == best_g[:, None]).to(tl.int32)
                keep_elem = keep_elem | in_best_g
                used_mask = used_mask | in_best_g
            x_sel = tl.where(keep_elem != 0, x, NEG_INF)
    else:
        x_sel = x

    if use_e_mask:
        x_sel = tl.where(e_mask[None, :], x_sel, NEG_INF)

    # Monotonic top-k selection on raw pre-exp fp32 logits with lowest-index tie-break
    out_w_base = out_w_ptr + rows * stride_wn
    out_i_base = out_i_ptr + rows * stride_in
    for k in tl.static_range(TOP_K):
        best_v = tl.max(x_sel, axis=1)
        tie_idx = tl.where(x_sel == best_v[:, None], offs[None, :], SENTINEL_IDX)
        best_idx = tl.min(tie_idx, axis=1)
        best_w = tl.exp2((best_v - row_max) * LOG2E) * inv_sum_exp
        if HAS_GROUPS:
            best_w = tl.where(best_v > NEG_INF, best_w, 0.0)
        tl.store(out_w_base + k, best_w, mask=r_mask)
        tl.store(out_i_base + k, best_idx, mask=r_mask)
        if k < TOP_K - 1:
            x_sel = tl.where(offs[None, :] == best_idx[:, None], NEG_INF, x_sel)


class Model(nn.Module):
    def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.num_expert_groups = int(num_expert_groups)
        self.topk_group = int(topk_group)

    def forward(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        N, E = gating_output.shape
        out_w = torch.empty((N, self.top_k), dtype=torch.float32, device=gating_output.device)
        out_i = torch.empty((N, self.top_k), dtype=torch.int32, device=gating_output.device)

        block_e = triton.next_power_of_2(E)
        has_groups = self.num_expert_groups > 0 and self.topk_group > 0
        if has_groups:
            group_size = E // self.num_expert_groups
            is_pow2_groups = (
                block_e == E
                and (self.num_expert_groups & (self.num_expert_groups - 1)) == 0
                and (group_size & (group_size - 1)) == 0
            )
            num_groups = self.num_expert_groups
            topk_group = self.topk_group
        else:
            group_size = 1
            is_pow2_groups = False
            num_groups = 1
            topk_group = 1

        if block_e <= 128:
            block_m = BLOCK_M_128
            nw = NW_128
        else:
            block_m = BLOCK_M_256
            nw = NW_256

        if N == 1:
            block_m = 1
            nw = 1

        grid = (triton.cdiv(N, block_m),)
        _moe_topk_gating_softmax_kernel[grid](
            gating_output,
            out_w,
            out_i,
            N,
            gating_output.stride(0),
            out_w.stride(0),
            out_i.stride(0),
            E=E,
            BLOCK_E=block_e,
            BLOCK_M=block_m,
            TOP_K=self.top_k,
            NUM_GROUPS=num_groups,
            TOPK_GROUP=topk_group,
            GROUP_SIZE=group_size,
            HAS_GROUPS=has_groups,
            IS_POW2_GROUPS=is_pow2_groups,
            num_warps=nw,
            num_stages=NUM_STAGES,
        )
        return {"topk_weights": out_w, "topk_ids": out_i}
