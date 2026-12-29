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
NW_SMALL = 2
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

    if EVEN_M:
        mask_m = tl.full([BLOCK_M], 1, dtype=tl.int1)
    else:
        mask_m = offs_m < n_rows

    if EVEN_E:
        mask_e = tl.full([BLOCK_E], 1, dtype=tl.int1)
    else:
        mask_e = offs_e < n_experts

    load_mask = mask_m[:, None] & mask_e[None, :]
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_e[None, :]
    x = tl.load(x_ptrs, mask=load_mask, other=-float("inf")).to(tl.float32)

    row_max = tl.max(x, axis=1)[:, None]
    exps = tl.math.exp(x - row_max)
    if not EVEN_E:
        exps = tl.where(mask_e[None, :], exps, 0.0)
    row_sum = tl.sum(exps, axis=1)[:, None]
    probs = exps / row_sum

    if HAS_GROUPS:
        # Reshape probs to [BLOCK_M, NUM_GROUPS, GROUP_SIZE]
        g_probs = tl.reshape(probs, (BLOCK_M, NUM_GROUPS, GROUP_SIZE))
        group_scores = tl.max(g_probs, axis=2)
        offs_g = tl.arange(0, NUM_GROUPS)
        inv_g = (0xFFFF - offs_g).to(tl.uint64)
        g_packed = (group_scores.to(tl.uint32, bitcast=True).to(tl.uint64) << 16) | inv_g[None, :]
        keep_g = tl.full((BLOCK_M, NUM_GROUPS), 0, dtype=tl.int1)
        for _ in tl.static_range(TOPK_GROUP):
            best_gp = tl.max(g_packed, axis=1)
            best_g = (0xFFFF - (best_gp & 0xFFFF)).to(tl.int32)
            is_best = offs_g[None, :] == best_g[:, None]
            keep_g = keep_g | is_best
            g_packed = tl.where(is_best, tl.full((1, 1), 0, dtype=tl.uint64), g_packed)
        keep_e = tl.reshape(tl.broadcast_to(keep_g[:, :, None], (BLOCK_M, NUM_GROUPS, GROUP_SIZE)), (BLOCK_M, BLOCK_E))
        probs = tl.where(keep_e, probs, 0.0)

    # Pack (ieee_f32_bits << 16) | (0xFFFF - idx) into uint64.
    # For probs >= 0.0, uint32 bitcast is strictly monotonic with float32 value.
    # Lowest index has largest (0xFFFF - idx) >= 1, so sentinel 0 is strictly smaller than 0.0.
    inv_idx = (0xFFFF - offs_e).to(tl.uint64)
    packed = (probs.to(tl.uint32, bitcast=True).to(tl.uint64) << 16) | inv_idx[None, :]
    if not EVEN_E:
        packed = tl.where(mask_e[None, :], packed, tl.full((1, 1), 0, dtype=tl.uint64))

    w_base = w_ptr + offs_m * stride_wm
    i_base = idx_ptr + offs_m * stride_im

    for k in tl.static_range(TOP_K):
        best_p = tl.max(packed, axis=1)
        best_val = (best_p >> 16).to(tl.uint32).to(tl.float32, bitcast=True)
        best_idx = (0xFFFF - (best_p & 0xFFFF)).to(tl.int32)
        tl.store(w_base + k, best_val, mask=mask_m)
        tl.store(i_base + k, best_idx, mask=mask_m)
        is_best = offs_e[None, :] == best_idx[:, None]
        packed = tl.where(is_best, tl.full((1, 1), 0, dtype=tl.uint64), packed)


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
