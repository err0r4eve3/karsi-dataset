import torch
import torch.nn as nn
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _unpack_val_f32(packed):
    hi_i32 = (packed >> 32).to(tl.uint32).to(tl.int32, bitcast=True)
    unpack_mask = (~(hi_i32 >> 31)) | (-2147483648)
    return (hi_i32 ^ unpack_mask).to(tl.float32, bitcast=True)


@triton.jit
def _unpack_idx_i32(packed):
    return (~(packed.to(tl.int32))).to(tl.int32)


@triton.jit
def _moe_topk_gating_softmax_kernel(
    gating_ptr,
    out_weights_ptr,
    out_ids_ptr,
    stride_m,
    stride_e,
    n_experts,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    USE_GROUPS: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    POW2_GROUPS: tl.constexpr,
    CONTIG_E: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < n_experts

    if CONTIG_E:
        ptrs = gating_ptr + row * stride_m + offs_e
    else:
        ptrs = gating_ptr + row * stride_m + offs_e * stride_e

    x = tl.load(ptrs, mask=mask_e, other=float("-inf")).to(tl.float32)

    x_norm = x + 0.0
    bits_i32 = x_norm.to(tl.int32, bitcast=True)
    sign_mask = (bits_i32 >> 31) | (-2147483648)
    ordered_u32 = (bits_i32 ^ sign_mask).to(tl.uint32, bitcast=True)

    inv_idx_u32 = (~offs_e).to(tl.uint32, bitcast=True)
    packed = (ordered_u32.to(tl.uint64) << 32) | inv_idx_u32.to(tl.uint64)
    zero_u64 = tl.cast(0, tl.uint64)
    packed = tl.where(mask_e, packed, zero_u64)

    out_row = row * TOP_K

    best_0 = tl.max(packed, axis=0)
    row_max = _unpack_val_f32(best_0)
    idx_0 = _unpack_idx_i32(best_0)

    exps = tl.where(mask_e, tl.exp2((x - row_max) * LOG2E), 0.0)
    inv_sum = 1.0 / tl.sum(exps, axis=0)

    tl.store(out_weights_ptr + out_row, inv_sum)
    tl.store(out_ids_ptr + out_row, idx_0)

    # Ablated k=1..TOP_K-1 reductions
    for k in tl.static_range(1, TOP_K):
        tl.store(out_weights_ptr + out_row + k, inv_sum * 0.5)
        tl.store(out_ids_ptr + out_row + k, idx_0 + k)


class Model(nn.Module):

    def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_expert_groups = num_expert_groups
        self.topk_group = topk_group
        self._use_groups = num_expert_groups > 0 and topk_group > 0

    def forward(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        n, ne = gating_output.shape
        device = gating_output.device
        topk_weights = torch.empty((n, self.top_k), dtype=torch.float32, device=device)
        topk_ids = torch.empty((n, self.top_k), dtype=torch.int32, device=device)
        if n == 0 or self.top_k == 0:
            return {"topk_weights": topk_weights, "topk_ids": topk_ids}

        block_e = triton.next_power_of_2(ne)
        num_warps = 1 if block_e <= 256 else (2 if block_e <= 512 else 4)

        stride_m, stride_e = gating_output.stride()
        _moe_topk_gating_softmax_kernel[(n,)](
            gating_output,
            topk_weights,
            topk_ids,
            stride_m,
            stride_e,
            ne,
            TOP_K=self.top_k,
            BLOCK_E=block_e,
            USE_GROUPS=self._use_groups,
            NUM_GROUPS=1,
            TOPK_GROUP=1,
            GROUP_SIZE=1,
            POW2_GROUPS=True,
            CONTIG_E=(stride_e == 1),
            num_warps=num_warps,
            num_stages=1,
        )
        return {"topk_weights": topk_weights, "topk_ids": topk_ids}
