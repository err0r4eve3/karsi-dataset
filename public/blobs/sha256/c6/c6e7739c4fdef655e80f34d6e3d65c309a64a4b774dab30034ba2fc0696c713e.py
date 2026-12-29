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

    # Normalize -0.0 to +0.0 and map fp32 -> order-preserving uint32
    x_norm = x + 0.0
    bits_i32 = x_norm.to(tl.int32, bitcast=True)
    sign_mask = (bits_i32 >> 31) | (-2147483648)
    ordered_u32 = (bits_i32 ^ sign_mask).to(tl.uint32, bitcast=True)

    inv_idx_u32 = (~offs_e).to(tl.uint32, bitcast=True)
    packed = (ordered_u32.to(tl.uint64) << 32) | inv_idx_u32.to(tl.uint64)
    zero_u64 = tl.cast(0, tl.uint64)
    packed = tl.where(mask_e, packed, zero_u64)

    out_row = row * TOP_K

    if USE_GROUPS:
        # Select top TOPK_GROUP expert groups on raw pre-exp fp32 logits
        offs_g = tl.arange(0, NUM_GROUPS if POW2_GROUPS else 1)
        if POW2_GROUPS:
            packed_2d = tl.reshape(packed, (NUM_GROUPS, GROUP_SIZE))
            group_hi = tl.max(packed_2d, axis=1) >> 32
            inv_g_u32 = (~offs_g).to(tl.uint32, bitcast=True)
            group_packed = (group_hi << 32) | inv_g_u32.to(tl.uint64)

            allowed_mask = offs_e < 0
            group_ids = offs_e // GROUP_SIZE
            row_max = 0.0

            for tg in tl.static_range(TOPK_GROUP):
                best_g_packed = tl.max(group_packed, axis=0)
                if tg == 0:
                    row_max = _unpack_val_f32(best_g_packed)
                best_g = _unpack_idx_i32(best_g_packed)
                allowed_mask = allowed_mask | (group_ids == best_g)
                group_packed = tl.where(offs_g == best_g, zero_u64, group_packed)
        else:
            # General fallback when NUM_GROUPS or n_experts is not a power of 2
            group_ids = offs_e // GROUP_SIZE
            # First find global row_max
            global_best = tl.max(packed, axis=0)
            row_max = _unpack_val_f32(global_best)

            allowed_mask = offs_e < 0
            for _ in tl.static_range(TOPK_GROUP):
                best_g_val = zero_u64
                best_g = 0
                for g in tl.static_range(NUM_GROUPS):
                    g_active = mask_e & (group_ids == g) & (~allowed_mask)
                    g_max = tl.max(tl.where(g_active, packed, zero_u64), axis=0) >> 32
                    if g_max > best_g_val:
                        best_g_val = g_max
                        best_g = g
                allowed_mask = allowed_mask | (group_ids == best_g)

        # Softmax denominator is computed over ALL experts before group masking
        exps = tl.where(mask_e, tl.exp2((x - row_max) * LOG2E), 0.0)
        inv_sum = 1.0 / tl.sum(exps, axis=0)

        # Sentinel for masked-out experts: smaller than any finite exp-able value if top_k > selected
        masked_sentinel = (tl.cast(1, tl.uint64) << 32) | inv_idx_u32.to(tl.uint64)
        cand_packed = tl.where(mask_e & allowed_mask, packed, tl.where(mask_e, masked_sentinel, zero_u64))

        for k in tl.static_range(TOP_K):
            best_k = tl.max(cand_packed, axis=0)
            idx_k = _unpack_idx_i32(best_k)
            if (best_k >> 32) == 1:
                w_k = 0.0
            elif k == 0:
                w_k = inv_sum
            else:
                val_k = _unpack_val_f32(best_k)
                w_k = tl.exp2((val_k - row_max) * LOG2E) * inv_sum
            tl.store(out_weights_ptr + out_row + k, w_k)
            tl.store(out_ids_ptr + out_row + k, idx_k)
            cand_packed = tl.where(offs_e == idx_k, zero_u64, cand_packed)
    else:
        # Non-grouped fast path: k=0 argmax directly yields row_max and idx_0
        best_0 = tl.max(packed, axis=0)
        row_max = _unpack_val_f32(best_0)
        idx_0 = _unpack_idx_i32(best_0)

        exps = tl.where(mask_e, tl.exp2((x - row_max) * LOG2E), 0.0)
        inv_sum = 1.0 / tl.sum(exps, axis=0)

        tl.store(out_weights_ptr + out_row, inv_sum)
        tl.store(out_ids_ptr + out_row, idx_0)

        cand_packed = tl.where(offs_e == idx_0, zero_u64, packed)
        for k in tl.static_range(1, TOP_K):
            best_k = tl.max(cand_packed, axis=0)
            val_k = _unpack_val_f32(best_k)
            idx_k = _unpack_idx_i32(best_k)
            w_k = tl.exp2((val_k - row_max) * LOG2E) * inv_sum
            tl.store(out_weights_ptr + out_row + k, w_k)
            tl.store(out_ids_ptr + out_row + k, idx_k)
            cand_packed = tl.where(offs_e == idx_k, zero_u64, cand_packed)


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

        if self._use_groups:
            num_groups = self.num_expert_groups
            topk_group = self.topk_group
            group_size = ne // num_groups
            pow2_groups = (ne == block_e) and ((num_groups & (num_groups - 1)) == 0)
        else:
            num_groups = 1
            topk_group = 1
            group_size = 1
            pow2_groups = True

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
            NUM_GROUPS=num_groups,
            TOPK_GROUP=topk_group,
            GROUP_SIZE=group_size,
            POW2_GROUPS=pow2_groups,
            CONTIG_E=(stride_e == 1),
            num_warps=num_warps,
            num_stages=1,
        )
        return {"topk_weights": topk_weights, "topk_ids": topk_ids}
