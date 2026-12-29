import torch
import torch.nn as nn
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _moe_topk_gating_softmax_kernel(
    gating_ptr,
    out_weights_ptr,
    out_ids_ptr,
    n_rows,
    stride_m,
    stride_e,
    n_experts,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    EXACT_E: tl.constexpr,
    USE_GROUPS: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    POW2_GROUPS: tl.constexpr,
    CONTIG_E: tl.constexpr,
    ALIGNED_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if ALIGNED_M:
        stride_m = tl.multiple_of(stride_m, 4)
    offs_e = tl.arange(0, BLOCK_E)
    inv_idx_u32 = (~offs_e).to(tl.uint32, bitcast=True)
    zero_u64 = tl.cast(0, tl.uint64)

    base_row = pid * ROWS_PER_CTA
    for r in range(ROWS_PER_CTA):
        row = base_row + r
        if row < n_rows:
            if CONTIG_E:
                ptrs = gating_ptr + row * stride_m + offs_e
            else:
                ptrs = gating_ptr + row * stride_m + offs_e * stride_e

            if EXACT_E:
                x = tl.load(ptrs).to(tl.float32)
                mask_e = offs_e < BLOCK_E
            else:
                mask_e = offs_e < n_experts
                x = tl.load(ptrs, mask=mask_e, other=float("-inf")).to(tl.float32)

            x_norm = x + 0.0
            bits_i32 = x_norm.to(tl.int32, bitcast=True)
            sign_mask = (bits_i32 >> 31) | (-2147483648)
            ordered_u32 = (bits_i32 ^ sign_mask).to(tl.uint32, bitcast=True)

            packed = (ordered_u32.to(tl.uint64) << 32) | inv_idx_u32.to(tl.uint64)
            if not EXACT_E:
                packed = tl.where(mask_e, packed, zero_u64)

            out_row = row * TOP_K

            if USE_GROUPS:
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
                            g_hi_i32 = (best_g_packed >> 32).to(tl.uint32).to(tl.int32, bitcast=True)
                            g_umask = (~(g_hi_i32 >> 31)) | (-2147483648)
                            row_max = (g_hi_i32 ^ g_umask).to(tl.float32, bitcast=True)
                        best_g = (~(best_g_packed.to(tl.int32))).to(tl.int32)
                        allowed_mask = allowed_mask | (group_ids == best_g)
                        group_packed = tl.where(offs_g == best_g, zero_u64, group_packed)
                else:
                    group_ids = offs_e // GROUP_SIZE
                    global_best = tl.max(packed, axis=0)
                    g_hi_i32 = (global_best >> 32).to(tl.uint32).to(tl.int32, bitcast=True)
                    g_umask = (~(g_hi_i32 >> 31)) | (-2147483648)
                    row_max = (g_hi_i32 ^ g_umask).to(tl.float32, bitcast=True)

                    allowed_mask = offs_e < 0
                    for _ in tl.static_range(TOPK_GROUP):
                        best_g_val = zero_u64
                        best_g = 0
                        for g in tl.static_range(NUM_GROUPS):
                            g_active = (group_ids == g) & (~allowed_mask)
                            if not EXACT_E:
                                g_active = mask_e & g_active
                            g_max = tl.max(tl.where(g_active, packed, zero_u64), axis=0) >> 32
                            if g_max > best_g_val:
                                best_g_val = g_max
                                best_g = g
                        allowed_mask = allowed_mask | (group_ids == best_g)

                if EXACT_E:
                    exps = tl.exp2((x - row_max) * LOG2E)
                else:
                    exps = tl.where(mask_e, tl.exp2((x - row_max) * LOG2E), 0.0)
                inv_sum = 1.0 / tl.sum(exps, axis=0)

                masked_sentinel = (tl.cast(1, tl.uint64) << 32) | inv_idx_u32.to(tl.uint64)
                if EXACT_E:
                    cand_packed = tl.where(allowed_mask, packed, masked_sentinel)
                else:
                    cand_packed = tl.where(mask_e & allowed_mask, packed, tl.where(mask_e, masked_sentinel, zero_u64))

                for k in tl.static_range(TOP_K):
                    best_k = tl.max(cand_packed, axis=0)
                    idx_k = (~(best_k.to(tl.int32))).to(tl.int32)
                    if (best_k >> 32) == 1:
                        w_k = 0.0
                    elif k == 0:
                        w_k = inv_sum
                    else:
                        hi_i32 = (best_k >> 32).to(tl.uint32).to(tl.int32, bitcast=True)
                        umask = (~(hi_i32 >> 31)) | (-2147483648)
                        val_k = (hi_i32 ^ umask).to(tl.float32, bitcast=True)
                        w_k = tl.exp2((val_k - row_max) * LOG2E) * inv_sum
                    tl.store(out_weights_ptr + out_row + k, w_k)
                    tl.store(out_ids_ptr + out_row + k, idx_k)
                    cand_packed = tl.where(offs_e == idx_k, zero_u64, cand_packed)
            else:
                best_0 = tl.max(packed, axis=0)
                hi0_i32 = (best_0 >> 32).to(tl.uint32).to(tl.int32, bitcast=True)
                umask0 = (~(hi0_i32 >> 31)) | (-2147483648)
                row_max = (hi0_i32 ^ umask0).to(tl.float32, bitcast=True)
                idx_0 = (~(best_0.to(tl.int32))).to(tl.int32)

                if EXACT_E:
                    exps = tl.exp2((x - row_max) * LOG2E)
                else:
                    exps = tl.where(mask_e, tl.exp2((x - row_max) * LOG2E), 0.0)
                inv_sum = 1.0 / tl.sum(exps, axis=0)

                tl.store(out_weights_ptr + out_row, inv_sum)
                tl.store(out_ids_ptr + out_row, idx_0)

                cand_packed = tl.where(offs_e == idx_0, zero_u64, packed)
                for k in tl.static_range(1, TOP_K):
                    best_k = tl.max(cand_packed, axis=0)
                    hi_i32 = (best_k >> 32).to(tl.uint32).to(tl.int32, bitcast=True)
                    umask = (~(hi_i32 >> 31)) | (-2147483648)
                    val_k = (hi_i32 ^ umask).to(tl.float32, bitcast=True)
                    idx_k = (~(best_k.to(tl.int32))).to(tl.int32)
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
        top_k = self.top_k
        device = gating_output.device
        topk_weights = torch.empty((n, top_k), dtype=torch.float32, device=device)
        topk_ids = torch.empty((n, top_k), dtype=torch.int32, device=device)
        if n == 0 or top_k == 0:
            return {"topk_weights": topk_weights, "topk_ids": topk_ids}

        if ne == 128:
            block_e = 128
            num_warps = 1
            exact_e = True
        elif ne == 256:
            block_e = 256
            num_warps = 1
            exact_e = True
        else:
            block_e = triton.next_power_of_2(ne)
            num_warps = 1 if block_e <= 256 else (2 if block_e <= 512 else 4)
            exact_e = ne == block_e

        rows_per_cta = 4 if n >= 4096 else 1
        grid_n = (n + rows_per_cta - 1) // rows_per_cta

        stride_m, stride_e = gating_output.stride()
        contig_e = stride_e == 1
        aligned_m = contig_e and ((stride_m & 3) == 0)

        if self._use_groups:
            num_groups = self.num_expert_groups
            topk_group = self.topk_group
            group_size = ne // num_groups
            pow2_groups = exact_e and ((num_groups & (num_groups - 1)) == 0)
        else:
            num_groups = 1
            topk_group = 1
            group_size = 1
            pow2_groups = True

        _moe_topk_gating_softmax_kernel[(grid_n,)](
            gating_output,
            topk_weights,
            topk_ids,
            n,
            stride_m,
            stride_e,
            ne,
            TOP_K=top_k,
            BLOCK_E=block_e,
            ROWS_PER_CTA=rows_per_cta,
            EXACT_E=exact_e,
            USE_GROUPS=self._use_groups,
            NUM_GROUPS=num_groups,
            TOPK_GROUP=topk_group,
            GROUP_SIZE=group_size,
            POW2_GROUPS=pow2_groups,
            CONTIG_E=contig_e,
            ALIGNED_M=aligned_m,
            num_warps=num_warps,
            num_stages=1,
        )
        return {"topk_weights": topk_weights, "topk_ids": topk_ids}
