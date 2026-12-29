import torch
import torch.nn as nn
import triton
import triton.language as tl

# Top-level tunable constants for campaign sweep
NW_128 = 1
NW_256 = 2
ROWS_PER_PROG_128 = 1
ROWS_PER_PROG_256 = 1
NUM_STAGES = 3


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
    TOP_K: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_GROUPS: tl.constexpr,
    IS_POW2_GROUPS: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INF: tl.constexpr = float("-inf")
    MIN_I64: tl.constexpr = -9223372036854775807
    offs = tl.arange(0, BLOCK_E)
    use_mask: tl.constexpr = E != BLOCK_E
    e_mask = offs < E

    for r in tl.static_range(ROWS_PER_PROG):
        row = pid * ROWS_PER_PROG + r
        if row < N:
            if IS_CONTIGUOUS:
                row_x_ptr = x_ptr + row * E + offs
            else:
                row_x_ptr = x_ptr + row * stride_xn + offs

            if use_mask:
                x = tl.load(row_x_ptr, mask=e_mask, other=NEG_INF).to(tl.float32)
            else:
                x = tl.load(row_x_ptr).to(tl.float32)

            # Softmax stats over ALL unmasked experts (fused FMA for exp2 arg)
            row_max = tl.max(x, axis=0)
            neg_max_log2 = -row_max * LOG2E
            exp_x = tl.exp2(x * LOG2E + neg_max_log2)
            if use_mask:
                exp_x = tl.where(e_mask, exp_x, 0.0)
            inv_sum_exp = 1.0 / tl.sum(exp_x, axis=0)

            # Optional group-max top-k filtering on raw pre-exp fp32 logits
            if HAS_GROUPS:
                if IS_POW2_GROUPS:
                    x_g = tl.reshape(x, (NUM_GROUPS, GROUP_SIZE))
                    g_max = tl.max(x_g, axis=1)
                    g_offs = tl.arange(0, NUM_GROUPS)
                    g_norm = g_max + 0.0
                    g_bits = g_norm.to(tl.int32, bitcast=True)
                    g_sort = g_bits ^ ((g_bits >> 31) & 0x7FFFFFFF)
                    g_packed = (g_sort.to(tl.int64) << 16) | (0xFFFF - g_offs.to(tl.int64))
                    keep_g = tl.zeros((NUM_GROUPS,), dtype=tl.int32)
                    for gk in tl.static_range(TOPK_GROUP):
                        best_gp = tl.max(g_packed, axis=0)
                        best_g = (0xFFFF - (best_gp & 0xFFFF)).to(tl.int32)
                        keep_g = keep_g | (g_offs == best_g).to(tl.int32)
                        if gk < TOPK_GROUP - 1:
                            g_packed = tl.where(g_offs == best_g, MIN_I64, g_packed)
                    keep_elem = tl.reshape(
                        tl.broadcast_to(keep_g[:, None], (NUM_GROUPS, GROUP_SIZE)),
                        (BLOCK_E,),
                    )
                    x_sel = tl.where(keep_elem != 0, x, NEG_INF)
                else:
                    g_offs_full = offs // GROUP_SIZE
                    used_mask = tl.zeros((BLOCK_E,), dtype=tl.int32)
                    keep_elem = tl.zeros((BLOCK_E,), dtype=tl.int32)
                    for _ in tl.static_range(TOPK_GROUP):
                        cand_x = tl.where(used_mask == 0, x, NEG_INF)
                        if use_mask:
                            cand_x = tl.where(e_mask, cand_x, NEG_INF)
                        c_norm = cand_x + 0.0
                        c_bits = c_norm.to(tl.int32, bitcast=True)
                        c_sort = c_bits ^ ((c_bits >> 31) & 0x7FFFFFFF)
                        c_packed = (c_sort.to(tl.int64) << 16) | (0xFFFF - g_offs_full.to(tl.int64))
                        c_packed = tl.where(used_mask == 0, c_packed, MIN_I64)
                        if use_mask:
                            c_packed = tl.where(e_mask, c_packed, MIN_I64)
                        best_cp = tl.max(c_packed, axis=0)
                        best_g = (0xFFFF - (best_cp & 0xFFFF)).to(tl.int32)
                        in_best_g = (g_offs_full == best_g).to(tl.int32)
                        keep_elem = keep_elem | in_best_g
                        used_mask = used_mask | in_best_g
                    x_sel = tl.where(keep_elem != 0, x, NEG_INF)
            else:
                x_sel = x

            # Monotonic top-k selection on raw pre-exp fp32 logits with lowest-index tie-break
            x_norm = x_sel + 0.0
            bits = x_norm.to(tl.int32, bitcast=True)
            sortable = bits ^ ((bits >> 31) & 0x7FFFFFFF)
            packed = (sortable.to(tl.int64) << 16) | (0xFFFF - offs.to(tl.int64))
            if use_mask:
                packed = tl.where(e_mask, packed, MIN_I64)
            if HAS_GROUPS:
                packed = tl.where(keep_elem != 0, packed, MIN_I64)

            if IS_CONTIGUOUS:
                row_w_ptr = out_w_ptr + row * TOP_K
                row_i_ptr = out_i_ptr + row * TOP_K
            else:
                row_w_ptr = out_w_ptr + row * stride_wn
                row_i_ptr = out_i_ptr + row * stride_in

            for k in tl.static_range(TOP_K):
                best_p = tl.max(packed, axis=0)
                best_idx = (0xFFFF - (best_p & 0xFFFF)).to(tl.int32)
                best_s = (best_p >> 16).to(tl.int32)
                best_bits = best_s ^ ((best_s >> 31) & 0x7FFFFFFF)
                best_val = best_bits.to(tl.float32, bitcast=True)
                best_w = tl.exp2(best_val * LOG2E + neg_max_log2) * inv_sum_exp
                if HAS_GROUPS:
                    best_w = tl.where(best_p > MIN_I64, best_w, 0.0)
                tl.store(row_w_ptr + k, best_w)
                tl.store(row_i_ptr + k, best_idx)
                if k < TOP_K - 1:
                    packed = tl.where(offs == best_idx, MIN_I64, packed)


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
            nw = NW_128
            rows_per_prog = ROWS_PER_PROG_128
        else:
            nw = NW_256
            rows_per_prog = ROWS_PER_PROG_256

        is_contig = gating_output.is_contiguous()
        grid = (triton.cdiv(N, rows_per_prog),)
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
            TOP_K=self.top_k,
            NUM_GROUPS=num_groups,
            TOPK_GROUP=topk_group,
            GROUP_SIZE=group_size,
            HAS_GROUPS=has_groups,
            IS_POW2_GROUPS=is_pow2_groups,
            IS_CONTIGUOUS=is_contig,
            ROWS_PER_PROG=rows_per_prog,
            num_warps=nw,
            num_stages=NUM_STAGES,
        )
        return {"topk_weights": out_w, "topk_ids": out_i}
