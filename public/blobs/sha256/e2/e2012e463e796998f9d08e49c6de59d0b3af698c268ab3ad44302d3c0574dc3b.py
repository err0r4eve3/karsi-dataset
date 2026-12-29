import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_softmax_u64_row_kernel(
    x_ptr,
    w_ptr,
    id_ptr,
    stride_xm,
    stride_wm,
    stride_im,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, E)
    x_row_ptr = x_ptr + row.to(tl.int64) * stride_xm
    x = tl.load(x_row_ptr + offs).to(tl.float32)

    # Normalize -0.0 to +0.0 for exact tie-break with torch.topk
    x_norm = x + 0.0
    bits = x_norm.to(tl.uint32, bitcast=True)
    flip = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)
    ordered = bits ^ flip

    # Pack (ordered_f32 << 32) | (0xFFFFFFFF - offs) so max() selects
    # highest logit with exact lowest-index tie-break in ONE reduction.
    inv_offs = (0xFFFFFFFF - offs.to(tl.uint32)).to(tl.uint64)
    packed = (ordered.to(tl.uint64) << 32) | inv_offs

    w_row_ptr = w_ptr + row.to(tl.int64) * stride_wm
    id_row_ptr = id_ptr + row.to(tl.int64) * stride_im

    # k = 0 gives row_max for free!
    best_p0 = tl.max(packed, axis=0)
    best_o0 = (best_p0 >> 32).to(tl.uint32)
    unflip0 = tl.where((best_o0 & 0x80000000) != 0, 0x80000000, 0xFFFFFFFF)
    row_max = (best_o0 ^ unflip0).to(tl.float32, bitcast=True)
    best_idx0 = (0xFFFFFFFF - (best_p0 & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    packed = tl.where(packed == best_p0, 0, packed)

    # Compute softmax denominator using row_max from k=0
    exp_x = tl.exp2((x - row_max) * 1.4426950408889634)
    row_sum = tl.sum(exp_x, axis=0)
    inv_sum = 1.0 / row_sum

    # Store top-0
    tl.store(w_row_ptr + 0, inv_sum)  # exp2(0) * inv_sum == inv_sum
    tl.store(id_row_ptr + 0, best_idx0)

    # Store top-1 .. top-(K-1) with zero dependent global loads
    for k in tl.static_range(1, TOP_K):
        best_p = tl.max(packed, axis=0)
        best_o = (best_p >> 32).to(tl.uint32)
        unflip = tl.where((best_o & 0x80000000) != 0, 0x80000000, 0xFFFFFFFF)
        val = (best_o ^ unflip).to(tl.float32, bitcast=True)
        best_idx = (0xFFFFFFFF - (best_p & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
        w = tl.exp2((val - row_max) * 1.4426950408889634) * inv_sum
        tl.store(w_row_ptr + k, w)
        tl.store(id_row_ptr + k, best_idx)
        packed = tl.where(packed == best_p, 0, packed)


@triton.jit
def _topk_softmax_generic_kernel(
    x_ptr,
    w_ptr,
    id_ptr,
    stride_xm,
    stride_wm,
    stride_im,
    E,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    valid = offs < E
    x_row_ptr = x_ptr + row.to(tl.int64) * stride_xm
    x = tl.load(x_row_ptr + offs, mask=valid, other=float("-inf")).to(tl.float32)

    row_max = tl.max(x, axis=0)
    exp_x = tl.exp2((x - row_max) * 1.4426950408889634)
    exp_x = tl.where(valid, exp_x, 0.0)
    row_sum = tl.sum(exp_x, axis=0)
    inv_sum = 1.0 / row_sum

    cur = x
    if NUM_GROUPS > 0 and TOPK_GROUP > 0:
        group_size = E // NUM_GROUPS
        group_id = offs // group_size
        keep_mask = tl.zeros([BLOCK_E], dtype=tl.int1)
        g_cur = x
        for _ in range(0, TOPK_GROUP):
            g_idx = tl.argmax(g_cur, axis=0, tie_break_left=True)
            best_g = g_idx // group_size
            is_best_g = (group_id == best_g) & valid
            keep_mask = keep_mask | is_best_g
            g_cur = tl.where(is_best_g, float("-inf"), g_cur)
        cur = tl.where(keep_mask, x, float("-inf"))

    w_row_ptr = w_ptr + row.to(tl.int64) * stride_wm
    id_row_ptr = id_ptr + row.to(tl.int64) * stride_im

    for k in range(0, TOP_K):
        idx = tl.argmax(cur, axis=0, tie_break_left=True)
        val = tl.load(x_row_ptr + idx, mask=idx < E, other=float("-inf")).to(tl.float32)
        is_neg_inf = val == float("-inf")
        w = tl.where(is_neg_inf, 0.0, tl.exp2((val - row_max) * 1.4426950408889634) * inv_sum)
        tl.store(w_row_ptr + k, w)
        tl.store(id_row_ptr + k, idx.to(tl.int32))
        cur = tl.where(offs == idx, float("-inf"), cur)


class Model(nn.Module):
    def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_expert_groups = num_expert_groups
        self.topk_group = topk_group
        self._fast_ungrouped = (num_expert_groups == 0 or topk_group == 0)

    def forward(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        M, E = gating_output.shape
        K = self.top_k
        n_elem = M * K
        buf = torch.empty((n_elem * 2,), dtype=torch.float32, device=gating_output.device)
        out_w = buf[:n_elem].view(M, K)
        out_id = buf[n_elem:].view(torch.int32).view(M, K)

        s_xm = gating_output.stride(0)
        if gating_output.stride(1) != 1:
            gating_output = gating_output.contiguous()
            s_xm = E

        if self._fast_ungrouped and (E == 128 or E == 256):
            _topk_softmax_u64_row_kernel[(M,)](
                gating_output,
                out_w,
                out_id,
                s_xm,
                K,
                K,
                E=E,
                TOP_K=K,
                num_warps=1,
                num_stages=1,
            )
        else:
            block_e = triton.next_power_of_2(E)
            num_warps = 1 if block_e <= 256 else (2 if block_e <= 512 else 4)
            _topk_softmax_generic_kernel[(M,)](
                gating_output,
                out_w,
                out_id,
                s_xm,
                K,
                K,
                E,
                BLOCK_E=block_e,
                TOP_K=K,
                NUM_GROUPS=self.num_expert_groups,
                TOPK_GROUP=self.topk_group,
                num_warps=num_warps,
                num_stages=1,
            )
        return {"topk_weights": out_w, "topk_ids": out_id}
