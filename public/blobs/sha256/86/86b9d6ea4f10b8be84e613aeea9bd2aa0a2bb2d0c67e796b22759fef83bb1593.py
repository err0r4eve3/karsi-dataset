import torch
import torch.nn as nn
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _topk8_softmax_row_kernel(
    x_ptr,
    w_ptr,
    id_ptr,
    stride_xm,
    stride_wm,
    stride_im,
    M,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    EVEN_E: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, E)
    x_row_ptr = x_ptr + row.to(tl.int64) * stride_xm

    if EVEN_E:
        x = tl.load(x_row_ptr + offs).to(tl.float32)
    else:
        mask = offs < E
        x = tl.load(x_row_ptr + offs, mask=mask, other=float("-inf")).to(tl.float32)

    # First max is both the softmax shift AND the top-0 value
    row_max = tl.max(x, axis=0)
    exp_x = tl.exp2((x - row_max) * 1.4426950408889634)
    row_sum = tl.sum(exp_x, axis=0)
    inv_sum = 1.0 / row_sum

    w_row_ptr = w_ptr + row.to(tl.int64) * stride_wm
    id_row_ptr = id_ptr + row.to(tl.int64) * stride_im

    cur = x
    for k in tl.static_range(0, TOP_K):
        idx = tl.argmax(cur, axis=0, tie_break_left=True)
        # Extract value at idx from original x without a second reduction
        val = tl.load(x_row_ptr + idx).to(tl.float32)
        w = tl.exp2((val - row_max) * 1.4426950408889634) * inv_sum
        tl.store(w_row_ptr + k, w)
        tl.store(id_row_ptr + k, idx.to(tl.int32))
        cur = tl.where(offs == idx, float("-inf"), cur)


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
        device = gating_output.device
        out_w = torch.empty((M, self.top_k), dtype=torch.float32, device=device)
        out_id = torch.empty((M, self.top_k), dtype=torch.int32, device=device)

        s_xm = gating_output.stride(0)
        if gating_output.stride(1) != 1:
            gating_output = gating_output.contiguous()
            s_xm = E

        s_wm = self.top_k
        s_im = self.top_k

        if self._fast_ungrouped and (E == 128 or E == 256):
            _topk8_softmax_row_kernel[(M,)](
                gating_output,
                out_w,
                out_id,
                s_xm,
                s_wm,
                s_im,
                M,
                E=E,
                TOP_K=self.top_k,
                EVEN_E=True,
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
                s_wm,
                s_im,
                E,
                BLOCK_E=block_e,
                TOP_K=self.top_k,
                NUM_GROUPS=self.num_expert_groups,
                TOPK_GROUP=self.topk_group,
                num_warps=num_warps,
                num_stages=1,
            )
        return {"topk_weights": out_w, "topk_ids": out_id}
