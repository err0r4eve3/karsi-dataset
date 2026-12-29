import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["stride_xm", "n_rows", "num_experts"])
def _moe_topk_softmax_warp_kernel(
    x_ptr,
    w_ptr,
    id_ptr,
    stride_xm,
    n_rows,
    num_experts,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    IS_POW2: tl.constexpr,
):
    row_id = tl.program_id(0)
    if row_id >= n_rows:
        return

    offs_e = tl.arange(0, BLOCK_E)
    row_x_ptr = x_ptr + row_id.to(tl.int64) * stride_xm

    if IS_POW2:
        x = tl.load(row_x_ptr + offs_e).to(tl.float32)
    else:
        mask_e = offs_e < num_experts
        x = tl.load(row_x_ptr + offs_e, mask=mask_e, other=-float("inf")).to(tl.float32)

    m = tl.max(x, axis=0)
    m = tl.where(m == -float("inf"), 0.0, m)
    exp_x = tl.exp(x - m)
    if not IS_POW2:
        exp_x = tl.where(offs_e < num_experts, exp_x, 0.0)
    inv_sum = 1.0 / tl.sum(exp_x, axis=0)

    work = x
    k_offs = tl.arange(0, TOP_K)
    out_x = tl.zeros((TOP_K,), dtype=tl.float32)
    out_i = tl.zeros((TOP_K,), dtype=tl.int32)

    for k in tl.static_range(TOP_K):
        val, idx = tl.max(work, axis=0, return_indices=True)
        out_x = tl.where(k_offs == k, val, out_x)
        out_i = tl.where(k_offs == k, idx.to(tl.int32), out_i)
        work = tl.where(offs_e == idx, -float("inf"), work)

    out_w = tl.exp(out_x - m) * inv_sum
    base_o = row_id.to(tl.int64) * TOP_K + k_offs
    tl.store(w_ptr + base_o, out_w)
    tl.store(id_ptr + base_o, out_i)


_COMPILED_CACHE = {}


def _get_compiled_kernel(dev_idx: int, top_k: int, block_e: int, is_pow2: bool, x, w, ids, stride_xm, n_rows, num_experts):
    key = (dev_idx, top_k, block_e, is_pow2)
    ck = _COMPILED_CACHE.get(key)
    if ck is None:
        num_warps = 1 if block_e <= 256 else (2 if block_e <= 512 else 4)
        ck = _moe_topk_softmax_warp_kernel.warmup(
            x,
            w,
            ids,
            stride_xm,
            n_rows,
            num_experts,
            TOP_K=top_k,
            BLOCK_E=block_e,
            IS_POW2=is_pow2,
            num_warps=num_warps,
            grid=(1,),
        )
        _COMPILED_CACHE[key] = ck
    return ck


class Model(nn.Module):

    def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_expert_groups = num_expert_groups
        self.topk_group = topk_group

    def forward(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        if (
            gating_output.is_cuda
            and gating_output.ndim == 2
            and self.num_expert_groups == 0
            and self.topk_group == 0
        ):
            n_rows, num_experts = gating_output.shape
            top_k = self.top_k
            if n_rows > 0 and 0 < top_k <= num_experts and (top_k & (top_k - 1)) == 0:
                block_e = triton.next_power_of_2(num_experts)
                if block_e <= 1024:
                    is_pow2 = num_experts == block_e
                    if (
                        gating_output.dtype == torch.float32
                        and gating_output.is_contiguous()
                        and (gating_output.data_ptr() & 15) == 0
                    ):
                        dev_idx = gating_output.device.index
                        topk_weights = torch.empty((n_rows, top_k), dtype=torch.float32, device=gating_output.device)
                        topk_ids = torch.empty((n_rows, top_k), dtype=torch.int32, device=gating_output.device)
                        stride_xm = gating_output.stride(0)
                        ck = _get_compiled_kernel(
                            dev_idx,
                            top_k,
                            block_e,
                            is_pow2,
                            gating_output,
                            topk_weights,
                            topk_ids,
                            stride_xm,
                            n_rows,
                            num_experts,
                        )
                        stream = triton.runtime.driver.active.get_current_stream(dev_idx)
                        ck.run(
                            n_rows,
                            1,
                            1,
                            stream,
                            ck.function,
                            ck.packed_metadata,
                            ck.launch_metadata,
                            None,
                            None,
                            gating_output.data_ptr(),
                            topk_weights.data_ptr(),
                            topk_ids.data_ptr(),
                            stride_xm,
                            n_rows,
                            num_experts,
                        )
                        return {"topk_weights": topk_weights, "topk_ids": topk_ids}
                    else:
                        x = gating_output if gating_output.stride(1) == 1 else gating_output.contiguous()
                        topk_weights = torch.empty((n_rows, top_k), dtype=torch.float32, device=x.device)
                        topk_ids = torch.empty((n_rows, top_k), dtype=torch.int32, device=x.device)
                        num_warps = 1 if block_e <= 256 else (2 if block_e <= 512 else 4)
                        _moe_topk_softmax_warp_kernel[(n_rows,)](
                            x,
                            topk_weights,
                            topk_ids,
                            x.stride(0),
                            n_rows,
                            num_experts,
                            TOP_K=top_k,
                            BLOCK_E=block_e,
                            IS_POW2=is_pow2,
                            num_warps=num_warps,
                        )
                        return {"topk_weights": topk_weights, "topk_ids": topk_ids}

        return self._fallback(gating_output)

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
