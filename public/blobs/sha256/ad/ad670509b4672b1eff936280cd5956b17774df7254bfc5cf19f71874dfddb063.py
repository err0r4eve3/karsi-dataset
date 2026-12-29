import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _moe_topk_softmax_pow2_kernel(
    x_ptr,
    w_ptr,
    id_ptr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    row_id = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    x = tl.load(x_ptr + row_id.to(tl.int64) * BLOCK_E + offs_e).to(tl.float32)

    m, idx0 = tl.max(x, axis=0, return_indices=True)
    m_safe = tl.where(m == -float("inf"), 0.0, m)
    inv_sum = 1.0 / tl.sum(tl.exp(x - m_safe), axis=0)

    k_offs = tl.arange(0, TOP_K)
    out_x = tl.where(k_offs == 0, m, 0.0)
    out_i = tl.where(k_offs == 0, idx0.to(tl.int32), 0)
    work = tl.where(offs_e == idx0, -float("inf"), x)

    for k in tl.static_range(1, TOP_K):
        val, idx = tl.max(work, axis=0, return_indices=True)
        out_x = tl.where(k_offs == k, val, out_x)
        out_i = tl.where(k_offs == k, idx.to(tl.int32), out_i)
        work = tl.where(offs_e == idx, -float("inf"), work)

    out_w = tl.exp(out_x - m_safe) * inv_sum
    base_o = row_id.to(tl.int64) * TOP_K + k_offs
    tl.store(w_ptr + base_o, out_w)
    tl.store(id_ptr + base_o, out_i)


@triton.jit(do_not_specialize=["stride_xm", "n_rows", "num_experts"])
def _moe_topk_softmax_general_kernel(
    x_ptr,
    w_ptr,
    id_ptr,
    stride_xm,
    n_rows,
    num_experts,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    row_id = tl.program_id(0)
    if row_id >= n_rows:
        return

    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < num_experts
    x = tl.load(
        x_ptr + row_id.to(tl.int64) * stride_xm + offs_e,
        mask=mask_e,
        other=-float("inf"),
    ).to(tl.float32)

    m, idx0 = tl.max(x, axis=0, return_indices=True)
    m_safe = tl.where(m == -float("inf"), 0.0, m)
    exp_x = tl.where(mask_e, tl.exp(x - m_safe), 0.0)
    inv_sum = 1.0 / tl.sum(exp_x, axis=0)

    k_offs = tl.arange(0, TOP_K)
    out_x = tl.where(k_offs == 0, m, 0.0)
    out_i = tl.where(k_offs == 0, idx0.to(tl.int32), 0)
    work = tl.where(offs_e == idx0, -float("inf"), x)

    for k in tl.static_range(1, TOP_K):
        val, idx = tl.max(work, axis=0, return_indices=True)
        out_x = tl.where(k_offs == k, val, out_x)
        out_i = tl.where(k_offs == k, idx.to(tl.int32), out_i)
        work = tl.where(offs_e == idx, -float("inf"), work)

    out_w = tl.exp(out_x - m_safe) * inv_sum
    base_o = row_id.to(tl.int64) * TOP_K + k_offs
    tl.store(w_ptr + base_o, out_w)
    tl.store(id_ptr + base_o, out_i)


_FAST_CACHE = {}
_GET_STREAM = triton.runtime.driver.active.get_current_stream
_F32 = torch.float32
_I32 = torch.int32


def _compile_pow2(key, top_k: int, num_experts: int, x, w, ids):
    num_warps = 1 if num_experts <= 256 else (2 if num_experts <= 512 else 4)
    ck = _moe_topk_softmax_pow2_kernel.warmup(
        x,
        w,
        ids,
        TOP_K=top_k,
        BLOCK_E=num_experts,
        num_warps=num_warps,
        grid=(1,),
    )
    entry = (ck.run, ck.function, ck.packed_metadata, ck.launch_metadata)
    _FAST_CACHE[key] = entry
    return entry


class Model(nn.Module):

    def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_expert_groups = num_expert_groups
        self.topk_group = topk_group
        self._fast_ok = (
            num_expert_groups == 0
            and topk_group == 0
            and top_k > 0
            and (top_k & (top_k - 1)) == 0
        )

    def forward(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        if self._fast_ok and gating_output.is_cuda and gating_output.ndim == 2:
            n_rows, num_experts = gating_output.shape
            top_k = self.top_k
            if n_rows > 0 and top_k <= num_experts:
                if (
                    gating_output.dtype is _F32
                    and (num_experts & (num_experts - 1)) == 0
                    and num_experts <= 1024
                    and gating_output.is_contiguous()
                ):
                    x_ptr = gating_output.data_ptr()
                    if (x_ptr & 15) == 0:
                        topk_weights = gating_output.new_empty((n_rows, top_k))
                        topk_ids = gating_output.new_empty((n_rows, top_k), dtype=_I32)
                        dev_idx = gating_output.device.index
                        key = (dev_idx, top_k, num_experts)
                        entry = _FAST_CACHE.get(key)
                        if entry is None:
                            entry = _compile_pow2(key, top_k, num_experts, gating_output, topk_weights, topk_ids)
                        run, fn, pmeta, lmeta = entry
                        run(
                            n_rows,
                            1,
                            1,
                            _GET_STREAM(dev_idx),
                            fn,
                            pmeta,
                            lmeta,
                            None,
                            None,
                            x_ptr,
                            topk_weights.data_ptr(),
                            topk_ids.data_ptr(),
                        )
                        return {"topk_weights": topk_weights, "topk_ids": topk_ids}
                    else:
                        topk_weights = gating_output.new_empty((n_rows, top_k))
                        topk_ids = gating_output.new_empty((n_rows, top_k), dtype=_I32)
                        num_warps = 1 if num_experts <= 256 else (2 if num_experts <= 512 else 4)
                        _moe_topk_softmax_pow2_kernel[(n_rows,)](
                            gating_output,
                            topk_weights,
                            topk_ids,
                            TOP_K=top_k,
                            BLOCK_E=num_experts,
                            num_warps=num_warps,
                        )
                        return {"topk_weights": topk_weights, "topk_ids": topk_ids}

                block_e = 1 << (num_experts - 1).bit_length()
                if block_e <= 1024:
                    x = gating_output if gating_output.stride(1) == 1 else gating_output.contiguous()
                    topk_weights = torch.empty((n_rows, top_k), dtype=_F32, device=x.device)
                    topk_ids = torch.empty((n_rows, top_k), dtype=_I32, device=x.device)
                    num_warps = 1 if block_e <= 256 else (2 if block_e <= 512 else 4)
                    _moe_topk_softmax_general_kernel[(n_rows,)](
                        x,
                        topk_weights,
                        topk_ids,
                        x.stride(0),
                        n_rows,
                        num_experts,
                        TOP_K=top_k,
                        BLOCK_E=block_e,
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
