import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _moe_fused_kernel(
    ids_ptr,
    counts_ptr,
    sorted_ptr,
    cumsum_ptr,
    n_rows,
    n_cols,
    stride_r,
    stride_c,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    expert = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    row = offs // BLOCK_K
    col = offs % BLOCK_K

    # Pass 1: count in-bounds entries with id < expert => cumsum[expert].
    offset = 0
    for start in range(0, n_rows, BLOCK_R):
        rows = start + row
        mask = (rows < n_rows) & (col < n_cols)
        vals = tl.load(ids_ptr + rows * stride_r + col * stride_c, mask=mask, other=-1)
        lt = (vals < expert) & mask
        offset += tl.sum(lt.to(tl.int32), axis=0)
    tl.store(cumsum_ptr + expert, offset)

    # Pass 2: stable scatter of flat indices for this expert.
    base = offset
    for start in range(0, n_rows, BLOCK_R):
        rows = start + row
        mask = (rows < n_rows) & (col < n_cols)
        vals = tl.load(ids_ptr + rows * stride_r + col * stride_c, mask=mask, other=-1)
        match = (vals == expert) & mask
        rank = tl.cumsum(match.to(tl.int32), axis=0) - 1
        pos = base + rank
        flat_idx = rows * n_cols + col
        tl.store(sorted_ptr + pos, flat_idx, mask=match)
        base += tl.sum(match.to(tl.int32), axis=0)

    tl.store(counts_ptr + expert, base - offset)
    tl.store(
        cumsum_ptr + NUM_EXPERTS,
        base,
        mask=(expert == NUM_EXPERTS - 1),
    )


class Model(nn.Module):

    def __init__(self, num_experts: int=128, block_size: int=128) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.block_size = int(block_size)

    def forward(self, topk_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        if topk_ids.dim() == 1:
            x = topk_ids.unsqueeze(0)
        elif topk_ids.dim() == 2:
            x = topk_ids
        else:
            x = topk_ids.reshape(1, -1)

        n_rows = x.shape[0]
        n_cols = x.shape[1]
        stride_r = x.stride(0)
        stride_c = x.stride(1)
        num_experts = self.num_experts
        device = topk_ids.device

        counts = torch.empty(num_experts, dtype=torch.int32, device=device)
        cumsum = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
        sorted_token_ids = torch.empty(x.numel(), dtype=torch.int32, device=device)

        BLOCK_K = triton.next_power_of_2(n_cols) if n_cols > 0 else 1
        BR = triton.next_power_of_2(n_rows) if n_rows > 0 else 1
        if BR > 256:
            BR = 256
        BLOCK = BR * BLOCK_K
        num_warps = 1 if BLOCK <= 64 else (2 if BLOCK <= 256 else 4)

        grid = (num_experts,)
        _moe_fused_kernel[grid](
            x,
            counts,
            sorted_token_ids,
            cumsum,
            n_rows,
            n_cols,
            stride_r,
            stride_c,
            NUM_EXPERTS=num_experts,
            BLOCK_R=BR,
            BLOCK_K=BLOCK_K,
            BLOCK=BLOCK,
            num_warps=num_warps,
        )
        return {
            'sorted_token_ids': sorted_token_ids,
            'expert_token_counts': counts,
            'cumsum': cumsum,
        }
