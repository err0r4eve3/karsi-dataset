import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_kernel(ids_ptr, counts_ptr, T, E: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    for start in range(0, T, BLOCK):
        idx = start + offs
        valid = idx < T
        v = tl.load(ids_ptr + idx, mask=valid, other=-1)
        acc += (valid & (v == e)).to(tl.int32)
    tl.store(counts_ptr + e, tl.sum(acc, axis=0))


@triton.jit
def _scatter_kernel(ids_ptr, counts_ptr, sorted_ptr, expert_ids_ptr, num_post_ptr,
                    T, E: tl.constexpr, E_P2: tl.constexpr, BS: tl.constexpr,
                    BLOCK: tl.constexpr, PAD_P2: tl.constexpr, BLK_B: tl.constexpr):
    e = tl.program_id(0)
    eoffs = tl.arange(0, E_P2)
    emask = eoffs < E
    counts = tl.load(counts_ptr + eoffs, mask=emask, other=0)
    padded = tl.where(emask & (counts > 0), ((counts + (BS - 1)) // BS) * BS, 0)
    incl = tl.cumsum(padded, axis=0)
    total = tl.sum(padded, axis=0)
    is_e = eoffs == e
    offset_e = tl.sum(tl.where(is_e, incl - padded, 0), axis=0)
    padded_e = tl.sum(tl.where(is_e, padded, 0), axis=0)
    count_e = tl.sum(tl.where(is_e, counts, 0), axis=0)
    if e == 0:
        tl.store(num_post_ptr, total)
    running = tl.zeros((), dtype=tl.int32)
    offs = tl.arange(0, BLOCK)
    for start in range(0, T, BLOCK):
        idx = start + offs
        valid = idx < T
        v = tl.load(ids_ptr + idx, mask=valid, other=-1)
        match = valid & (v == e)
        mi = match.to(tl.int32)
        local = tl.cumsum(mi, axis=0) - 1
        outpos = offset_e + running + local
        tl.store(sorted_ptr + outpos, idx, mask=match & (padded_e > 0))
        running += tl.sum(mi, axis=0)
    pad_n = padded_e - count_e
    pidx = tl.arange(0, PAD_P2)
    pmask = (pidx < pad_n) & (padded_e > 0)
    tl.store(sorted_ptr + offset_e + count_e + pidx,
             tl.zeros((PAD_P2,), dtype=tl.int32) + T, mask=pmask)
    nb = padded_e // BS
    boffs = tl.arange(0, BLK_B)
    bbase = offset_e // BS
    for bstart in range(0, nb, BLK_B):
        bm = (bstart + boffs) < nb
        tl.store(expert_ids_ptr + bbase + bstart + boffs,
                 tl.zeros((BLK_B,), dtype=tl.int32) + e, mask=bm)


class Model(nn.Module):

    def __init__(self, block_size: int, num_experts: int) -> None:
        super().__init__()
        self.block_size = block_size
        self.num_experts = num_experts

    def forward(self, topk_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        flat_ids = topk_ids.flatten()
        T = flat_ids.numel()
        E = int(self.num_experts)
        BS = int(self.block_size)
        E_P2 = max(1, triton.next_power_of_2(E))
        PAD_P2 = max(1, triton.next_power_of_2(BS))
        device = topk_ids.device
        counts = torch.empty((E,), dtype=torch.int32, device=device)
        _count_kernel[(E,)](flat_ids, counts, T, E=E, BLOCK=1024, num_warps=4)
        c_cpu = counts.cpu()
        padded = torch.where(c_cpu > 0, ((c_cpu + (BS - 1)) // BS) * BS, torch.zeros_like(c_cpu))
        total = int(padded.sum().item())
        sorted_token_ids = torch.empty((total,), dtype=torch.int32, device=device)
        expert_ids = torch.empty((total // BS,), dtype=torch.int32, device=device)
        num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=device)
        _scatter_kernel[(E,)](flat_ids, counts, sorted_token_ids, expert_ids, num_tokens_post_pad,
                              T, E=E, E_P2=E_P2, BS=BS, BLOCK=1024, PAD_P2=PAD_P2, BLK_B=512,
                              num_warps=4)
        return {'sorted_token_ids': sorted_token_ids, 'expert_ids': expert_ids,
                'num_tokens_post_pad': num_tokens_post_pad}
