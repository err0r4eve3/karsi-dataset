import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_kernel(ids_ptr, counts_ptr,
                  N, K: tl.constexpr, S0, S1,
                  E: tl.constexpr, BLOCK_N: tl.constexpr):
    e = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    acc = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK_N):
        i = start + offs
        m = i < N
        t = i // K
        k = i % K
        v = tl.load(ids_ptr + t * S0 + k * S1, mask=m, other=-1)
        acc += tl.sum(((v == e) & m).to(tl.int32))
    tl.store(counts_ptr + e, acc)


@triton.jit
def _cumsum_scatter_kernel(ids_ptr, counts_ptr, cumsum_ptr, out_ptr,
                           N, K: tl.constexpr, S0, S1,
                           E: tl.constexpr, BLOCK_E: tl.constexpr,
                           BLOCK_N: tl.constexpr):
    e = tl.program_id(0)
    eoffs = tl.arange(0, BLOCK_E)
    emask = eoffs < E
    c = tl.load(counts_ptr + eoffs, mask=emask, other=0)
    start = tl.sum(tl.where(eoffs < e, c, 0))
    tl.store(cumsum_ptr + e, start)
    total = tl.sum(c)
    one = tl.arange(0, 1)
    tl.store(cumsum_ptr + E + one,
             total + one,
             mask=(e == E - 1) & (one >= 0))

    offs = tl.arange(0, BLOCK_N)
    run = tl.zeros((), dtype=tl.int32)
    for blk in range(0, N, BLOCK_N):
        i = blk + offs
        m = i < N
        t = i // K
        k = i % K
        v = tl.load(ids_ptr + t * S0 + k * S1, mask=m, other=-1)
        hit = (v == e) & m
        hit_i = hit.to(tl.int32)
        rank = tl.cumsum(hit_i, axis=0)
        pos = start + run + rank - 1
        tl.store(out_ptr + pos, i, mask=hit)
        run += tl.sum(hit_i)


class Model(nn.Module):

    def __init__(self, num_experts: int=128, block_size: int=128) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.block_size = int(block_size)

    def forward(self, topk_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        ids = topk_ids
        E = self.num_experts
        T, K = ids.shape
        N = T * K
        S0 = ids.stride(0)
        S1 = ids.stride(1)
        dev = ids.device
        counts = torch.empty(E, dtype=torch.int32, device=dev)
        cumsum = torch.empty(E + 1, dtype=torch.int32, device=dev)
        out = torch.empty(N, dtype=torch.int32, device=dev)
        BLOCK_E = triton.next_power_of_2(E)
        BLOCK_N = 2048
        _count_kernel[(E,)](ids, counts, N, K=K, S0=S0, S1=S1, E=E,
                            BLOCK_N=BLOCK_N, num_warps=4)
        _cumsum_scatter_kernel[(E,)](ids, counts, cumsum, out, N, K=K,
                                     S0=S0, S1=S1, E=E, BLOCK_E=BLOCK_E,
                                     BLOCK_N=BLOCK_N, num_warps=4)
        total = int(cumsum[E].item())
        sorted_token_ids = out[:total]
        return {'sorted_token_ids': sorted_token_ids,
                'expert_token_counts': counts,
                'cumsum': cumsum}
