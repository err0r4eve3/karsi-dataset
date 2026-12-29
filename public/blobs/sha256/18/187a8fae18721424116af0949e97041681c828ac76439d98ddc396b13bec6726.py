import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(ids_ptr, counts_ptr, cumsum_ptr, out_ptr,
                  N, S0, S1, K: tl.constexpr,
                  E: tl.constexpr, BLOCK_N: tl.constexpr,
                  ALIGNED: tl.constexpr):
    e = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    lane = (offs // K) * S0 + (offs % K) * S1
    start = tl.zeros((), dtype=tl.int32)
    cnt = tl.zeros((), dtype=tl.int32)
    for blk in range(0, N, BLOCK_N):
        i = blk + offs
        m = i < N
        if ALIGNED:
            addr = (blk // K) * S0 + lane
        else:
            addr = (i // K) * S0 + (i % K) * S1
        v = tl.load(ids_ptr + addr, mask=m, other=-1)
        valid = (v >= 0) & (v < E) & m
        cnt += tl.sum(((v == e) & m).to(tl.int32))
        start += tl.sum((valid & (v < e)).to(tl.int32))
    tl.store(counts_ptr + e, cnt)
    tl.store(cumsum_ptr + e, start)
    one = tl.arange(0, 1)
    tl.store(cumsum_ptr + E + one, (start + cnt) + one,
             mask=(e == E - 1) & (one >= 0))
    run = tl.zeros((), dtype=tl.int32)
    for blk in range(0, N, BLOCK_N):
        i = blk + offs
        m = i < N
        if ALIGNED:
            addr = (blk // K) * S0 + lane
        else:
            addr = (i // K) * S0 + (i % K) * S1
        v = tl.load(ids_ptr + addr, mask=m, other=-1)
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
        BLOCK_N = 512
        ALIGNED = (BLOCK_N % K == 0)
        _fused_kernel[(E,)](ids, counts, cumsum, out, N, S0, S1,
                            K=K, E=E, BLOCK_N=BLOCK_N, ALIGNED=ALIGNED,
                            num_warps=1)
        total = int(cumsum[E].item())
        sorted_token_ids = out[:total]
        return {'sorted_token_ids': sorted_token_ids,
                'expert_token_counts': counts,
                'cumsum': cumsum}
