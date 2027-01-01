import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _moe_gate_up_kernel(
    x_ptr, w1_ptr, act_ptr, offsets_ptr, block_offsets_ptr, block_ids_ptr, slot_token_ptr,
    H, I, E,
    s_xt, s_xh,
    s_w1e, s_w1n, s_w1k,
    s_ap, s_an,
    BF16: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    total_blocks = tl.load(block_offsets_ptr + E)
    if pid < total_blocks:
        e = tl.load(block_ids_ptr + pid)
        local_blk = pid - tl.load(block_offsets_ptr + e)
        start = tl.load(offsets_ptr + e)
        end = tl.load(offsets_ptr + e + 1)
        cnt = end - start
        rows = local_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < cnt
        pos = start + rows
        tok = tl.load(slot_token_ptr + pos, mask=row_mask, other=0)
        n_off = tl.arange(0, BLOCK_N)
        k_off = tl.arange(0, BLOCK_K)
        w1_base = w1_ptr + e * s_w1e
        for n0 in range(0, tl.cdiv(I, BLOCK_N)):
            cols = n0 * BLOCK_N + n_off
            col_mask = cols < I
            acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, tl.cdiv(H, BLOCK_K)):
                kk = k0 * BLOCK_K + k_off
                kmask = kk < H
                a = tl.load(x_ptr + tok[:, None] * s_xt + kk[None, :] * s_xh,
                            mask=row_mask[:, None] & kmask[None, :], other=0.0)
                wg = tl.load(w1_base + cols[None, :] * s_w1n + kk[:, None] * s_w1k,
                             mask=col_mask[None, :] & kmask[:, None], other=0.0)
                wu = tl.load(w1_base + (cols + I)[None, :] * s_w1n + kk[:, None] * s_w1k,
                             mask=col_mask[None, :] & kmask[:, None], other=0.0)
                if BF16:
                    ab = a.to(tl.bfloat16)
                    acc_g = tl.dot(ab, wg.to(tl.bfloat16), acc_g)
                    acc_u = tl.dot(ab, wu.to(tl.bfloat16), acc_u)
                else:
                    af = a.to(tl.float32)
                    acc_g = tl.dot(af, wg.to(tl.float32), acc_g, input_precision="ieee")
                    acc_u = tl.dot(af, wu.to(tl.float32), acc_u, input_precision="ieee")
            act = acc_g * tl.sigmoid(acc_g) * acc_u
            if BF16:
                tl.store(act_ptr + pos[:, None] * s_ap + cols[None, :] * s_an,
                         act.to(tl.float16), mask=row_mask[:, None] & col_mask[None, :])
            else:
                tl.store(act_ptr + pos[:, None] * s_ap + cols[None, :] * s_an,
                         act, mask=row_mask[:, None] & col_mask[None, :])


@triton.jit
def _moe_down_kernel(
    act_ptr, w2_ptr, out_ptr, offsets_ptr, block_offsets_ptr, block_ids_ptr, slot_token_ptr, slot_w_ptr,
    H, I, E, N_TILES,
    s_ap, s_an,
    s_w2e, s_w2h, s_w2i,
    s_ot, s_oh,
    BF16: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    total_blocks = tl.load(block_offsets_ptr + E)
    if pid < total_blocks * N_TILES:
        mb = pid // N_TILES
        nt = pid % N_TILES
        e = tl.load(block_ids_ptr + mb)
        local_blk = mb - tl.load(block_offsets_ptr + e)
        start = tl.load(offsets_ptr + e)
        end = tl.load(offsets_ptr + e + 1)
        cnt = end - start
        rows = local_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < cnt
        pos = start + rows
        tok = tl.load(slot_token_ptr + pos, mask=row_mask, other=0)
        w = tl.load(slot_w_ptr + pos, mask=row_mask, other=0.0)
        n_off = tl.arange(0, BLOCK_N)
        k_off = tl.arange(0, BLOCK_K)
        cols = nt * BLOCK_N + n_off
        col_mask = cols < H
        w2_base = w2_ptr + e * s_w2e
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, tl.cdiv(I, BLOCK_K)):
            kk = k0 * BLOCK_K + k_off
            kmask = kk < I
            a = tl.load(act_ptr + pos[:, None] * s_ap + kk[None, :] * s_an,
                        mask=row_mask[:, None] & kmask[None, :], other=0.0)
            b = tl.load(w2_base + kk[:, None] * s_w2i + cols[None, :] * s_w2h,
                        mask=kmask[:, None] & col_mask[None, :], other=0.0)
            if BF16:
                acc = tl.dot(a.to(tl.float16), b.to(tl.float16), acc)
            else:
                acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="ieee")
        acc = acc * w[:, None]
        tl.atomic_add(out_ptr + tok[:, None] * s_ot + cols[None, :] * s_oh,
                      acc, mask=row_mask[:, None] & col_mask[None, :])

class Model(nn.Module):

    def __init__(self, num_experts: int, intermediate_size: int, top_k: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.intermediate_size = intermediate_size
        self.top_k = top_k

    def forward(self, hidden_states: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        T, H = hidden_states.shape[0], hidden_states.shape[1]
        E = self.num_experts
        I = self.intermediate_size
        K = self.top_k
        dev = hidden_states.device
        flat_ids = topk_ids.reshape(-1).contiguous()
        flat_w = topk_weights.reshape(-1).to(torch.float32).contiguous()
        order = torch.argsort(flat_ids, stable=True)
        counts = torch.bincount(flat_ids.to(torch.int64), minlength=E)
        offsets = torch.cat([torch.zeros(1, device=dev, dtype=torch.int64),
                             torch.cumsum(counts, 0)]).to(torch.int32)
        BLOCK_M = 128
        blocks_per_e = (counts + (BLOCK_M - 1)) // BLOCK_M
        block_offsets = torch.cat([torch.zeros(1, device=dev, dtype=torch.int64),
                                   torch.cumsum(blocks_per_e, 0)]).to(torch.int32)
        total = T * K
        out = torch.zeros((T, H), device=dev, dtype=torch.float32)
        if total == 0:
            return out
        use_bf16 = (hidden_states.dtype == torch.bfloat16 and w1.dtype == torch.bfloat16
                    and w2.dtype == torch.bfloat16)
        act = torch.empty((total, I), device=dev,
                          dtype=(torch.float16 if use_bf16 else torch.float32))
        max_blocks = E * triton.cdiv(total, BLOCK_M)
        bound = (total + (BLOCK_M - 1) * E + BLOCK_M - 1) // BLOCK_M
        grid_n = min(max_blocks, bound)
        block_ids = (torch.searchsorted(
            block_offsets, torch.arange(grid_n, device=dev, dtype=torch.int32), right=True
        ) - 1).to(torch.int32).contiguous()
        slot_token = torch.div(order, K, rounding_mode="floor").to(torch.int32).contiguous()
        slot_w = flat_w[order].contiguous()
        _moe_gate_up_kernel[(grid_n,)](
            hidden_states, w1, act, offsets, block_offsets, block_ids, slot_token,
            H, I, E,
            hidden_states.stride(0), hidden_states.stride(1),
            w1.stride(0), w1.stride(1), w1.stride(2),
            act.stride(0), act.stride(1),
            BF16=use_bf16,
            BLOCK_M=BLOCK_M, BLOCK_N=64, BLOCK_K=32,
            num_warps=8, num_stages=2,
        )
        N_TILES = triton.cdiv(H, 128)
        _moe_down_kernel[(grid_n * N_TILES,)](
            act, w2, out, offsets, block_offsets, block_ids, slot_token, slot_w,
            H, I, E, N_TILES,
            act.stride(0), act.stride(1),
            w2.stride(0), w2.stride(1), w2.stride(2),
            out.stride(0), out.stride(1),
            BF16=use_bf16,
            BLOCK_M=BLOCK_M, BLOCK_N=128, BLOCK_K=32,
            num_warps=8, num_stages=2,
        )
        return out
