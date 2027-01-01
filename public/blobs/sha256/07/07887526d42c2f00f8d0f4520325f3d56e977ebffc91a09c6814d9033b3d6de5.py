import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _moe_gate_up_kernel(
    x_ptr, w1_ptr, act_ptr, offsets_ptr, slot_token_ptr,
    T, H, I, E,
    s_xt, s_xh,
    s_w1e, s_w1n, s_w1k,
    s_ap, s_an,
    MAX_BLOCKS,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid // MAX_BLOCKS
    blk = pid % MAX_BLOCKS
    start = tl.load(offsets_ptr + e)
    end = tl.load(offsets_ptr + e + 1)
    cnt = end - start
    if blk * BLOCK_M < cnt:
        rows = blk * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < cnt
        pos = start + rows
        tok = tl.load(slot_token_ptr + pos, mask=row_mask, other=0)
        n_off = tl.arange(0, BLOCK_N)
        w1_base = w1_ptr + e * s_w1e
        for n0 in range(0, tl.cdiv(I, BLOCK_N)):
            cols = n0 * BLOCK_N + n_off
            col_mask = cols < I
            acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, tl.cdiv(H, BLOCK_K)):
                kk = k0 * BLOCK_K + tl.arange(0, BLOCK_K)
                kmask = kk < H
                a = tl.load(x_ptr + tok[:, None] * s_xt + kk[None, :] * s_xh,
                            mask=row_mask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
                wg = tl.load(w1_base + cols[None, :] * s_w1n + kk[:, None] * s_w1k,
                             mask=col_mask[None, :] & kmask[:, None], other=0.0).to(tl.float32)
                wu = tl.load(w1_base + (cols + I)[None, :] * s_w1n + kk[:, None] * s_w1k,
                             mask=col_mask[None, :] & kmask[:, None], other=0.0).to(tl.float32)
                acc_g = tl.dot(a, wg, acc_g, input_precision="ieee")
                acc_u = tl.dot(a, wu, acc_u, input_precision="ieee")
            act = acc_g * tl.sigmoid(acc_g) * acc_u
            tl.store(act_ptr + pos[:, None] * s_ap + cols[None, :] * s_an,
                     act, mask=row_mask[:, None] & col_mask[None, :])


@triton.jit
def _moe_down_kernel(
    act_ptr, w2_ptr, out_ptr, offsets_ptr, slot_token_ptr, slot_w_ptr,
    H, I,
    s_ap, s_an,
    s_w2e, s_w2h, s_w2i,
    s_ot, s_oh,
    MAX_BLOCKS,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid // MAX_BLOCKS
    blk = pid % MAX_BLOCKS
    start = tl.load(offsets_ptr + e)
    end = tl.load(offsets_ptr + e + 1)
    cnt = end - start
    if blk * BLOCK_M < cnt:
        rows = blk * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < cnt
        pos = start + rows
        tok = tl.load(slot_token_ptr + pos, mask=row_mask, other=0)
        w = tl.load(slot_w_ptr + pos, mask=row_mask, other=0.0)
        n_off = tl.arange(0, BLOCK_N)
        w2_base = w2_ptr + e * s_w2e
        for h0 in range(0, tl.cdiv(H, BLOCK_N)):
            cols = h0 * BLOCK_N + n_off
            col_mask = cols < H
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, tl.cdiv(I, BLOCK_K)):
                kk = k0 * BLOCK_K + tl.arange(0, BLOCK_K)
                kmask = kk < I
                a = tl.load(act_ptr + pos[:, None] * s_ap + kk[None, :] * s_an,
                            mask=row_mask[:, None] & kmask[None, :], other=0.0)
                b = tl.load(w2_base + kk[:, None] * s_w2i + cols[None, :] * s_w2h,
                            mask=kmask[:, None] & col_mask[None, :], other=0.0).to(tl.float32)
                acc = tl.dot(a, b, acc, input_precision="ieee")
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
        counts = torch.bincount(flat_ids.to(torch.int64), minlength=E).to(torch.int32)
        offsets = torch.cat([torch.zeros(1, device=dev, dtype=torch.int32),
                             torch.cumsum(counts, 0, dtype=torch.int32)])
        slot_token = torch.div(order, K, rounding_mode="floor").to(torch.int32).contiguous()
        slot_w = flat_w[order].contiguous()
        total = T * K
        BLOCK_M = 64
        max_blocks = triton.cdiv(total, BLOCK_M)
        grid = (E * max_blocks,)
        act = torch.empty((total, I), device=dev, dtype=torch.float32)
        _moe_gate_up_kernel[grid](
            hidden_states, w1, act, offsets, slot_token,
            T, H, I, E,
            hidden_states.stride(0), hidden_states.stride(1),
            w1.stride(0), w1.stride(1), w1.stride(2),
            act.stride(0), act.stride(1),
            max_blocks,
            BLOCK_M=BLOCK_M, BLOCK_N=64, BLOCK_K=32,
            num_warps=4, num_stages=2,
        )
        out = torch.zeros((T, H), device=dev, dtype=torch.float32)
        _moe_down_kernel[grid](
            act, w2, out, offsets, slot_token, slot_w,
            H, I,
            act.stride(0), act.stride(1),
            w2.stride(0), w2.stride(1), w2.stride(2),
            out.stride(0), out.stride(1),
            max_blocks,
            BLOCK_M=BLOCK_M, BLOCK_N=64, BLOCK_K=32,
            num_warps=4, num_stages=2,
        )
        return out
