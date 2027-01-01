import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _moe_gate_up_kernel(
    x_ptr, w1_ptr, y_hi_ptr, y_lo_ptr,
    sorted_token_ptr, seg_count_ptr, seg_offset_ptr,
    s_x_m, s_x_k, s_w1_e, s_w1_n, s_w1_k,
    H: tl.constexpr, I: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    EVEN_KN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_e = tl.program_id(2)
    seg_start = tl.load(seg_offset_ptr + pid_e)
    seg_end = seg_start + tl.load(seg_count_ptr + pid_e)
    row_start = seg_start + pid_m * BLOCK_M
    if row_start >= seg_end:
        return
    offs_m = tl.arange(0, BLOCK_M)
    rows = row_start + offs_m
    rmask = rows < seg_end
    tokens = tl.load(sorted_token_ptr + rows, mask=rmask, other=0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = offs_n < I
    offs_k = tl.arange(0, BLOCK_K)
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    w1_e = w1_ptr + pid_e * s_w1_e
    for k0 in range(0, H, BLOCK_K):
        kk = k0 + offs_k
        if EVEN_KN:
            a = tl.load(x_ptr + tokens[:, None] * s_x_m + kk[None, :] * s_x_k,
                        mask=rmask[:, None], other=0.0)
            b_g = tl.load(w1_e + offs_n[None, :] * s_w1_n + kk[:, None] * s_w1_k)
            b_u = tl.load(w1_e + (offs_n[None, :] + I) * s_w1_n + kk[:, None] * s_w1_k)
        else:
            kmask = kk < H
            amask = rmask[:, None] & kmask[None, :]
            bmask = kmask[:, None] & nmask[None, :]
            a = tl.load(x_ptr + tokens[:, None] * s_x_m + kk[None, :] * s_x_k,
                        mask=amask, other=0.0)
            b_g = tl.load(w1_e + offs_n[None, :] * s_w1_n + kk[:, None] * s_w1_k,
                          mask=bmask, other=0.0)
            b_u = tl.load(w1_e + (offs_n[None, :] + I) * s_w1_n + kk[:, None] * s_w1_k,
                          mask=bmask, other=0.0)
        acc_g = tl.dot(a, b_g, acc_g)
        acc_u = tl.dot(a, b_u, acc_u)
    act = acc_g * tl.sigmoid(acc_g) * acc_u
    act_hi = act.to(tl.bfloat16)
    act_lo = (act - act_hi.to(tl.float32)).to(tl.bfloat16)
    if EVEN_KN:
        stmask = rmask[:, None]
    else:
        stmask = rmask[:, None] & nmask[None, :]
    tl.store(y_hi_ptr + rows[:, None] * I + offs_n[None, :], act_hi, mask=stmask)
    tl.store(y_lo_ptr + rows[:, None] * I + offs_n[None, :], act_lo, mask=stmask)


@triton.jit
def _moe_down_kernel(
    y_hi_ptr, y_lo_ptr, w2_ptr, out_ptr, pw_ptr,
    sorted_token_ptr, seg_count_ptr, seg_offset_ptr,
    s_w2_e, s_w2_i, s_w2_h, s_out_m,
    I: tl.constexpr, H: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    EVEN_KN: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_e = tl.program_id(2)
    seg_start = tl.load(seg_offset_ptr + pid_e)
    seg_end = seg_start + tl.load(seg_count_ptr + pid_e)
    row_start = seg_start + pid_m * BLOCK_M
    if row_start >= seg_end:
        return
    offs_m = tl.arange(0, BLOCK_M)
    rows = row_start + offs_m
    rmask = rows < seg_end
    tokens = tl.load(sorted_token_ptr + rows, mask=rmask, other=0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = offs_n < H
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    w2_e = w2_ptr + pid_e * s_w2_e
    for k0 in range(0, I, BLOCK_K):
        kk = k0 + offs_k
        if EVEN_KN:
            a_hi = tl.load(y_hi_ptr + rows[:, None] * I + kk[None, :], mask=rmask[:, None], other=0.0)
            a_lo = tl.load(y_lo_ptr + rows[:, None] * I + kk[None, :], mask=rmask[:, None], other=0.0)
            b = tl.load(w2_e + kk[:, None] * s_w2_i + offs_n[None, :] * s_w2_h)
        else:
            kmask = kk < I
            amask = rmask[:, None] & kmask[None, :]
            a_hi = tl.load(y_hi_ptr + rows[:, None] * I + kk[None, :], mask=amask, other=0.0)
            a_lo = tl.load(y_lo_ptr + rows[:, None] * I + kk[None, :], mask=amask, other=0.0)
            b = tl.load(w2_e + kk[:, None] * s_w2_i + offs_n[None, :] * s_w2_h,
                        mask=kmask[:, None] & nmask[None, :], other=0.0)
        acc = tl.dot(a_hi, b, acc)
        acc = tl.dot(a_lo, b, acc)
    w = tl.load(pw_ptr + rows, mask=rmask, other=0.0)
    val = acc * w[:, None]
    if EVEN_KN:
        omask = rmask[:, None]
    else:
        omask = rmask[:, None] & nmask[None, :]
    tl.atomic_add(out_ptr + tokens[:, None] * s_out_m + offs_n[None, :], val,
                  mask=omask)


class Model(nn.Module):

    def __init__(self, num_experts: int, intermediate_size: int, top_k: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.intermediate_size = intermediate_size
        self.top_k = top_k

    def forward(self, hidden_states: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        token_count = hidden_states.shape[0]
        hidden_size = hidden_states.shape[1]
        num_experts = w1.shape[0]
        inter_size = w2.shape[2]
        top_k = topk_ids.shape[1]
        pair_count = token_count * top_k
        device = hidden_states.device

        flat_ids = topk_ids.reshape(-1).to(torch.int64)
        invalid = (flat_ids < 0) | (flat_ids >= num_experts)
        safe_ids = torch.where(invalid, num_experts, flat_ids)
        sorted_experts, sorted_pair = torch.sort(safe_ids)
        sorted_token = (sorted_pair // top_k).to(torch.int32)
        counts_all = torch.bincount(sorted_experts, minlength=num_experts + 1)
        seg_counts = counts_all[:num_experts].to(torch.int32)
        seg_offsets = (torch.cumsum(seg_counts, 0) - seg_counts).to(torch.int32)
        max_count = int(seg_counts.max().item())
        pair_weights = topk_weights.reshape(-1)[sorted_pair].contiguous()

        y_hi = torch.empty((pair_count, inter_size), device=device, dtype=torch.bfloat16)
        y_lo = torch.empty((pair_count, inter_size), device=device, dtype=torch.bfloat16)
        out = torch.zeros((token_count, hidden_size), device=device, dtype=torch.float32)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K_G1 = 32
        BLOCK_K_G2 = 32
        blocks_m = max((max_count + BLOCK_M - 1) // BLOCK_M, 1)

        grid1 = (blocks_m, triton.cdiv(inter_size, BLOCK_N), num_experts)
        _moe_gate_up_kernel[grid1](
            hidden_states, w1, y_hi, y_lo,
            sorted_token, seg_counts, seg_offsets,
            hidden_states.stride(0), hidden_states.stride(1),
            w1.stride(0), w1.stride(1), w1.stride(2),
            H=hidden_size, I=inter_size,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K_G1,
            EVEN_KN=(hidden_size % BLOCK_K_G1 == 0) and (inter_size % BLOCK_N == 0),
            num_warps=8, num_stages=2,
        )

        grid2 = (triton.cdiv(hidden_size, BLOCK_N), blocks_m, num_experts)
        _moe_down_kernel[grid2](
            y_hi, y_lo, w2, out, pair_weights,
            sorted_token, seg_counts, seg_offsets,
            w2.stride(0), w2.stride(2), w2.stride(1), out.stride(0),
            I=inter_size, H=hidden_size,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K_G2,
            EVEN_KN=(inter_size % BLOCK_K_G2 == 0) and (hidden_size % BLOCK_N == 0),
            num_warps=8, num_stages=2,
        )
        return out
