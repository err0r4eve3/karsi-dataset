import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unpack_e4m3fn_bf16_16bit(u8):
    u16 = u8.to(tl.uint16)
    sign16 = (u16 & 0x80) << 8
    raw = (sign16 | (((u16 & 0x7F) << 4) + 0x3C00)).to(tl.bfloat16, bitcast=True)
    sub_bias = (sign16 | 0x3C00).to(tl.bfloat16, bitcast=True)
    diff = raw - sub_bias
    return tl.where((u16 & 0x78) == 0, diff + diff, raw)


@triton.jit
def _block_scaled_mm_v1_coalesced_kernel(
    a_u8_ptr,
    b_u8_ptr,
    as_ptr,
    bs_ptr,
    out_ptr,
    M,
    N,
    num_k_groups,
    sa_m,
    sa_k,
    sb_n,
    sb_k,
    sas_m,
    sas_k,
    sbs_n,
    sbs_k,
    so_m,
    so_n,
    GROUP_N: tl.constexpr,
    GROUP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SCALAR_B_SCALE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_K)
    SUB_STEPS: tl.constexpr = GROUP_K // BLOCK_K
    n_grp_scalar = (pid_n * BLOCK_N) // GROUP_N
    n_grp_vec = offs_n // GROUP_N

    for kb in range(0, num_k_groups):
        sub_acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        k_grp_base = kb * GROUP_K
        for s in range(0, SUB_STEPS):
            k_cols = k_grp_base + s * BLOCK_K + offs_k
            a_u8 = tl.load(a_u8_ptr + offs_m[:, None] * sa_m + k_cols[None, :] * sa_k, mask=m_mask[:, None], other=0)
            b_u8 = tl.load(b_u8_ptr + offs_n[:, None] * sb_n + k_cols[None, :] * sb_k, mask=n_mask[:, None], other=0)
            a_bf = _unpack_e4m3fn_bf16_16bit(a_u8)
            b_bf = _unpack_e4m3fn_bf16_16bit(b_u8)
            sub_acc = tl.dot(a_bf, tl.trans(b_bf), sub_acc)

        a_sc = tl.load(as_ptr + offs_m * sas_m + kb * sas_k, mask=m_mask, other=0.0)
        if SCALAR_B_SCALE:
            b_sc = tl.load(bs_ptr + n_grp_scalar * sbs_n + kb * sbs_k)
            acc += sub_acc * (a_sc[:, None] * b_sc)
        else:
            b_sc_v = tl.load(bs_ptr + n_grp_vec * sbs_n + kb * sbs_k, mask=n_mask, other=0.0)
            acc += sub_acc * (a_sc[:, None] * b_sc_v[None, :])

    tl.store(out_ptr + offs_m[:, None] * so_m + offs_n[None, :] * so_n, acc, mask=m_mask[:, None] & n_mask[None, :])


class Model(nn.Module):
    def __init__(self, group_n: int, group_k: int) -> None:
        super().__init__()
        self.group_n = int(group_n)
        self.group_k = int(group_k)

    def forward(
        self, a: torch.Tensor, b: torch.Tensor, a_scales: torch.Tensor, b_scales: torch.Tensor
    ) -> torch.Tensor:
        m, k = a.shape
        n = b.shape[0]
        out = torch.empty((m, n), dtype=torch.float32, device=a.device)
        if m == 0 or n == 0:
            return out

        a_u8 = a.view(torch.uint8)
        b_u8 = b.view(torch.uint8)
        bm, bn, warps = 64, 64, 4
        bk = 64 if self.group_k >= 64 else self.group_k
        scalar_bs = (self.group_n % bn == 0)
        grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn),)
        _block_scaled_mm_v1_coalesced_kernel[grid](
            a_u8,
            b_u8,
            a_scales,
            b_scales,
            out,
            m,
            n,
            k // self.group_k,
            a_u8.stride(0),
            a_u8.stride(1),
            b_u8.stride(0),
            b_u8.stride(1),
            a_scales.stride(0),
            a_scales.stride(1),
            b_scales.stride(0),
            b_scales.stride(1),
            out.stride(0),
            out.stride(1),
            GROUP_N=self.group_n,
            GROUP_K=self.group_k,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=8,
            SCALAR_B_SCALE=scalar_bs,
            num_warps=warps,
            num_stages=3,
        )
        return out
