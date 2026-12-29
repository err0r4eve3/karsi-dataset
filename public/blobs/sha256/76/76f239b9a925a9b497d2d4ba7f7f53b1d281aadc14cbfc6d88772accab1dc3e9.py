import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unpack_e4m3fn_bf16_elem_kernel(u8_ptr, bf16_ptr, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elems
    u16 = tl.load(u8_ptr + offs, mask=m, other=0).to(tl.uint16)
    sign16 = (u16 & 0x80) << 8
    raw = (sign16 | (((u16 & 0x7F) << 4) + 0x3C00)).to(tl.bfloat16, bitcast=True)
    sub_bias = (sign16 | 0x3C00).to(tl.bfloat16, bitcast=True)
    diff = raw - sub_bias
    bf = tl.where((u16 & 0x78) == 0, diff + diff, raw)
    tl.store(bf16_ptr + offs, bf, mask=m)


@triton.jit
def _block_scaled_mm_bf16_cpasync_kernel(
    a_ptr,
    b_ptr,
    as_ptr,
    bs_ptr,
    out_ptr,
    M,
    N,
    num_k_groups,
    sa_m,
    sb_n,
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
    offs_k = tl.arange(0, GROUP_K)
    n_grp_scalar = (pid_n * BLOCK_N) // GROUP_N
    n_grp_vec = offs_n // GROUP_N

    a_ptrs = a_ptr + offs_m[:, None] * sa_m + offs_k[None, :]
    b_ptrs = b_ptr + offs_n[:, None] * sb_n + offs_k[None, :]

    for kb in range(0, num_k_groups):
        a_bf = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b_bf = tl.load(b_ptrs, mask=n_mask[:, None], other=0.0)
        sub = tl.dot(a_bf, tl.trans(b_bf))
        a_sc = tl.load(as_ptr + offs_m * sas_m + kb * sas_k, mask=m_mask, other=0.0)
        if SCALAR_B_SCALE:
            b_sc = tl.load(bs_ptr + n_grp_scalar * sbs_n + kb * sbs_k)
            acc += sub * (a_sc[:, None] * b_sc)
        else:
            b_sc_v = tl.load(bs_ptr + n_grp_vec * sbs_n + kb * sbs_k, mask=n_mask, other=0.0)
            acc += sub * (a_sc[:, None] * b_sc_v[None, :])
        a_ptrs += GROUP_K
        b_ptrs += GROUP_K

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

        a_u8 = a.contiguous().view(torch.uint8)
        b_u8 = b.contiguous().view(torch.uint8)
        a_bf = torch.empty((m, k), dtype=torch.bfloat16, device=a.device)
        b_bf = torch.empty((n, k), dtype=torch.bfloat16, device=b.device)

        _unpack_e4m3fn_bf16_elem_kernel[(triton.cdiv(m * k, 1024),)](a_u8, a_bf, m * k, BLOCK=1024, num_warps=4)
        _unpack_e4m3fn_bf16_elem_kernel[(triton.cdiv(n * k, 1024),)](b_u8, b_bf, n * k, BLOCK=1024, num_warps=4)

        bm, bn, warps, stages = 64, 64, 4, 3
        scalar_bs = (self.group_n % bn == 0)
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _block_scaled_mm_bf16_cpasync_kernel[grid](
            a_bf,
            b_bf,
            a_scales,
            b_scales,
            out,
            m,
            n,
            k // self.group_k,
            a_bf.stride(0),
            b_bf.stride(0),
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
            GROUP_M=8,
            SCALAR_B_SCALE=scalar_bs,
            num_warps=warps,
            num_stages=stages,
        )
        return out
