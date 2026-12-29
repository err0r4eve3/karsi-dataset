import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemv_sigmoid_mul_m1_fast_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    pm_ptr,
    out_ptr,
    N,
    K,
    sw_n,
    sw_k,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    k_base = tl.arange(0, BLOCK_K)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + k_base
        k_mask = offs_k < K
        xv = tl.load(x_ptr + offs_k, mask=k_mask, other=0.0).to(tl.float32)
        wv = tl.load(
            w_ptr + offs_n[:, None] * sw_n + offs_k[None, :] * sw_k,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)

    bv = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    gate_fp32 = (acc + bv).to(x_ptr.dtype.element_ty).to(tl.float32)
    pmv = tl.load(pm_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    res = tl.sigmoid(gate_fp32) * pmv
    tl.store(out_ptr + offs_n, res.to(out_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _small_m_splitk_s1_kernel(
    a_ptr,
    b_ptr,
    part_ptr,
    M,
    N,
    K,
    sa_m,
    sa_k,
    sb_n,
    sb_k,
    sp_s,
    sp_m,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_mn = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    total_ktiles = tl.cdiv(K, BLOCK_K)
    ktiles_per_split = tl.cdiv(total_ktiles, SPLIT_K)
    k_start = pid_s * ktiles_per_split * BLOCK_K
    k_end = tl.minimum(K, (pid_s + 1) * ktiles_per_split * BLOCK_K)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_K)
    for k0 in range(k_start, k_end, BLOCK_K):
        k_valid = (k0 + offs_k) < k_end
        a_tile = tl.load(a_ptr + offs_m[:, None] * sa_m + (k0 + offs_k)[None, :] * sa_k, mask=m_mask[:, None] & k_valid[None, :], other=0.0)
        b_tile = tl.load(b_ptr + offs_n[None, :] * sb_n + (k0 + offs_k)[:, None] * sb_k, mask=n_mask[None, :] & k_valid[:, None], other=0.0)
        acc += tl.dot(a_tile, b_tile)

    tl.store(
        part_ptr + pid_s * sp_s + offs_m[:, None] * sp_m + offs_n[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _small_m_splitk_s2_epilogue_kernel(
    part_ptr,
    bias_ptr,
    pm_ptr,
    out_ptr,
    M,
    N,
    sp_s,
    sp_m,
    spm_m,
    spm_n,
    so_m,
    so_n,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = (pid_m < M) & (offs_n < N)

    s_offs = tl.arange(0, SPLIT_K)
    vals = tl.load(part_ptr + s_offs[:, None] * sp_s + pid_m * sp_m + offs_n[None, :], mask=n_mask[None, :], other=0.0)
    acc = tl.sum(vals, axis=0)
    bv = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    gate_fp32 = (acc + bv).to(out_ptr.dtype.element_ty).to(tl.float32)
    pmv = tl.load(pm_ptr + pid_m * spm_m + offs_n * spm_n, mask=n_mask, other=0.0).to(tl.float32)
    res = tl.sigmoid(gate_fp32) * pmv
    tl.store(out_ptr + pid_m * so_m + offs_n * so_n, res.to(out_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _fused_linear_sigmoid_mul_tc_v2_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    pm_ptr,
    out_ptr,
    M,
    N,
    K,
    sa_m,
    sa_k,
    sb_n,
    sb_k,
    spm_m,
    spm_n,
    so_m,
    so_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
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
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None] * sa_m + offs_k[None, :] * sa_k
    b_ptrs = b_ptr + offs_n[None, :] * sb_n + offs_k[:, None] * sb_k

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_rem = K - k0
        a_tile = tl.load(a_ptrs, mask=m_mask[:, None] & (offs_k[None, :] < k_rem), other=0.0)
        b_tile = tl.load(b_ptrs, mask=n_mask[None, :] & (offs_k[:, None] < k_rem), other=0.0)
        acc += tl.dot(a_tile, b_tile)
        a_ptrs += BLOCK_K * sa_k
        b_ptrs += BLOCK_K * sb_k

    bias_v = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    gate_fp32 = (acc + bias_v[None, :].to(tl.float32)).to(a_ptr.dtype.element_ty).to(tl.float32)
    out_mask = m_mask[:, None] & n_mask[None, :]
    pm_v = tl.load(pm_ptr + offs_m[:, None] * spm_m + offs_n[None, :] * spm_n, mask=out_mask, other=0.0).to(tl.float32)
    out_v = (tl.sigmoid(gate_fp32) * pm_v).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * so_m + offs_n[None, :] * so_n, out_v, mask=out_mask)


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        post_mul_mat: torch.Tensor,
    ) -> torch.Tensor:
        M, K = hidden_states.shape
        N = weight.shape[0]
        out = torch.empty((M, N), dtype=post_mul_mat.dtype, device=hidden_states.device)
        if M == 0 or N == 0:
            return out

        if M == 1 and hidden_states.is_contiguous() and post_mul_mat.is_contiguous():
            bn = 16
            _gemv_sigmoid_mul_m1_fast_kernel[((N + bn - 1) // bn,)](
                hidden_states,
                weight,
                bias,
                post_mul_mat,
                out,
                N,
                K,
                weight.stride(0),
                weight.stride(1),
                BLOCK_N=bn,
                BLOCK_K=128,
                num_warps=4,
            )
            return out

        if M <= 32 and K >= 1024:
            split_k = 4
            bm, bn, bk = (16 if M <= 16 else 32), 64, 64
            part = torch.empty((split_k, M, N), dtype=torch.float32, device=hidden_states.device)
            num_mn = ((M + bm - 1) // bm) * ((N + bn - 1) // bn)
            _small_m_splitk_s1_kernel[(num_mn, split_k)](
                hidden_states,
                weight,
                part,
                M,
                N,
                K,
                hidden_states.stride(0),
                hidden_states.stride(1),
                weight.stride(0),
                weight.stride(1),
                part.stride(0),
                part.stride(1),
                SPLIT_K=split_k,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                num_warps=4,
                num_stages=2,
            )
            ebn = 512
            _small_m_splitk_s2_epilogue_kernel[(M, (N + ebn - 1) // ebn)](
                part,
                bias,
                post_mul_mat,
                out,
                M,
                N,
                part.stride(0),
                part.stride(1),
                post_mul_mat.stride(0),
                post_mul_mat.stride(1),
                out.stride(0),
                out.stride(1),
                SPLIT_K=split_k,
                BLOCK_N=ebn,
                num_warps=4,
            )
            return out

        if M <= 128:
            bm, bn, bk, warps, stages = 64, 128, 64, 4, 3
        else:
            bm, bn, bk, warps, stages = 128, 256, 32, 8, 3

        grid = (((M + bm - 1) // bm) * ((N + bn - 1) // bn),)
        _fused_linear_sigmoid_mul_tc_v2_kernel[grid](
            hidden_states,
            weight,
            bias,
            post_mul_mat,
            out,
            M,
            N,
            K,
            hidden_states.stride(0),
            hidden_states.stride(1),
            weight.stride(0),
            weight.stride(1),
            post_mul_mat.stride(0),
            post_mul_mat.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=8,
            num_warps=warps,
            num_stages=stages,
        )
        return out
