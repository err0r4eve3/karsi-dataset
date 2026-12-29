import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemv_sigmoid_mul_m1_kernel(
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
    pmv = tl.load(pm_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    res = tl.sigmoid(acc + bv) * pmv
    tl.store(out_ptr + offs_n, res.to(out_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _fused_linear_sigmoid_mul_tc_kernel(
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
    # Match reference.py: gate = F.linear(...) -> bf16, then sigmoid(gate.float()) * post_mul_mat.float()
    gate_bf16 = (acc + bias_v[None, :].to(tl.float32)).to(a_ptr.dtype.element_ty)
    gate_fp32 = gate_bf16.to(tl.float32)

    pm_ptrs = pm_ptr + offs_m[:, None] * spm_m + offs_n[None, :] * spm_n
    out_mask = m_mask[:, None] & n_mask[None, :]
    pm_v = tl.load(pm_ptrs, mask=out_mask, other=0.0).to(tl.float32)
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
            bn = 8
            _gemv_sigmoid_mul_m1_kernel[((N + bn - 1) // bn,)](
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
                BLOCK_K=256,
                num_warps=4,
            )
            return out

        if M <= 16:
            bm, bn, bk, warps, stages = 16, 64, 64, 4, 3
        elif M <= 128:
            bm, bn, bk, warps, stages = 64, 64, 64, 4, 3
        else:
            bm, bn, bk, warps, stages = 128, 128, 32, 8, 3

        grid = (((M + bm - 1) // bm) * ((N + bn - 1) // bn),)
        _fused_linear_sigmoid_mul_tc_kernel[grid](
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
