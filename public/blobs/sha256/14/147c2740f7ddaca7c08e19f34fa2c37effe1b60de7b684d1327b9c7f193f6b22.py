import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dequant_t_kernel(
    w_ptr, s_ptr, out_ptr,
    O, K,
    stride_sn, stride_sk,
    BLOCK_O: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_o = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_o = offs_o < O
    s = tl.load(s_ptr + (pid_o * BLOCK_O // 128) * stride_sn + (pid_k * BLOCK_K // 128) * stride_sk)
    w = tl.load(w_ptr + offs_o[:, None] * K + offs_k[None, :], mask=mask_o[:, None], other=0.0)
    wb = (w.to(tl.float32) * s).to(tl.bfloat16)
    tl.store(out_ptr + offs_k[:, None] * O + offs_o[None, :], tl.trans(wb), mask=mask_o[None, :])


@triton.jit
def _gemm_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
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
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
        b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


class Model(nn.Module):
    """GLM-5.3 Prefill Dense 128x128 Block-Scale FP8 (E4M3FN stored as uint8) x BF16 Linear Projection.

    Computes Y = X @ dequant(W_u8, W_scale)^T in BF16, where:
      - x: bfloat16[T, K]
      - w_u8: uint8[O, K] (IEEE/OCP float8_e4m3fn bit pattern; K is divisible by 128; O may have a 64-row tail e.g. O=2624)
      - w_scale: float32[ceil(O / 128), K // 128] (128x128 block scale_inv)
    """
    def __init__(self, out_features: int, in_features: int) -> None:
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features

    def forward(self, x: torch.Tensor, w_u8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
        o, k = w_u8.shape
        t = x.shape[0]
        w_fp8 = w_u8.view(torch.float8_e4m3fn)
        wt = torch.empty((k, o), device=x.device, dtype=torch.bfloat16)
        grid_q = (triton.cdiv(o, 64), k // 128)
        _dequant_t_kernel[grid_q](
            w_fp8, w_scale, wt, o, k,
            w_scale.stride(0), w_scale.stride(1),
            BLOCK_O=64, BLOCK_K=128,
            num_warps=4,
        )
        y = torch.empty((t, o), device=x.device, dtype=torch.bfloat16)
        if triton.cdiv(t, 128) * triton.cdiv(o, 128) >= 192:
            BM, BN, BK, GM = 128, 128, 32, 8
            nw, ns = 8, 3
        else:
            BM, BN, BK, GM = 64, 64, 64, 16
            nw, ns = 4, 3
        grid = (triton.cdiv(t, BM) * triton.cdiv(o, BN),)
        _gemm_kernel[grid](
            x, wt, y, t, o, k,
            x.stride(0), x.stride(1),
            wt.stride(0), wt.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_M=GM,
            num_warps=nw, num_stages=ns,
        )
        return y
