import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fp8_block_gemm_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_sn, stride_sk,
    stride_ym, stride_yn,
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

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    s_row = s_ptr + (offs_n // 128) * stride_sn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
        w = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first")
        s = tl.load(s_row + (k0 // 128) * stride_sk, mask=mask_n, other=0.0)
        wb = w.to(tl.float32) * s[:, None]
        acc = tl.dot(x, tl.trans(wb.to(tl.bfloat16)), acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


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
        w = w_u8.view(torch.float8_e4m3fn)
        y = torch.empty((t, o), device=x.device, dtype=torch.bfloat16)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        GROUP_M = 16
        grid = (triton.cdiv(t, BLOCK_M) * triton.cdiv(o, BLOCK_N),)
        _fp8_block_gemm_kernel[grid](
            x, w, w_scale, y,
            t, o, k,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            w_scale.stride(0), w_scale.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            GROUP_M=GROUP_M,
            num_warps=4, num_stages=3,
            waves_per_eu=2, matrix_instr_nonkdim=16,
        )
        return y
