import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glm53_dequant_fp8_to_bf16_kernel(
    w_i8_ptr,
    s_ptr,
    w_bf16_ptr,
    N,
    K,
    sw_n,
    sw_k,
    ss_n,
    ss_k,
    so_n,
    so_k,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_k = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)

    w_i8 = tl.load(w_i8_ptr + offs_n[:, None] * sw_n + offs_k[None, :] * sw_k, mask=mask, other=0)
    MASK_I32: tl.constexpr = -2014314496  # 0x87F00000
    exp_bias_scale: tl.constexpr = 1.3292279957849159e36  # 2^120
    raw_f32 = ((w_i8.to(tl.int32) << 20) & MASK_I32).to(tl.float32, bitcast=True)

    s_row = (pid_n * BLOCK_N) // 128
    s_col = (pid_k * BLOCK_K) // 128
    sc = tl.load(s_ptr + s_row * ss_n + s_col * ss_k) * exp_bias_scale
    w_bf = (raw_f32 * sc).to(tl.bfloat16)
    tl.store(w_bf16_ptr + offs_n[:, None] * so_n + offs_k[None, :] * so_k, w_bf, mask=mask)


@triton.jit
def _glm53_bf16_tc_cpasync_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_ym,
    stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    m_load_mask = offs_m[:, None] < M
    n_load_mask = offs_n[:, None] < N

    for k0 in range(0, K, BLOCK_K):
        if EVEN_M and EVEN_K:
            a = tl.load(x_ptrs)
        else:
            k_mask = (k0 + offs_k)[None, :] < K
            a = tl.load(x_ptrs, mask=m_load_mask & k_mask, other=0.0)
        if EVEN_N and EVEN_K:
            b = tl.load(w_ptrs)
        else:
            k_mask = (k0 + offs_k)[None, :] < K
            b = tl.load(w_ptrs, mask=n_load_mask & k_mask, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    y = acc.to(tl.bfloat16)
    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    if EVEN_M and EVEN_N:
        tl.store(y_ptrs, y)
    else:
        store_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(y_ptrs, y, mask=store_mask)


class Model(nn.Module):
    def __init__(self, out_features: int, in_features: int) -> None:
        super().__init__()
        self.out_features = int(out_features)
        self.in_features = int(in_features)

    def forward(self, x: torch.Tensor, w_u8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        N, _ = w_u8.shape
        y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        if M == 0 or N == 0:
            return y

        w_i8 = w_u8.view(torch.int8)
        w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
        _glm53_dequant_fp8_to_bf16_kernel[(triton.cdiv(K, 128), triton.cdiv(N, 32))](
            w_i8,
            w_scale,
            w_bf16,
            N,
            K,
            w_i8.stride(0),
            w_i8.stride(1),
            w_scale.stride(0),
            w_scale.stride(1),
            w_bf16.stride(0),
            w_bf16.stride(1),
            BLOCK_N=32,
            BLOCK_K=128,
            num_warps=4,
        )

        if M >= 1024 and N >= 1024:
            bm, bn, bk, warps, stages = 128, 256, 64, 8, 3
        elif N >= 4096 and N % 256 == 0:
            bm, bn, bk, warps, stages = 128, 256, 64, 8, 3
        elif M <= 256:
            bm, bn, bk, warps, stages = 64, 128, 64, 4, 4
        else:
            bm, bn, bk, warps, stages = 128, 128, 64, 8, 4

        grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
        _glm53_bf16_tc_cpasync_kernel[grid](
            x,
            w_bf16,
            y,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            w_bf16.stride(0),
            w_bf16.stride(1),
            y.stride(0),
            y.stride(1),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_SIZE_M=8,
            EVEN_M=(M % bm == 0),
            EVEN_N=(N % bn == 0),
            EVEN_K=(K % bk == 0),
            num_warps=warps,
            num_stages=stages,
        )
        return y
