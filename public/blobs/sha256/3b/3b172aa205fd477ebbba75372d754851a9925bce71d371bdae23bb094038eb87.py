import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _e4m3fn_u8_to_bf16(w_u8):
    u16 = w_u8.to(tl.uint16)
    sign = (u16 & tl.full((), 0x80, dtype=tl.uint16)) << 8
    mag = u16 & tl.full((), 0x7F, dtype=tl.uint16)
    shifted = mag << 4
    is_sub = mag < tl.full((), 8, dtype=tl.uint16)
    bias_norm = tl.full((), 0x3C00, dtype=tl.uint16)
    bias_sub = tl.full((), 0x3C80, dtype=tl.uint16)
    norm_u16 = shifted + bias_norm
    sub_bf16 = (shifted | bias_sub).to(tl.bfloat16, bitcast=True) - bias_sub.to(
        tl.bfloat16, bitcast=True
    )
    sub_u16 = sub_bf16.to(tl.uint16, bitcast=True)
    return (sign | tl.where(is_sub, sub_u16, norm_u16)).to(tl.bfloat16, bitcast=True)


@triton.jit
def _fp8_block_gemm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_sk,
    stride_ym,
    stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    offs_m_i64 = offs_m.to(tl.int64)
    offs_n_i64 = offs_n.to(tl.int64)

    x_ptrs = x_ptr + offs_m_i64[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n_i64[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    num_k_blocks = K // 128
    s_row_ptr = s_ptr + pid_n * stride_sn

    if not EVEN_M:
        m_mask = offs_m[:, None] < M
    if not EVEN_N:
        n_mask = offs_n[:, None] < N

    for k_blk in range(0, num_k_blocks):
        sub_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in tl.static_range(0, 128, BLOCK_K):
            if EVEN_M:
                x = tl.load(x_ptrs)
            else:
                x = tl.load(x_ptrs, mask=m_mask, other=0.0)
            if EVEN_N:
                w_u8 = tl.load(w_ptrs)
            else:
                w_u8 = tl.load(w_ptrs, mask=n_mask, other=0)
            w_bf16 = _e4m3fn_u8_to_bf16(w_u8)
            sub_acc = tl.dot(x, tl.trans(w_bf16), sub_acc)
            x_ptrs += BLOCK_K * stride_xk
            w_ptrs += BLOCK_K * stride_wk
        s = tl.load(s_row_ptr + k_blk * stride_sk)
        acc += sub_acc * s

    y = acc.to(tl.bfloat16)
    y_ptrs = y_ptr + offs_m_i64[:, None] * stride_ym + offs_n_i64[None, :] * stride_yn
    if EVEN_M and EVEN_N:
        tl.store(y_ptrs, y)
    else:
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(y_ptrs, y, mask=mask)


class Model(nn.Module):
    def __init__(self, out_features: int, in_features: int) -> None:
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features

    def forward(self, x: torch.Tensor, w_u8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        N, _ = w_u8.shape
        y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)

        if M >= 2048 or K <= 1024:
            BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 64
            num_warps, num_stages = 8, 2
        else:
            BLOCK_M, BLOCK_N, BLOCK_K = 64, 128, 32
            num_warps, num_stages = 8, 2

        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _fp8_block_gemm_kernel[grid](
            x,
            w_u8,
            w_scale,
            y,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            w_u8.stride(0),
            w_u8.stride(1),
            w_scale.stride(0),
            w_scale.stride(1),
            y.stride(0),
            y.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            GROUP_SIZE_M=8,
            EVEN_M=(M % BLOCK_M == 0),
            EVEN_N=(N % BLOCK_N == 0),
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return y
