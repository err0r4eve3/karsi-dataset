import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fp8_e4m3fn_u8_to_bf16(u):
    # Pure uint16 bit-exact E4M3FN -> BF16 decode (covers normal and mag < 8 subnormal, zero f32).
    u16 = u.to(tl.uint16)
    sign = (u16 & 0x80) << 8
    mag = u16 & 0x7F
    c3c00 = tl.full((), 0x3C00, tl.uint16)
    c3b80 = tl.full((), 0x3B80, tl.uint16)
    c3b00 = tl.full((), 0x3B00, tl.uint16)
    c0 = tl.full((), 0, tl.uint16)
    norm_bits = ((mag << 4) + c3c00).to(tl.uint16)
    sub_bits = tl.where(
        mag >= 4,
        ((mag << 5) + c3b80).to(tl.uint16),
        tl.where(
            mag >= 2,
            ((mag << 6) + c3b00).to(tl.uint16),
            tl.where(mag == 1, c3b00, c0),
        ),
    )
    bits = (tl.where(mag >= 8, norm_bits, sub_bits) | sign).to(tl.uint16)
    return bits.to(tl.bfloat16, bitcast=True)


@triton.jit
def _glm53_fp8_gemm_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_wsn,
    stride_wsk,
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
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :].to(tl.int64) * stride_xk
    w_ptrs = w_ptr + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :].to(tl.int64) * stride_wk

    # BLOCK_N divides 128, so every row in this tile shares one w_scale row.
    s_row = (pid_n * BLOCK_N) // 128
    ws_row_ptr = ws_ptr + s_row.to(tl.int64) * stride_wsn

    mask_m = offs_m[:, None] < M
    mask_n = offs_n[:, None] < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k = tl.cdiv(K, BLOCK_K)
    for k_idx in range(0, num_k):
        k_start = k_idx * BLOCK_K
        if EVEN_M and EVEN_K:
            x = tl.load(x_ptrs)
        elif EVEN_K:
            x = tl.load(x_ptrs, mask=mask_m, other=0.0)
        else:
            k_mask = (k_start + offs_k[None, :]) < K
            x = tl.load(x_ptrs, mask=mask_m & k_mask, other=0.0)

        if EVEN_N and EVEN_K:
            w_u8 = tl.load(w_ptrs)
        elif EVEN_K:
            w_u8 = tl.load(w_ptrs, mask=mask_n, other=0)
        else:
            k_mask = (k_start + offs_k[None, :]) < K
            w_u8 = tl.load(w_ptrs, mask=mask_n & k_mask, other=0)

        s = tl.load(ws_row_ptr + (k_start // 128).to(tl.int64) * stride_wsk)
        x_s = (x.to(tl.float32) * s).to(tl.bfloat16)
        w_bf16 = _fp8_e4m3fn_u8_to_bf16(w_u8)

        acc = tl.dot(x_s, tl.trans(w_bf16), acc)

        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    y_ptrs = y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :].to(tl.int64) * stride_yn
    y = acc.to(tl.bfloat16)
    if EVEN_M and EVEN_N:
        tl.store(y_ptrs, y)
    else:
        tl.store(y_ptrs, y, mask=mask_m & (offs_n[None, :] < N))


class Model(nn.Module):
    def __init__(self, out_features: int, in_features: int) -> None:
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features

    def forward(self, x: torch.Tensor, w_u8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        N = w_u8.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        GROUP_SIZE_M = 8

        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _glm53_fp8_gemm_kernel[grid](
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
            GROUP_SIZE_M=GROUP_SIZE_M,
            EVEN_M=(M % BLOCK_M == 0),
            EVEN_N=(N % BLOCK_N == 0),
            EVEN_K=(K % BLOCK_K == 0),
            num_warps=4,
            num_stages=2,
        )
        return y
