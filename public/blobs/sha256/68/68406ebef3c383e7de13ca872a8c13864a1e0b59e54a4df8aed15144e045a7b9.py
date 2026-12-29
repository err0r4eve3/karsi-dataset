import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dequant_e4m3fn_to_f32(u):
    u32 = u.to(tl.uint32)
    sign = (u32 & 0x80) << 24
    exp = (u32 >> 3) & 0xF
    mant = u32 & 0x7
    nbits = sign | ((exp + 120) << 23) | (mant << 20)
    nval = nbits.to(tl.float32, bitcast=True)
    sign_f = tl.where((u32 & 0x80) != 0, -1.0, 1.0)
    sval = mant.to(tl.float32) * (1.0 / 512.0) * sign_f
    return tl.where(exp == 0, sval, nval)


@triton.jit
def _fp8_block_dequant_matmul_kernel(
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
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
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

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    s_n = (pid_n * BLOCK_N) // 128

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_tiles = tl.cdiv(K, BLOCK_K)
    for kt in range(k_tiles):
        k_off = kt * BLOCK_K
        if EVEN_M and EVEN_K:
            x = tl.load(x_ptrs)
        else:
            x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & ((k_off + offs_k)[None, :] < K), other=0.0)
        if EVEN_N and EVEN_K:
            wu = tl.load(w_ptrs)
        else:
            wu = tl.load(w_ptrs, mask=(offs_n[:, None] < N) & ((k_off + offs_k)[None, :] < K), other=0)
        s = tl.load(s_ptr + s_n * stride_sn + (k_off // 128) * stride_sk)
        w_bf16 = (_dequant_e4m3fn_to_f32(wu) * s).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(w_bf16))
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    y = acc.to(tl.bfloat16)
    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    if EVEN_M and EVEN_N:
        tl.store(y_ptrs, y)
    else:
        tl.store(y_ptrs, y, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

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
        m = x.shape[0]
        y = torch.empty((m, o), device=x.device, dtype=torch.bfloat16)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        GROUP_M = 8
        grid = (triton.cdiv(m, BLOCK_M) * triton.cdiv(o, BLOCK_N),)
        _fp8_block_dequant_matmul_kernel[grid](
            x, w_u8, w_scale, y,
            m, o, k,
            x.stride(0), x.stride(1),
            w_u8.stride(0), w_u8.stride(1),
            w_scale.stride(0), w_scale.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            GROUP_M=GROUP_M,
            EVEN_M=(m % BLOCK_M == 0),
            EVEN_N=(o % BLOCK_N == 0),
            EVEN_K=(k % BLOCK_K == 0),
            num_warps=8, num_stages=2,
        )
        return y
