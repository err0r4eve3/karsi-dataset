import torch
import torch.nn as nn
import triton
import triton.language as tl


def _dequant_e4m3_scaled(w_u8, scale):
    # Bit-exact OCP float8_e4m3fn -> fp32 decode, then scale in fp32 -> bf16.
    bits = w_u8.to(tl.int32)
    sign_bit = (bits & 0x80) << 24
    e = (bits >> 3) & 0xF
    m = bits & 0x7
    norm = (sign_bit | ((e + 120) << 23) | (m << 20)).to(tl.float32, bitcast=True)
    mf = m.to(tl.float32)
    sub = tl.where(sign_bit != 0, -mf, mf) * 0.001953125  # m * 2^-9
    nan_val = (sign_bit | 0x7FC00000).to(tl.float32, bitcast=True)
    val = tl.where(e == 0, sub, tl.where((e == 15) & (m == 7), nan_val, norm))
    return (val * scale).to(tl.bfloat16)


@triton.jit
def _fp8_block_matmul_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr,
    T, O, K,
    stride_xt, stride_xk,
    stride_wo, stride_wk,
    stride_sr, stride_sk,
    stride_yt, stride_yo,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = x_ptr + offs_m[:, None] * stride_xt + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wo

    m_mask = (offs_m[:, None] < T) & (offs_k[None, :] >= 0)
    w_mask = (offs_k[:, None] >= 0) & (offs_n[None, :] < O)

    scale_row = (pid_n * BLOCK_N) // 128

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=m_mask, other=0.0)
        w_u8 = tl.load(w_ptrs, mask=w_mask, other=0)
        s = tl.load(s_ptr + scale_row * stride_sr + (k0 // 128) * stride_sk)
        w = _dequant_e4m3_scaled(w_u8, s)
        acc = tl.dot(a, w, acc)
        a_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    c_ptrs = y_ptr + offs_m[:, None] * stride_yt + offs_n[None, :] * stride_yo
    c_mask = (offs_m[:, None] < T) & (offs_n[None, :] < O)
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=c_mask)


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
        y = torch.empty((t, o), dtype=torch.bfloat16, device=x.device)
        if t == 0:
            return y
        BLOCK_M = 128
        BLOCK_N = 128
        BLOCK_K = 32
        grid = (triton.cdiv(t, BLOCK_M), triton.cdiv(o, BLOCK_N))
        _fp8_block_matmul_kernel[grid](
            x, w_u8, w_scale, y,
            t, o, k,
            x.stride(0), x.stride(1),
            w_u8.stride(0), w_u8.stride(1),
            w_scale.stride(0), w_scale.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=8, num_stages=3,
        )
        return y
