import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dequant_gemm_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr,
    T, O, K,
    stride_xt, stride_xk,
    stride_wo, stride_wk,
    stride_so, stride_sk,
    stride_yt, stride_yo,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(T, BLOCK_M)
    num_pid_n = tl.cdiv(O, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < T
    mask_n = offs_n < O

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        k_idx = k_start + offs_k
        x_ptrs = x_ptr + offs_m[:, None] * stride_xt + k_idx[None, :] * stride_xk
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)

        w_ptrs = w_ptr + offs_n[:, None] * stride_wo + k_idx[None, :] * stride_wk
        w_u = tl.load(w_ptrs, mask=mask_n[:, None], other=0)

        wi = w_u.to(tl.int32)
        sign = (wi >> 7) & 1
        exp = (wi >> 3) & 0xF
        man = wi & 0x7
        sign_bit = sign << 31
        exp_bits = (exp + 120) << 23
        man_bits = man << 20
        bits = sign_bit | exp_bits | man_bits
        bits = tl.where((exp == 15) & (man == 7), 0x7FC00000, bits)
        w_norm = bits.to(tl.float32, bitcast=True)
        w_sub = man.to(tl.float32) * 0.001953125
        w_sub = tl.where(sign != 0, -w_sub, w_sub)
        w_f32 = tl.where(exp == 0, w_sub, w_norm)

        s_vals = tl.load(
            s_ptr + (offs_n // 128) * stride_so + (k_start // 128) * stride_sk,
            mask=mask_n, other=0.0,
        )
        w_bf16 = (w_f32 * s_vals[:, None]).to(tl.bfloat16)
        acc += tl.dot(x_tile, tl.trans(w_bf16))

    y_ptrs = y_ptr + offs_m[:, None] * stride_yt + offs_n[None, :] * stride_yo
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
        t, k = x.shape
        o = w_u8.shape[0]
        y = torch.empty((t, o), dtype=torch.bfloat16, device=x.device)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        GROUP_M = 8
        grid = (triton.cdiv(t, BLOCK_M) * triton.cdiv(o, BLOCK_N),)
        _dequant_gemm_kernel[grid](
            x, w_u8, w_scale, y,
            t, o, k,
            x.stride(0), x.stride(1),
            w_u8.stride(0), w_u8.stride(1),
            w_scale.stride(0), w_scale.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_M=GROUP_M,
            num_warps=4, num_stages=2,
        )
        return y
