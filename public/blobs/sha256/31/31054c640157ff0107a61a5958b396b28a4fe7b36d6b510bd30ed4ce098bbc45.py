import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_add_rms_norm_single_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    stride_x_row,
    stride_r_row,
    stride_out_row,
    stride_res_row,
    H: tl.constexpr,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < H

    x = tl.load(x_ptr + row * stride_x_row + offs, mask=mask, other=0.0)
    r = tl.load(r_ptr + row * stride_r_row + offs, mask=mask, other=0.0)
    s = (x + r).to(res_out_ptr.dtype.element_ty)
    tl.store(res_out_ptr + row * stride_res_row + offs, s, mask=mask)

    s_f32 = s.to(tl.float32)
    var = tl.sum(s_f32 * s_f32, axis=0) * (1.0 / H)
    rstd = tl.rsqrt(var + eps)

    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (s_f32 * rstd * w).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out_row + offs, y, mask=mask)


@triton.jit
def _fused_add_rms_norm_loop_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    stride_x_row,
    stride_r_row,
    stride_out_row,
    stride_res_row,
    H,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * stride_x_row
    r_row = r_ptr + row * stride_r_row
    res_row = res_out_ptr + row * stride_res_row
    out_row = out_ptr + row * stride_out_row

    sum_sq = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for col in range(0, H, BLOCK_SIZE):
        offs = col + tl.arange(0, BLOCK_SIZE)
        mask = offs < H
        x = tl.load(x_row + offs, mask=mask, other=0.0)
        r = tl.load(r_row + offs, mask=mask, other=0.0)
        s = (x + r).to(res_out_ptr.dtype.element_ty)
        tl.store(res_row + offs, s, mask=mask)
        s_f32 = s.to(tl.float32)
        sum_sq += s_f32 * s_f32

    var = tl.sum(sum_sq, axis=0) / H
    rstd = tl.rsqrt(var + eps)

    for col in range(0, H, BLOCK_SIZE):
        offs = col + tl.arange(0, BLOCK_SIZE)
        mask = offs < H
        s = tl.load(res_row + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (s * rstd * w).to(out_ptr.dtype.element_ty)
        tl.store(out_row + offs, y, mask=mask)


class Model(nn.Module):

    def __init__(self, eps: float = 1e-06) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> dict[str, torch.Tensor]:
        orig_shape = x.shape
        H = orig_shape[-1]
        M = x.numel() // H

        x_2d = x.reshape(M, H)
        r_2d = residual.reshape(M, H)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        if r_2d.stride(-1) != 1:
            r_2d = r_2d.contiguous()
        w_1d = weight if weight.is_contiguous() else weight.contiguous()

        out_2d = torch.empty((M, H), dtype=x.dtype, device=x.device)
        res_2d = torch.empty((M, H), dtype=residual.dtype, device=residual.device)

        if M > 0 and H > 0:
            if H <= 8192:
                block_size = triton.next_power_of_2(H)
                if block_size < 256:
                    block_size = 256
                num_warps = 4 if block_size <= 2048 else 8
                _fused_add_rms_norm_single_kernel[(M,)](
                    x_2d,
                    r_2d,
                    w_1d,
                    out_2d,
                    res_2d,
                    x_2d.stride(0),
                    r_2d.stride(0),
                    out_2d.stride(0),
                    res_2d.stride(0),
                    H=H,
                    eps=self.eps,
                    BLOCK_SIZE=block_size,
                    num_warps=num_warps,
                )
            else:
                _fused_add_rms_norm_loop_kernel[(M,)](
                    x_2d,
                    r_2d,
                    w_1d,
                    out_2d,
                    res_2d,
                    x_2d.stride(0),
                    r_2d.stride(0),
                    out_2d.stride(0),
                    res_2d.stride(0),
                    H,
                    self.eps,
                    BLOCK_SIZE=2048,
                    num_warps=8,
                )

        return {'out': out_2d.view(orig_shape), 'residual': res_2d.view(orig_shape)}
