import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_kernel(
    hidden_ptr,
    residual_ptr,
    weight_ptr,
    out_ptr,
    stride_h,
    stride_r,
    stride_w,
    stride_o,
    B,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    inv_n = 1.0 / N
    w = tl.load(weight_ptr + offs * stride_w, mask=mask, other=0.0).to(tl.float32)
    for row in range(pid, B, nprog):
        h = tl.load(hidden_ptr + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(residual_ptr + row * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
        x = h + r
        ss = tl.sum(x * x)
        inv_rms = tl.rsqrt(ss * inv_n + EPS)
        y = (x * inv_rms) * w
        tl.store(out_ptr + row * stride_o + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@torch.no_grad()
def run(hidden_states, residual, weight):
    B, hidden_size = hidden_states.shape
    assert hidden_size == 7168
    out = torch.empty_like(hidden_states)
    BLOCK = triton.next_power_of_2(hidden_size)
    grid = (min(B, 192),)
    _fused_add_rmsnorm_kernel[grid](
        hidden_states,
        residual,
        weight,
        out,
        hidden_states.stride(0),
        residual.stride(0),
        weight.stride(0),
        out.stride(0),
        B,
        N=hidden_size,
        EPS=1e-6,
        BLOCK=BLOCK,
        num_warps=32,
    )
    return out
