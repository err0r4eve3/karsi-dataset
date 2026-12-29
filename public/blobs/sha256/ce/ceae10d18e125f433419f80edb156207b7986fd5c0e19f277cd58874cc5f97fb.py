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
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    STREAM: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    if STREAM:
        h = tl.load(hidden_ptr + row * stride_h + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        r = tl.load(residual_ptr + row * stride_r + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    else:
        h = tl.load(hidden_ptr + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(residual_ptr + row * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
    x = h + r
    ss = tl.sum(x * x)
    inv_rms = tl.rsqrt(ss * (1.0 / N) + EPS)
    w = tl.load(weight_ptr + offs * stride_w, mask=mask, other=0.0).to(tl.float32)
    y = (x * inv_rms) * w
    if STREAM:
        tl.store(out_ptr + row * stride_o + offs, y.to(out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
    else:
        tl.store(out_ptr + row * stride_o + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@torch.no_grad()
def run(hidden_states, residual, weight):
    B, hidden_size = hidden_states.shape
    assert hidden_size == 7168
    out = torch.empty_like(hidden_states)
    BLOCK = triton.next_power_of_2(hidden_size)
    stream = (B * hidden_size * 6) > (54 * 1024 * 1024)
    grid = (B,)
    _fused_add_rmsnorm_kernel[grid](
        hidden_states,
        residual,
        weight,
        out,
        hidden_states.stride(0),
        residual.stride(0),
        weight.stride(0),
        out.stride(0),
        N=hidden_size,
        EPS=1e-6,
        BLOCK=BLOCK,
        STREAM=stream,
        num_warps=32,
    )
    return out
