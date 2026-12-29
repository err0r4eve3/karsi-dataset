import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_kernel(
    h_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    stride_h0,
    stride_h1,
    stride_r0,
    stride_r1,
    stride_w,
    stride_y0,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    h = tl.load(h_ptr + row * stride_h0 + cols * stride_h1, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row * stride_r0 + cols * stride_r1, mask=mask, other=0.0).to(tl.float32)
    x = h + r
    mean_sq = tl.sum(x * x, axis=0) * (1.0 / D)
    inv_rms = tl.rsqrt(mean_sq + eps)
    w = tl.load(w_ptr + cols * stride_w, mask=mask, other=0.0).to(tl.float32)
    y = (x * inv_rms) * w
    tl.store(y_ptr + row * stride_y0 + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@torch.no_grad()
def run(hidden_states, residual, weight):
    n_rows, hidden_size = hidden_states.shape
    assert hidden_size == 7168

    y = torch.empty(
        (n_rows, hidden_size), dtype=hidden_states.dtype, device=hidden_states.device
    )

    _fused_add_rmsnorm_kernel[(n_rows,)](
        hidden_states,
        residual,
        weight,
        y,
        hidden_states.stride(0),
        hidden_states.stride(1),
        residual.stride(0),
        residual.stride(1),
        weight.stride(0),
        y.stride(0),
        1e-6,
        D=7168,
        BLOCK=8192,
        num_warps=8,
    )
    return y
