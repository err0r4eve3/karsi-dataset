import torch
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(
    h_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    h_stride,
    r_stride,
    w_stride,
    y_stride,
    n_rows,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    h_ptrs = h_ptr + row * h_stride + offs
    r_ptrs = r_ptr + row * r_stride + offs
    x = tl.load(h_ptrs, mask=mask, other=0.0).to(tl.float32)
    x += tl.load(r_ptrs, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(tl.where(mask, x * x, 0.0), axis=0) / D
    inv_rms = 1.0 / tl.sqrt(mean_sq + EPS)

    w = tl.load(w_ptr + offs * w_stride, mask=mask, other=0.0).to(tl.float32)
    y = (x * inv_rms) * w
    tl.store(y_ptr + row * y_stride + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@torch.no_grad()
def run(hidden_states, residual, weight):
    n_rows, D = hidden_states.shape
    assert D == 7168
    y = torch.empty((n_rows, D), dtype=hidden_states.dtype, device=hidden_states.device)
    BLOCK_D = triton.next_power_of_2(D)
    grid = (n_rows,)
    _add_rmsnorm_kernel[grid](
        hidden_states,
        residual,
        weight,
        y,
        hidden_states.stride(0),
        residual.stride(0),
        weight.stride(0),
        y.stride(0),
        n_rows,
        D=D,
        BLOCK_D=BLOCK_D,
        EPS=1e-6,
        num_warps=8,
        num_stages=1,
    )
    return y
