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
    pid = tl.program_id(0)
    r0 = pid * 2
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    x0 = tl.load(h_ptr + r0 * h_stride + offs, mask=mask, other=0.0).to(tl.float32)
    x0 += tl.load(r_ptr + r0 * r_stride + offs, mask=mask, other=0.0).to(tl.float32)

    r1 = r0 + 1
    m1 = mask & (r1 < n_rows)
    x1 = tl.load(h_ptr + r1 * h_stride + offs, mask=m1, other=0.0).to(tl.float32)
    x1 += tl.load(r_ptr + r1 * r_stride + offs, mask=m1, other=0.0).to(tl.float32)

    ss0 = tl.sum(x0 * x0, axis=0)
    ss1 = tl.sum(x1 * x1, axis=0)
    inv0 = 1.0 / tl.sqrt(ss0 / D + EPS)
    inv1 = 1.0 / tl.sqrt(ss1 / D + EPS)

    w = tl.load(w_ptr + offs * w_stride, mask=mask, other=0.0).to(tl.float32)
    ot = y_ptr.dtype.element_ty
    tl.store(y_ptr + r0 * y_stride + offs, (x0 * inv0 * w).to(ot), mask=mask)
    tl.store(y_ptr + r1 * y_stride + offs, (x1 * inv1 * w).to(ot), mask=m1)


@torch.no_grad()
def run(hidden_states, residual, weight):
    n_rows, D = hidden_states.shape
    assert D == 7168
    y = torch.empty((n_rows, D), dtype=hidden_states.dtype, device=hidden_states.device)
    grid = ((n_rows + 1) // 2,)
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
        BLOCK_D=triton.next_power_of_2(D),
        EPS=1e-6,
        num_warps=32,
        num_stages=1,
    )
    return y
