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
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    hp = h_ptr + row * h_stride + offs
    rp = r_ptr + row * r_stride + offs
    x = tl.load(hp, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x += tl.load(rp, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    ss = tl.sum(x * x, axis=0)
    inv_rms = 1.0 / tl.sqrt(ss / D + EPS)

    w = tl.load(w_ptr + offs * w_stride, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    y = (x * inv_rms) * w
    tl.store(y_ptr + row * y_stride + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@torch.no_grad()
def run(hidden_states, residual, weight):
    n_rows, D = hidden_states.shape
    assert D == 7168
    y = torch.empty((n_rows, D), dtype=hidden_states.dtype, device=hidden_states.device)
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
        D=D,
        BLOCK_D=triton.next_power_of_2(D),
        EPS=1e-6,
        num_warps=32,
        num_stages=1,
    )
    return y
