import torch
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(
    x_ptr, r_ptr, w_ptr, y_ptr,
    n_rows,
    H: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    base = row * H
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    s = x + r
    ss = tl.sum(s * s, axis=0)
    inv = tl.rsqrt(ss / H + EPS)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (s * inv) * w
    tl.store(y_ptr + base + offs, y.to(tl.bfloat16), mask=mask)


@torch.no_grad()
def run(hidden_states, residual, weight):
    n_rows, hidden_size = hidden_states.shape
    assert hidden_size == 7168
    y = torch.empty_like(hidden_states)
    _add_rmsnorm_kernel[(n_rows,)](
        hidden_states, residual, weight, y,
        n_rows,
        H=hidden_size,
        EPS=1e-6,
        BLOCK=8192,
        num_warps=8,
        num_stages=1,
    )
    return y
