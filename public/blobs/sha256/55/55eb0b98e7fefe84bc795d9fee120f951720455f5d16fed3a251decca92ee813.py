import torch
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, y_ptr, eps):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, 1024)[None, :]
    rows = tl.arange(0, 8)[:, None]
    mask = rows < 7
    off = row * 7168 + rows * 1024 + cols
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + off, mask=mask, other=0.0).to(tl.float32)
    s = x + r
    ss = tl.sum(tl.sum(s * s, axis=1), axis=0)
    inv = tl.rsqrt(ss * (1.0 / 7168.0) + eps)
    w = tl.load(w_ptr + rows * 1024 + cols, mask=mask, other=0.0).to(tl.float32)
    y = (s * inv) * w
    tl.store(y_ptr + off, y.to(tl.bfloat16), mask=mask)


@torch.no_grad()
def run(hidden_states, residual, weight):
    n_rows, hidden_size = hidden_states.shape
    assert hidden_size == 7168
    y = torch.empty_like(hidden_states)
    _add_rmsnorm_kernel[(n_rows,)](
        hidden_states, residual, weight, y,
        1e-6,
        num_warps=8,
        num_stages=1,
    )
    return y
