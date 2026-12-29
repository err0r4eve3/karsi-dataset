import torch
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(
    x_ptr, r_ptr, w_ptr, y_ptr, eps,
    X_S0: tl.constexpr, X_S1: tl.constexpr,
    R_S0: tl.constexpr, R_S1: tl.constexpr,
    W_S0: tl.constexpr,
    Y_S0: tl.constexpr, Y_S1: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, 1024)[None, :]
    rows = tl.arange(0, 8)[:, None]
    ci = rows * 1024 + cols
    idx = tl.minimum(ci, 7167)
    x = tl.load(x_ptr + row * X_S0 + idx * X_S1).to(tl.float32)
    r = tl.load(r_ptr + row * R_S0 + idx * R_S1).to(tl.float32)
    s = tl.where(rows < 7, x + r, 0.0)
    ss = tl.sum(tl.sum(s * s, axis=1), axis=0)
    inv = tl.rsqrt(ss * (1.0 / 7168.0) + eps)
    w = tl.load(w_ptr + idx * W_S0).to(tl.float32)
    y = (s * inv) * w
    tl.store(
        y_ptr + row * Y_S0 + idx * Y_S1,
        y.to(tl.bfloat16),
        mask=rows < 7,
    )


@torch.no_grad()
def run(hidden_states, residual, weight):
    n_rows, hidden_size = hidden_states.shape
    assert hidden_size == 7168
    y = torch.empty_like(hidden_states)
    _add_rmsnorm_kernel[(n_rows,)](
        hidden_states, residual, weight, y,
        1e-6,
        X_S0=hidden_states.stride(0), X_S1=hidden_states.stride(1),
        R_S0=residual.stride(0), R_S1=residual.stride(1),
        W_S0=weight.stride(0),
        Y_S0=y.stride(0), Y_S1=y.stride(1),
        num_warps=8,
        num_stages=1,
    )
    return y
