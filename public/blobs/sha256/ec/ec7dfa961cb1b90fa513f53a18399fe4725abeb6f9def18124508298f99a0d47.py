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
    bx = x_ptr + row * X_S0
    br = r_ptr + row * R_S0
    by = y_ptr + row * Y_S0
    offs = tl.arange(0, 1024)
    ss = tl.zeros([1024], tl.float32)
    for i in tl.static_range(7):
        ci = i * 1024 + offs
        x = tl.load(bx + ci * X_S1, eviction_policy="evict_last").to(tl.float32)
        r = tl.load(br + ci * R_S1, eviction_policy="evict_last").to(tl.float32)
        s = x + r
        ss += s * s
    inv = tl.rsqrt(tl.sum(ss, axis=0) * (1.0 / 7168.0) + eps)
    for i in tl.static_range(7):
        ci = i * 1024 + offs
        x = tl.load(bx + ci * X_S1, eviction_policy="evict_first").to(tl.float32)
        r = tl.load(br + ci * R_S1, eviction_policy="evict_first").to(tl.float32)
        w = tl.load(w_ptr + ci * W_S0, eviction_policy="evict_last").to(tl.float32)
        y = ((x + r) * inv) * w
        tl.store(by + ci * Y_S1, y.to(tl.bfloat16), eviction_policy="evict_first")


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
