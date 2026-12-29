import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm(
    h_ptr, r_ptr, w_ptr, y_ptr,
    stride_h, stride_r, stride_y, stride_w,
    n_rows, D,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    EVICT: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D

    h = tl.load(h_ptr + pid * stride_h + cols, mask=mask, other=0.0,
                eviction_policy=EVICT).to(tl.float32)
    r = tl.load(r_ptr + pid * stride_r + cols, mask=mask, other=0.0,
                eviction_policy=EVICT).to(tl.float32)
    x = h + r
    ss = tl.sum(x * x, axis=0)
    inv = tl.rsqrt(ss / D + EPS)
    w = tl.load(w_ptr + cols * stride_w, mask=mask, other=0.0,
                eviction_policy="evict_last").to(tl.float32)
    y = x * inv * w
    tl.store(y_ptr + pid * stride_y + cols, y.to(tl.bfloat16), mask=mask,
             eviction_policy=EVICT)


@torch.no_grad()
def run(hidden_states, residual, weight):
    _, hidden_size = hidden_states.shape
    assert hidden_size == 7168
    EPS = 1e-6

    y = torch.empty_like(hidden_states)
    n_rows = hidden_states.shape[0]
    grid = (n_rows,)
    evict = "evict_first" if n_rows * hidden_size * 6 > 54 * 1024 * 1024 else ""
    _fused_add_rmsnorm[grid](
        hidden_states, residual, weight, y,
        hidden_states.stride(0), residual.stride(0), y.stride(0), weight.stride(0),
        n_rows, hidden_size,
        BLOCK=8192, EPS=EPS, EVICT=evict,
        num_warps=32,
    )
    return y
