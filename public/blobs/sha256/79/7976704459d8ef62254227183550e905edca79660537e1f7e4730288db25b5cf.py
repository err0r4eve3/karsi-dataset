import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm(
    h_ptr, r_ptr, w_ptr, y_ptr,
    stride_h, stride_r, stride_y, stride_w,
    n_rows, D,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rmask = rows < n_rows
    cols = tl.arange(0, BLOCK)
    cmask = cols < D
    mask = rmask[:, None] & cmask[None, :]

    off_h = rows[:, None] * stride_h
    off_r = rows[:, None] * stride_r
    off_y = rows[:, None] * stride_y
    h = tl.load(h_ptr + off_h + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + off_r + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    x = h + r
    ss = tl.sum(x * x, axis=1)
    inv = tl.rsqrt(ss / D + EPS)
    w = tl.load(w_ptr + cols * stride_w, mask=cmask, other=0.0).to(tl.float32)
    y = x * inv[:, None] * w[None, :]
    tl.store(y_ptr + off_y + cols[None, :], y.to(tl.bfloat16), mask=mask)


@torch.no_grad()
def run(hidden_states, residual, weight):
    _, hidden_size = hidden_states.shape
    assert hidden_size == 7168
    EPS = 1e-6

    y = torch.empty_like(hidden_states)
    n_rows = hidden_states.shape[0]
    ROWS = 2
    grid = (triton.cdiv(n_rows, ROWS),)
    _fused_add_rmsnorm[grid](
        hidden_states, residual, weight, y,
        hidden_states.stride(0), residual.stride(0), y.stride(0), weight.stride(0),
        n_rows, hidden_size,
        ROWS=ROWS, BLOCK=8192, EPS=EPS,
        num_warps=32,
    )
    return y
