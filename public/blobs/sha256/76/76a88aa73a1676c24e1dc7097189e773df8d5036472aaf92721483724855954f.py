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
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    hp = h_ptr + row * h_stride
    rp = r_ptr + row * r_stride
    yp = y_ptr + row * y_stride

    o0 = tl.arange(0, 4096)
    o1 = tl.arange(0, 2048) + 4096
    o2 = tl.arange(0, 1024) + 6144

    x0 = tl.load(hp + o0).to(tl.float32) + tl.load(rp + o0).to(tl.float32)
    x1 = tl.load(hp + o1).to(tl.float32) + tl.load(rp + o1).to(tl.float32)
    x2 = tl.load(hp + o2).to(tl.float32) + tl.load(rp + o2).to(tl.float32)

    ss = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
    inv_rms = 1.0 / tl.sqrt(ss / D + EPS)

    w0 = tl.load(w_ptr + o0 * w_stride).to(tl.float32)
    w1 = tl.load(w_ptr + o1 * w_stride).to(tl.float32)
    w2 = tl.load(w_ptr + o2 * w_stride).to(tl.float32)

    ot = y_ptr.dtype.element_ty
    tl.store(yp + o0, (x0 * inv_rms * w0).to(ot))
    tl.store(yp + o1, (x1 * inv_rms * w1).to(ot))
    tl.store(yp + o2, (x2 * inv_rms * w2).to(ot))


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
        EPS=1e-6,
        num_warps=16,
        num_stages=1,
    )
    return y
