import torch
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(
    h_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    h_s0,
    h_s1,
    r_s0,
    r_s1,
    w_s0,
    y_s0,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    CONTIG: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    if CONTIG:
        h_off = row * D + offs
        r_off = h_off
        w_off = offs
        y_off = h_off
    else:
        h_off = row * h_s0 + offs * h_s1
        r_off = row * r_s0 + offs * r_s1
        w_off = offs * w_s0
        y_off = row * y_s0 + offs

    x = tl.load(h_ptr + h_off, mask=mask, other=0.0).to(tl.float32)
    x += tl.load(r_ptr + r_off, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / D
    inv_rms = tl.rsqrt(mean_sq + EPS)

    w = tl.load(w_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    y = (x * inv_rms) * w
    tl.store(y_ptr + y_off, y.to(y_ptr.dtype.element_ty), mask=mask)


@torch.no_grad()
def run(hidden_states, residual, weight):
    n_rows, D = hidden_states.shape
    assert D == 7168
    y = torch.empty((n_rows, D), dtype=hidden_states.dtype, device=hidden_states.device)
    BLOCK_D = triton.next_power_of_2(D)
    h_s0, h_s1 = hidden_states.stride()
    r_s0, r_s1 = residual.stride()
    w_s0 = weight.stride(0)
    contig = h_s1 == 1 and r_s1 == 1 and w_s0 == 1 and h_s0 == D and r_s0 == D
    _add_rmsnorm_kernel[(n_rows,)](
        hidden_states,
        residual,
        weight,
        y,
        h_s0,
        h_s1,
        r_s0,
        r_s1,
        w_s0,
        y.stride(0),
        D=D,
        BLOCK_D=BLOCK_D,
        EPS=1e-6,
        CONTIG=contig,
        num_warps=8,
        num_stages=1,
    )
    return y
