import torch
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(
    h_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    n_rows,
    D: tl.constexpr,
    H_S0: tl.constexpr,
    H_S1: tl.constexpr,
    R_S0: tl.constexpr,
    R_S1: tl.constexpr,
    W_S0: tl.constexpr,
    Y_S0: tl.constexpr,
    EPS: tl.constexpr,
    EVICT: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    o0 = tl.arange(0, 4096)
    o1 = tl.arange(0, 2048) + 4096
    o2 = tl.arange(0, 1024) + 6144

    w0 = tl.load(w_ptr + o0 * W_S0).to(tl.float32)
    w1 = tl.load(w_ptr + o1 * W_S0).to(tl.float32)
    w2 = tl.load(w_ptr + o2 * W_S0).to(tl.float32)

    ot = y_ptr.dtype.element_ty
    row = pid
    while row < n_rows:
        hb = row * H_S0
        rb = row * R_S0
        if EVICT:
            x0 = tl.load(h_ptr + hb + o0 * H_S1, eviction_policy="evict_first").to(tl.float32) + tl.load(r_ptr + rb + o0 * R_S1, eviction_policy="evict_first").to(tl.float32)
            x1 = tl.load(h_ptr + hb + o1 * H_S1, eviction_policy="evict_first").to(tl.float32) + tl.load(r_ptr + rb + o1 * R_S1, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(h_ptr + hb + o2 * H_S1, eviction_policy="evict_first").to(tl.float32) + tl.load(r_ptr + rb + o2 * R_S1, eviction_policy="evict_first").to(tl.float32)
        else:
            x0 = tl.load(h_ptr + hb + o0 * H_S1).to(tl.float32) + tl.load(r_ptr + rb + o0 * R_S1).to(tl.float32)
            x1 = tl.load(h_ptr + hb + o1 * H_S1).to(tl.float32) + tl.load(r_ptr + rb + o1 * R_S1).to(tl.float32)
            x2 = tl.load(h_ptr + hb + o2 * H_S1).to(tl.float32) + tl.load(r_ptr + rb + o2 * R_S1).to(tl.float32)

        ss = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
        inv_rms = tl.rsqrt(ss * (1.0 / D) + EPS)

        yb = row * Y_S0
        tl.store(y_ptr + yb + o0, (x0 * inv_rms * w0).to(ot))
        tl.store(y_ptr + yb + o1, (x1 * inv_rms * w1).to(ot))
        tl.store(y_ptr + yb + o2, (x2 * inv_rms * w2).to(ot))
        row += nprog


@torch.no_grad()
def run(hidden_states, residual, weight):
    n_rows, D = hidden_states.shape
    assert D == 7168
    y = torch.empty((n_rows, D), dtype=hidden_states.dtype, device=hidden_states.device)
    h_s0, h_s1 = hidden_states.stride()
    r_s0, r_s1 = residual.stride()
    w_s0 = weight.stride(0)
    y_s0 = y.stride(0)
    evict = n_rows * D * 6 > 54 * 1024 * 1024
    grid = (min(n_rows, 192),)
    _add_rmsnorm_kernel[grid](
        hidden_states,
        residual,
        weight,
        y,
        n_rows,
        D=D,
        H_S0=h_s0,
        H_S1=h_s1,
        R_S0=r_s0,
        R_S1=r_s1,
        W_S0=w_s0,
        Y_S0=y_s0,
        EPS=1e-6,
        EVICT=evict,
        num_warps=16,
        num_stages=1,
    )
    return y
