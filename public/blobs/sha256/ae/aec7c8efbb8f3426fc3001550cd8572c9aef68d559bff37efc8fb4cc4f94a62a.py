# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM, monotonic physical thresholds).
import torch
import triton
import triton.language as tl

# --- Specialist v0 (ds_fused_add_rmsnorm_h7168-wave2b-s0006) ---
@triton.jit
def spec_v0_fused_add_rmsnorm_kernel(
    hidden_ptr,
    residual_ptr,
    weight_ptr,
    out_ptr,
    stride_h,
    stride_r,
    stride_w,
    stride_o,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    h = tl.load(hidden_ptr + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(residual_ptr + row * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
    x = h + r
    ss = tl.sum(x * x)
    inv_rms = tl.rsqrt(ss * (1.0 / N) + EPS)
    w = tl.load(weight_ptr + offs * stride_w, mask=mask, other=0.0).to(tl.float32)
    y = (x * inv_rms) * w
    tl.store(out_ptr + row * stride_o + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@torch.no_grad()
def bucket_variant0_run(hidden_states, residual, weight):
    B, hidden_size = hidden_states.shape
    assert hidden_size == 7168
    out = torch.empty_like(hidden_states)
    BLOCK = triton.next_power_of_2(hidden_size)
    grid = (B,)
    spec_v0_fused_add_rmsnorm_kernel[grid](
        hidden_states,
        residual,
        weight,
        out,
        hidden_states.stride(0),
        residual.stride(0),
        weight.stride(0),
        out.stride(0),
        N=hidden_size,
        EPS=1e-6,
        BLOCK=BLOCK,
        num_warps=32,
    )
    return out

# --- Specialist v1 (ds_fused_add_rmsnorm_h7168-wave2b-s0007) ---
@triton.jit
def spec_v1_fused_add_rmsnorm_kernel(
    hidden_ptr,
    residual_ptr,
    weight_ptr,
    out_ptr,
    stride_h,
    stride_r,
    stride_w,
    stride_o,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    STREAM: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    if STREAM:
        h = tl.load(hidden_ptr + row * stride_h + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        r = tl.load(residual_ptr + row * stride_r + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    else:
        h = tl.load(hidden_ptr + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(residual_ptr + row * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
    x = h + r
    ss = tl.sum(x * x)
    inv_rms = tl.rsqrt(ss * (1.0 / N) + EPS)
    w = tl.load(weight_ptr + offs * stride_w, mask=mask, other=0.0).to(tl.float32)
    y = (x * inv_rms) * w
    if STREAM:
        tl.store(out_ptr + row * stride_o + offs, y.to(out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
    else:
        tl.store(out_ptr + row * stride_o + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@torch.no_grad()
def bucket_variant1_run(hidden_states, residual, weight):
    B, hidden_size = hidden_states.shape
    assert hidden_size == 7168
    out = torch.empty_like(hidden_states)
    BLOCK = triton.next_power_of_2(hidden_size)
    stream = (B * hidden_size * 6) > (54 * 1024 * 1024)
    grid = (B,)
    spec_v1_fused_add_rmsnorm_kernel[grid](
        hidden_states,
        residual,
        weight,
        out,
        hidden_states.stride(0),
        residual.stride(0),
        weight.stride(0),
        out.stride(0),
        N=hidden_size,
        EPS=1e-6,
        BLOCK=BLOCK,
        STREAM=stream,
        num_warps=32,
    )
    return out

BUCKET_NUMEL_THRESHOLDS = (
    (186368, 0),
    (4100096, 1),
)

def select_bucket_slot(args, kwargs) -> int:
    numel = 0
    for a in args:
        if torch.is_tensor(a):
            numel += a.numel()
    if numel == 0 and kwargs:
        for a in kwargs.values():
            if torch.is_tensor(a):
                numel += a.numel()
    if numel <= 186368:
        return 0
    if numel <= 4100096:
        return 1
    return 0

def run(*args, **kwargs):
    slot = select_bucket_slot(args, kwargs)
    if slot == 1:
        return bucket_variant1_run(*args, **kwargs)
    return bucket_variant0_run(*args, **kwargs)
