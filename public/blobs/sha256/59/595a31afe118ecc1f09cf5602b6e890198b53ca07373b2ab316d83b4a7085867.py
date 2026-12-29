import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _moe_sum_reduce_stream_kernel(
    inp_ptr,
    out_ptr,
    scale,
    T,
    H,
    st,
    sk,
    sh,
    ost,
    osh,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    STREAM_LOAD: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = (pid_t < T) & (h_offs < H)

    base = inp_ptr + pid_t * st + h_offs * sh
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(0, TOP_K):
        if STREAM_LOAD:
            v = tl.load(base + k * sk, mask=h_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        else:
            v = tl.load(base + k * sk, mask=h_mask, other=0.0).to(tl.float32)
        acc += v
    out = (acc * scale).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + pid_t * ost + h_offs * osh, out, mask=h_mask)


@triton.jit
def _moe_sum_reduce_dyn_stream_kernel(
    inp_ptr,
    out_ptr,
    scale,
    T,
    top_k,
    H,
    st,
    sk,
    sh,
    ost,
    osh,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = (pid_t < T) & (h_offs < H)

    base = inp_ptr + pid_t * st + h_offs * sh
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in range(0, top_k):
        v = tl.load(base + k * sk, mask=h_mask, other=0.0).to(tl.float32)
        acc += v
    out = (acc * scale).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + pid_t * ost + h_offs * osh, out, mask=h_mask)


class Model(nn.Module):
    def __init__(self, routed_scaling_factor: float = 1.0) -> None:
        super().__init__()
        self.routed_scaling_factor = float(routed_scaling_factor)

    def forward(self, expert_outputs: torch.Tensor) -> torch.Tensor:
        T, top_k, H = expert_outputs.shape
        out = torch.empty((T, H), dtype=expert_outputs.dtype, device=expert_outputs.device)
        if T == 0 or H == 0:
            return out
        block_h = 1024 if H >= 1024 else 256
        warps = 8 if block_h >= 1024 else 4
        # Gate streaming eviction strictly above A100 40 MiB L2 working-set threshold.
        in_bytes = T * top_k * H * expert_outputs.element_size()
        stream_load = in_bytes > (36 * 1024 * 1024)
        grid = (T, (H + block_h - 1) // block_h)
        if top_k <= 16:
            _moe_sum_reduce_stream_kernel[grid](
                expert_outputs,
                out,
                self.routed_scaling_factor,
                T,
                H,
                expert_outputs.stride(0),
                expert_outputs.stride(1),
                expert_outputs.stride(2),
                out.stride(0),
                out.stride(1),
                TOP_K=top_k,
                BLOCK_H=block_h,
                STREAM_LOAD=stream_load,
                num_warps=warps,
            )
        else:
            _moe_sum_reduce_dyn_stream_kernel[grid](
                expert_outputs,
                out,
                self.routed_scaling_factor,
                T,
                top_k,
                H,
                expert_outputs.stride(0),
                expert_outputs.stride(1),
                expert_outputs.stride(2),
                out.stride(0),
                out.stride(1),
                BLOCK_H=block_h,
                num_warps=warps,
            )
        return out
