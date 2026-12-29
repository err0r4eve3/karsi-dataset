import torch
import torch.nn as nn
import triton
import triton.language as tl

get_current_stream = triton.runtime.driver.active.get_current_stream


@triton.jit
def _fused_add_rms_norm_fast_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    eps,
    H: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EVICT_LOAD: tl.constexpr,
    EVICT_STORE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_SIZE), 8), BLOCK_SIZE)
    mask = offs < H
    base = row * H + offs

    if EVICT_LOAD:
        x = tl.load(x_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first")
        r = tl.load(r_ptr + base, mask=mask, other=0.0, eviction_policy="evict_first")
    else:
        x = tl.load(x_ptr + base, mask=mask, other=0.0)
        r = tl.load(r_ptr + base, mask=mask, other=0.0)

    s = (x + r).to(res_out_ptr.dtype.element_ty)
    if EVICT_STORE:
        tl.store(res_out_ptr + base, s, mask=mask, eviction_policy="evict_first")
    else:
        tl.store(res_out_ptr + base, s, mask=mask)

    s_f32 = s.to(tl.float32)
    var = tl.sum(s_f32 * s_f32, axis=0) * (1.0 / H)
    rstd = tl.rsqrt(var + eps)

    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (s_f32 * rstd * w).to(out_ptr.dtype.element_ty)
    if EVICT_STORE:
        tl.store(out_ptr + base, y, mask=mask, eviction_policy="evict_first")
    else:
        tl.store(out_ptr + base, y, mask=mask)


@triton.jit
def _fused_add_rms_norm_generic_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    stride_x_row,
    stride_r_row,
    stride_out_row,
    stride_res_row,
    H,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * stride_x_row
    r_row = r_ptr + row * stride_r_row
    res_row = res_out_ptr + row * stride_res_row
    out_row = out_ptr + row * stride_out_row

    sum_sq = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for col in range(0, H, BLOCK_SIZE):
        offs = col + tl.arange(0, BLOCK_SIZE)
        mask = offs < H
        x = tl.load(x_row + offs, mask=mask, other=0.0)
        r = tl.load(r_row + offs, mask=mask, other=0.0)
        s = (x + r).to(res_out_ptr.dtype.element_ty)
        tl.store(res_row + offs, s, mask=mask)
        s_f32 = s.to(tl.float32)
        sum_sq += s_f32 * s_f32

    var = tl.sum(sum_sq, axis=0) / H
    rstd = tl.rsqrt(var + eps)

    for col in range(0, H, BLOCK_SIZE):
        offs = col + tl.arange(0, BLOCK_SIZE)
        mask = offs < H
        s = tl.load(res_row + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (s * rstd * w).to(out_ptr.dtype.element_ty)
        tl.store(out_row + offs, y, mask=mask)


class Model(nn.Module):

    def __init__(self, eps: float = 1e-06) -> None:
        super().__init__()
        self.eps = float(eps)
        self.launchers = {}

    def forward(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> dict[str, torch.Tensor]:
        orig_shape = x.shape
        H = orig_shape[-1]
        M = x.numel() // H

        if (
            M > 0
            and 0 < H <= 8192
            and (H & 7) == 0
            and x.dtype == residual.dtype
            and x.is_contiguous()
            and residual.is_contiguous()
            and weight.is_contiguous()
            and ((x.data_ptr() | residual.data_ptr() | weight.data_ptr()) & 15) == 0
        ):
            out = torch.empty_like(x)
            res_out = torch.empty_like(residual)
            dev_idx = x.device.index
            key = (H, x.dtype, dev_idx)
            entry = self.launchers.get(key)
            if entry is not None:
                _, launch, fn, pmeta, ann, sig = entry
                launch(
                    M,
                    1,
                    1,
                    get_current_stream(dev_idx),
                    fn,
                    False,
                    False,
                    pmeta,
                    None,
                    None,
                    None,
                    None,
                    None,
                    ann,
                    sig,
                    (x.data_ptr(), residual.data_ptr(), weight.data_ptr(), out.data_ptr(), res_out.data_ptr(), self.eps),
                )
            else:
                block_size = triton.next_power_of_2(H)
                if block_size < 256:
                    block_size = 256
                if H <= 1536:
                    num_warps = 16
                    evict_store = True
                elif H <= 2048:
                    num_warps = 4
                    evict_store = False
                else:
                    num_warps = 8
                    evict_store = False
                ck = _fused_add_rms_norm_fast_kernel[(M,)](
                    x,
                    residual,
                    weight,
                    out,
                    res_out,
                    self.eps,
                    H=H,
                    BLOCK_SIZE=block_size,
                    EVICT_LOAD=True,
                    EVICT_STORE=evict_store,
                    num_warps=num_warps,
                )
                run_obj = ck.run
                self.launchers[key] = (
                    ck,
                    run_obj.launch,
                    ck.function,
                    ck.packed_metadata,
                    run_obj.arg_annotations,
                    run_obj.kernel_signature,
                )
            return {'out': out, 'residual': res_out}

        x_2d = x.reshape(M, H)
        r_2d = residual.reshape(M, H)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        if r_2d.stride(-1) != 1:
            r_2d = r_2d.contiguous()
        w_1d = weight if weight.is_contiguous() else weight.contiguous()

        out_2d = torch.empty((M, H), dtype=x.dtype, device=x.device)
        res_2d = torch.empty((M, H), dtype=residual.dtype, device=residual.device)

        if M > 0 and H > 0:
            _fused_add_rms_norm_generic_kernel[(M,)](
                x_2d,
                r_2d,
                w_1d,
                out_2d,
                res_2d,
                x_2d.stride(0),
                r_2d.stride(0),
                out_2d.stride(0),
                res_2d.stride(0),
                H,
                self.eps,
                BLOCK_SIZE=2048,
                num_warps=8,
            )

        return {'out': out_2d.view(orig_shape), 'residual': res_2d.view(orig_shape)}
