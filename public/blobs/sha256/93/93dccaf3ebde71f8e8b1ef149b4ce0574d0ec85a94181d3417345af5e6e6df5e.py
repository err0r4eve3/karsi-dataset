import torch
import torch.nn as nn
import triton
import triton.language as tl

get_current_stream = triton.runtime.driver.active.get_current_stream
empty_like = torch.empty_like


@triton.jit
def _fused_add_rms_norm_lowreg_kernel(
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
    base = row * H + offs

    if H == BLOCK_SIZE:
        if EVICT_LOAD:
            x = tl.load(x_ptr + base, eviction_policy="evict_first")
            r = tl.load(r_ptr + base, eviction_policy="evict_first")
        else:
            x = tl.load(x_ptr + base)
            r = tl.load(r_ptr + base)

        s = (x + r).to(res_out_ptr.dtype.element_ty)
        if EVICT_STORE:
            tl.store(res_out_ptr + base, s, eviction_policy="evict_first")
        else:
            tl.store(res_out_ptr + base, s)

        s_sq = s.to(tl.float32)
        var = tl.sum(s_sq * s_sq, axis=0) * (1.0 / H)
        rstd = tl.rsqrt(var + eps)

        w = tl.load(w_ptr + offs).to(tl.float32)
        y = (s.to(tl.float32) * rstd * w).to(out_ptr.dtype.element_ty)
        if EVICT_STORE:
            tl.store(out_ptr + base, y, eviction_policy="evict_first")
        else:
            tl.store(out_ptr + base, y)
    else:
        mask = offs < H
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

        s_sq = s.to(tl.float32)
        var = tl.sum(s_sq * s_sq, axis=0) * (1.0 / H)
        rstd = tl.rsqrt(var + eps)

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (s.to(tl.float32) * rstd * w).to(out_ptr.dtype.element_ty)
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
        if x.ndim == 2:
            M, H = x.shape
            orig_shape = None
        else:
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
        ):
            x_ptr = x.data_ptr()
            r_ptr = residual.data_ptr()
            w_ptr = weight.data_ptr()
            if ((x_ptr | r_ptr | w_ptr) & 15) == 0:
                out = empty_like(x)
                res_out = empty_like(residual)
                dev_idx = x.device.index
                large_m = M >= 512 if H > 6144 else False
                key = (H, x.dtype, dev_idx, large_m)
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
                        (x_ptr, r_ptr, w_ptr, out.data_ptr(), res_out.data_ptr(), self.eps),
                    )
                else:
                    block_size = triton.next_power_of_2(H)
                    if block_size < 256:
                        block_size = 256
                    if H <= 1536:
                        num_warps = 16
                        num_stages = 1
                        evict_store = True
                    elif H <= 2048:
                        num_warps = 4
                        num_stages = 1
                        evict_store = False
                    elif H <= 6144:
                        num_warps = 8
                        num_stages = 3
                        evict_store = False
                    else:
                        num_warps = 16 if large_m else 8
                        num_stages = 1 if large_m else 3
                        evict_store = False
                    ck = _fused_add_rms_norm_lowreg_kernel[(M,)](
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
                        num_stages=num_stages,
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

        if orig_shape is not None:
            return {'out': out_2d.view(orig_shape), 'residual': res_2d.view(orig_shape)}
        return {'out': out_2d, 'residual': res_2d}
