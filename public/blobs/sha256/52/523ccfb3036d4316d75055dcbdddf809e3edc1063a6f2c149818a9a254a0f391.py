import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit(do_not_specialize=("C",))
def _causal_conv1d_decode_w4_contig_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    s_ptr,
    out_ptr,
    C,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_c = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    c64 = offs_c.to(tl.int64)

    x0 = tl.load(x_ptr + c64, mask=mask_c, other=0.0).to(tl.float32)

    s_base = s_ptr + c64 * 3
    s0 = tl.load(s_base, mask=mask_c, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + 1, mask=mask_c, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2, mask=mask_c, other=0.0).to(tl.float32)

    w_base = w_ptr + c64 * 4
    w0 = tl.load(w_base, mask=mask_c, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1, mask=mask_c, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2, mask=mask_c, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3, mask=mask_c, other=0.0).to(tl.float32)

    acc = s0 * w0 + s1 * w1 + s2 * w2 + x0 * w3
    if HAS_BIAS:
        b = tl.load(b_ptr + c64, mask=mask_c, other=0.0).to(tl.float32)
        acc = acc + b
    if APPLY_SILU:
        acc = acc * tl.sigmoid(acc)

    tl.store(out_ptr + c64, acc.to(out_ptr.dtype.element_ty), mask=mask_c)


@triton.jit(do_not_specialize=("C", "L"))
def _causal_conv1d_w4_contig_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    s_ptr,
    out_ptr,
    C,
    L,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    c64 = offs_c.to(tl.int64)

    t_start = pid_t * BLOCK_T
    offs_t = t_start + tl.arange(0, BLOCK_T)
    mask_t = offs_t < L
    mask_2d = mask_c[:, None] & mask_t[None, :]

    w_base = w_ptr + c64 * 4
    w0 = tl.load(w_base, mask=mask_c, other=0.0).to(tl.float32)[:, None]
    w1 = tl.load(w_base + 1, mask=mask_c, other=0.0).to(tl.float32)[:, None]
    w2 = tl.load(w_base + 2, mask=mask_c, other=0.0).to(tl.float32)[:, None]
    w3 = tl.load(w_base + 3, mask=mask_c, other=0.0).to(tl.float32)[:, None]

    L64 = tl.cast(L, tl.int64)
    x_row = x_ptr + c64[:, None] * L64
    t64 = offs_t.to(tl.int64)[None, :]

    if pid_t > 0:
        x0 = tl.load(x_row + (t64 - 3), mask=mask_2d, other=0.0).to(tl.float32)
        x1 = tl.load(x_row + (t64 - 2), mask=mask_2d, other=0.0).to(tl.float32)
        x2 = tl.load(x_row + (t64 - 1), mask=mask_2d, other=0.0).to(tl.float32)
        x3 = tl.load(x_row + t64, mask=mask_2d, other=0.0).to(tl.float32)
        acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
    else:
        s_row = s_ptr + c64[:, None] * 3

        p0 = t64 - 3
        m0_x = mask_2d & (p0 >= 0)
        m0_s = mask_2d & (p0 < 0)
        v0_x = tl.load(x_row + tl.maximum(p0, 0), mask=m0_x, other=0.0).to(tl.float32)
        v0_s = tl.load(s_row + tl.maximum(p0 + 3, 0), mask=m0_s, other=0.0).to(tl.float32)
        v0 = tl.where(p0 >= 0, v0_x, v0_s)

        p1 = t64 - 2
        m1_x = mask_2d & (p1 >= 0)
        m1_s = mask_2d & (p1 < 0)
        v1_x = tl.load(x_row + tl.maximum(p1, 0), mask=m1_x, other=0.0).to(tl.float32)
        v1_s = tl.load(s_row + tl.maximum(p1 + 3, 0), mask=m1_s, other=0.0).to(tl.float32)
        v1 = tl.where(p1 >= 0, v1_x, v1_s)

        p2 = t64 - 1
        m2_x = mask_2d & (p2 >= 0)
        m2_s = mask_2d & (p2 < 0)
        v2_x = tl.load(x_row + tl.maximum(p2, 0), mask=m2_x, other=0.0).to(tl.float32)
        v2_s = tl.load(s_row + tl.maximum(p2 + 3, 0), mask=m2_s, other=0.0).to(tl.float32)
        v2 = tl.where(p2 >= 0, v2_x, v2_s)

        v3 = tl.load(x_row + t64, mask=mask_2d, other=0.0).to(tl.float32)

        acc = v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3

    if HAS_BIAS:
        b = tl.load(b_ptr + c64, mask=mask_c, other=0.0).to(tl.float32)[:, None]
        acc = acc + b
    if APPLY_SILU:
        acc = acc * tl.sigmoid(acc)

    out_row = out_ptr + c64[:, None] * L64 + t64
    tl.store(out_row, acc.to(out_ptr.dtype.element_ty), mask=mask_2d)


@triton.jit
def _causal_conv1d_w4_strided_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    s_ptr,
    out_ptr,
    C,
    L,
    stride_xc,
    stride_xl,
    stride_wc,
    stride_wk,
    stride_sc,
    stride_sk,
    stride_oc,
    stride_ol,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    c64 = offs_c.to(tl.int64)

    t_start = pid_t * BLOCK_T
    offs_t = t_start + tl.arange(0, BLOCK_T)
    mask_t = offs_t < L
    mask_2d = mask_c[:, None] & mask_t[None, :]

    w_base = w_ptr + c64 * stride_wc
    w0 = tl.load(w_base, mask=mask_c, other=0.0).to(tl.float32)[:, None]
    w1 = tl.load(w_base + stride_wk, mask=mask_c, other=0.0).to(tl.float32)[:, None]
    w2 = tl.load(w_base + 2 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)[:, None]
    w3 = tl.load(w_base + 3 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)[:, None]

    x_row = x_ptr + c64[:, None] * stride_xc
    t64 = offs_t.to(tl.int64)[None, :]

    if pid_t > 0:
        x0 = tl.load(x_row + (t64 - 3) * stride_xl, mask=mask_2d, other=0.0).to(tl.float32)
        x1 = tl.load(x_row + (t64 - 2) * stride_xl, mask=mask_2d, other=0.0).to(tl.float32)
        x2 = tl.load(x_row + (t64 - 1) * stride_xl, mask=mask_2d, other=0.0).to(tl.float32)
        x3 = tl.load(x_row + t64 * stride_xl, mask=mask_2d, other=0.0).to(tl.float32)
        acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
    else:
        s_row = s_ptr + c64[:, None] * stride_sc

        p0 = t64 - 3
        m0_x = mask_2d & (p0 >= 0)
        m0_s = mask_2d & (p0 < 0)
        v0_x = tl.load(x_row + tl.maximum(p0, 0) * stride_xl, mask=m0_x, other=0.0).to(tl.float32)
        v0_s = tl.load(s_row + tl.maximum(p0 + 3, 0) * stride_sk, mask=m0_s, other=0.0).to(tl.float32)
        v0 = tl.where(p0 >= 0, v0_x, v0_s)

        p1 = t64 - 2
        m1_x = mask_2d & (p1 >= 0)
        m1_s = mask_2d & (p1 < 0)
        v1_x = tl.load(x_row + tl.maximum(p1, 0) * stride_xl, mask=m1_x, other=0.0).to(tl.float32)
        v1_s = tl.load(s_row + tl.maximum(p1 + 3, 0) * stride_sk, mask=m1_s, other=0.0).to(tl.float32)
        v1 = tl.where(p1 >= 0, v1_x, v1_s)

        p2 = t64 - 1
        m2_x = mask_2d & (p2 >= 0)
        m2_s = mask_2d & (p2 < 0)
        v2_x = tl.load(x_row + tl.maximum(p2, 0) * stride_xl, mask=m2_x, other=0.0).to(tl.float32)
        v2_s = tl.load(s_row + tl.maximum(p2 + 3, 0) * stride_sk, mask=m2_s, other=0.0).to(tl.float32)
        v2 = tl.where(p2 >= 0, v2_x, v2_s)

        v3 = tl.load(x_row + t64 * stride_xl, mask=mask_2d, other=0.0).to(tl.float32)

        acc = v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3

    if HAS_BIAS:
        b = tl.load(b_ptr + c64, mask=mask_c, other=0.0).to(tl.float32)[:, None]
        acc = acc + b
    if APPLY_SILU:
        acc = acc * tl.sigmoid(acc)

    out_row = out_ptr + c64[:, None] * stride_oc + t64 * stride_ol
    tl.store(out_row, acc.to(out_ptr.dtype.element_ty), mask=mask_2d)


_DECODE_KERNEL_CACHE = {}
_PREFILL_KERNEL_CACHE = {}


class Model(nn.Module):

    def __init__(self, activation: str | None = 'silu') -> None:
        super().__init__()
        self.activation = activation

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        initial_state: torch.Tensor,
    ) -> torch.Tensor:
        act = self.activation
        if act == 'silu' or act == 'swish':
            apply_silu = True
        elif act is None:
            apply_silu = False
        else:
            raise ValueError(f'unsupported activation: {act}')

        C, L = x.shape
        W = weight.shape[1]

        if (
            x.is_cuda
            and W == 4
            and L >= 1
            and initial_state.ndim == 3
            and initial_state.shape[0] == 1
            and initial_state.shape[1] == C
            and initial_state.shape[2] >= 3
        ):
            out = torch.empty_like(x)
            has_bias = bias is not None
            b_ptr = bias if has_bias else x

            # Fast path: contiguous, 16B-aligned tensors, exact state width 3
            if (
                initial_state.shape[2] == 3
                and x.is_contiguous()
                and weight.is_contiguous()
                and initial_state.is_contiguous()
                and (not has_bias or bias.is_contiguous())
                and x.dtype == weight.dtype == initial_state.dtype == b_ptr.dtype
                and (x.data_ptr() & 15) == 0
                and (weight.data_ptr() & 15) == 0
                and (initial_state.data_ptr() & 15) == 0
                and (b_ptr.data_ptr() & 15) == 0
                and (out.data_ptr() & 15) == 0
            ):
                dev_idx = x.device.index
                if L == 1:
                    BLOCK_C = 128
                    grid_x = (C + BLOCK_C - 1) // BLOCK_C
                    key = (x.dtype, dev_idx, has_bias, apply_silu, BLOCK_C)
                    ck = _DECODE_KERNEL_CACHE.get(key)
                    if ck is None:
                        ck = _causal_conv1d_decode_w4_contig_kernel[(grid_x,)](
                            x,
                            weight,
                            b_ptr,
                            initial_state,
                            out,
                            C,
                            HAS_BIAS=has_bias,
                            APPLY_SILU=apply_silu,
                            BLOCK_C=BLOCK_C,
                            num_warps=4,
                        )
                        _DECODE_KERNEL_CACHE[key] = ck
                    else:
                        stream = triton.runtime.driver.active.get_current_stream(dev_idx)
                        ck.run(
                            grid_x,
                            1,
                            1,
                            stream,
                            ck.function,
                            ck.packed_metadata,
                            None,
                            None,
                            None,
                            x.data_ptr(),
                            weight.data_ptr(),
                            b_ptr.data_ptr(),
                            initial_state.data_ptr(),
                            out.data_ptr(),
                            C,
                        )
                    return out

                BLOCK_C = 4
                BLOCK_T = 256 if L >= 256 else 128
                grid_x = (L + BLOCK_T - 1) // BLOCK_T
                grid_y = (C + BLOCK_C - 1) // BLOCK_C
                key = (x.dtype, dev_idx, has_bias, apply_silu, BLOCK_C, BLOCK_T)
                ck = _PREFILL_KERNEL_CACHE.get(key)
                if ck is None:
                    ck = _causal_conv1d_w4_contig_kernel[(grid_x, grid_y)](
                        x,
                        weight,
                        b_ptr,
                        initial_state,
                        out,
                        C,
                        L,
                        HAS_BIAS=has_bias,
                        APPLY_SILU=apply_silu,
                        BLOCK_C=BLOCK_C,
                        BLOCK_T=BLOCK_T,
                        num_warps=4,
                    )
                    _PREFILL_KERNEL_CACHE[key] = ck
                else:
                    stream = triton.runtime.driver.active.get_current_stream(dev_idx)
                    ck.run(
                        grid_x,
                        grid_y,
                        1,
                        stream,
                        ck.function,
                        ck.packed_metadata,
                        None,
                        None,
                        None,
                        x.data_ptr(),
                        weight.data_ptr(),
                        b_ptr.data_ptr(),
                        initial_state.data_ptr(),
                        out.data_ptr(),
                        C,
                        L,
                    )
                return out

            if not has_bias or bias.is_contiguous():
                state = initial_state[0, :, -3:]
                BLOCK_C = 4
                BLOCK_T = 256 if L >= 256 else 128
                grid = (triton.cdiv(L, BLOCK_T), triton.cdiv(C, BLOCK_C))
                _causal_conv1d_w4_strided_kernel[grid](
                    x,
                    weight,
                    b_ptr,
                    state,
                    out,
                    C,
                    L,
                    x.stride(0),
                    x.stride(1),
                    weight.stride(0),
                    weight.stride(1),
                    state.stride(0),
                    state.stride(1),
                    out.stride(0),
                    out.stride(1),
                    HAS_BIAS=has_bias,
                    APPLY_SILU=apply_silu,
                    BLOCK_C=BLOCK_C,
                    BLOCK_T=BLOCK_T,
                    num_warps=4,
                )
                return out

        dtype = x.dtype
        seq = x.unsqueeze(0).to(weight.dtype)
        state = initial_state.to(weight.dtype)
        seq_with_state = torch.cat([state[:, :, -(W - 1):], seq], dim=-1)
        out = F.conv1d(seq_with_state, weight.unsqueeze(1), bias, groups=weight.shape[0])
        out = out[:, :, -x.shape[-1]:]
        if apply_silu:
            out = F.silu(out)
        return out.squeeze(0).to(dtype)
