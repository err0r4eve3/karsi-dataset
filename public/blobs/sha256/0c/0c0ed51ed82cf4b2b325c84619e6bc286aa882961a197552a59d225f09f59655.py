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


@triton.jit(do_not_specialize=("C", "L", "N"))
def _causal_conv1d_flat_w4_i32_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    s_ptr,
    out_ptr,
    C,
    L,
    N,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Requires contiguous (C, L) with L >= BLOCK and N = C * L <= INT32_MAX - BLOCK.
    pid = tl.program_id(0)
    idx_start = pid * BLOCK
    c0 = idx_start // L
    t0 = idx_start - c0 * L

    offs = tl.arange(0, BLOCK)
    idx = idx_start + offs

    wb0 = w_ptr + c0 * 4
    w0_a = tl.load(wb0).to(tl.float32)
    w1_a = tl.load(wb0 + 1).to(tl.float32)
    w2_a = tl.load(wb0 + 2).to(tl.float32)
    w3_a = tl.load(wb0 + 3).to(tl.float32)

    if (t0 >= 3) and (t0 + BLOCK <= L):
        x3 = tl.load(x_ptr + idx).to(tl.float32)
        x2 = tl.load(x_ptr + (idx - 1)).to(tl.float32)
        x1 = tl.load(x_ptr + (idx - 2)).to(tl.float32)
        x0 = tl.load(x_ptr + (idx - 3)).to(tl.float32)

        acc = x0 * w0_a + x1 * w1_a + x2 * w2_a + x3 * w3_a
        if HAS_BIAS:
            acc = acc + tl.load(b_ptr + c0).to(tl.float32)
        if APPLY_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + idx, acc.to(out_ptr.dtype.element_ty))
    else:
        mask = idx < N
        t_raw = t0 + offs
        in_next = t_raw >= L
        t = tl.where(in_next, t_raw - L, t_raw)

        c1 = tl.minimum(c0 + 1, C - 1)
        wb1 = w_ptr + c1 * 4
        w0 = tl.where(in_next, tl.load(wb1).to(tl.float32), w0_a)
        w1 = tl.where(in_next, tl.load(wb1 + 1).to(tl.float32), w1_a)
        w2 = tl.where(in_next, tl.load(wb1 + 2).to(tl.float32), w2_a)
        w3 = tl.where(in_next, tl.load(wb1 + 3).to(tl.float32), w3_a)

        c_elem = tl.where(in_next, c1, c0)
        s_base = s_ptr + c_elem * 3
        p0 = tl.where(t < 3, s_base + t, x_ptr + (idx - 3))
        p1 = tl.where(t < 2, s_base + (t + 1), x_ptr + (idx - 2))
        p2 = tl.where(t < 1, s_base + (t + 2), x_ptr + (idx - 1))

        x0 = tl.load(p0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(p1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(p2, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)

        acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
        if HAS_BIAS:
            b_a = tl.load(b_ptr + c0).to(tl.float32)
            b_b = tl.load(b_ptr + c1).to(tl.float32)
            acc = acc + tl.where(in_next, b_b, b_a)
        if APPLY_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + idx, acc.to(out_ptr.dtype.element_ty), mask=mask)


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
    else:
        s_row = s_ptr + c64[:, None] * stride_sc
        p0 = tl.where(t64 < 3, s_row + t64 * stride_sk, x_row + (t64 - 3) * stride_xl)
        p1 = tl.where(t64 < 2, s_row + (t64 + 1) * stride_sk, x_row + (t64 - 2) * stride_xl)
        p2 = tl.where(t64 < 1, s_row + (t64 + 2) * stride_sk, x_row + (t64 - 1) * stride_xl)
        x0 = tl.load(p0, mask=mask_2d, other=0.0).to(tl.float32)
        x1 = tl.load(p1, mask=mask_2d, other=0.0).to(tl.float32)
        x2 = tl.load(p2, mask=mask_2d, other=0.0).to(tl.float32)
        x3 = tl.load(x_row + t64 * stride_xl, mask=mask_2d, other=0.0).to(tl.float32)

    acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
    if HAS_BIAS:
        b = tl.load(b_ptr + c64, mask=mask_c, other=0.0).to(tl.float32)[:, None]
        acc = acc + b
    if APPLY_SILU:
        acc = acc * tl.sigmoid(acc)

    out_row = out_ptr + c64[:, None] * stride_oc + t64 * stride_ol
    tl.store(out_row, acc.to(out_ptr.dtype.element_ty), mask=mask_2d)


_DECODE_CACHE = {}
_FLAT_CACHE = {}
_get_current_stream = triton.runtime.driver.active.get_current_stream


class Model(nn.Module):

    def __init__(self, activation: str | None = 'silu') -> None:
        super().__init__()
        self.activation = activation
        if activation == 'silu' or activation == 'swish':
            self._apply_silu = True
        elif activation is None:
            self._apply_silu = False
        else:
            self._apply_silu = None

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        initial_state: torch.Tensor,
    ) -> torch.Tensor:
        apply_silu = self._apply_silu
        if apply_silu is None:
            raise ValueError(f'unsupported activation: {self.activation}')

        C, L = x.shape
        W = weight.shape[1]

        if (
            W == 4
            and x.is_cuda
            and initial_state.shape == (1, C, 3)
            and x.is_contiguous()
            and weight.is_contiguous()
            and initial_state.is_contiguous()
        ):
            has_bias = bias is not None
            b_ptr = bias if has_bias else x
            if (
                (not has_bias or bias.is_contiguous())
                and x.dtype == weight.dtype == initial_state.dtype == b_ptr.dtype
            ):
                out = torch.empty_like(x)
                xp = x.data_ptr()
                wp = weight.data_ptr()
                bp = b_ptr.data_ptr()
                sp = initial_state.data_ptr()
                op = out.data_ptr()
                if ((xp | wp | bp | sp | op) & 15) == 0:
                    dev_idx = x.device.index
                    if L == 1:
                        BLOCK_C = 128
                        grid_x = (C + 127) >> 7
                        key = (x.dtype, dev_idx, has_bias, apply_silu)
                        entry = _DECODE_CACHE.get(key)
                        if entry is None:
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
                            _DECODE_CACHE[key] = (ck.run, ck.function, ck.packed_metadata)
                        else:
                            run_fn, cu_fn, meta = entry
                            run_fn(
                                grid_x,
                                1,
                                1,
                                _get_current_stream(dev_idx),
                                cu_fn,
                                meta,
                                None,
                                None,
                                None,
                                xp,
                                wp,
                                bp,
                                sp,
                                op,
                                C,
                            )
                        return out

                    N = C * L
                    if L >= 128 and N <= 0x7FFFFC00:
                        if L >= 512:
                            BLOCK = 512
                            num_warps = 8 if (N * x.element_size() >= 80 * 1024 * 1024) else 4
                        elif L >= 256:
                            BLOCK = 256
                            num_warps = 4
                        else:
                            BLOCK = 128
                            num_warps = 2
                        grid_x = (N + BLOCK - 1) // BLOCK
                        key = (x.dtype, dev_idx, has_bias, apply_silu, BLOCK, num_warps)
                        entry = _FLAT_CACHE.get(key)
                        if entry is None:
                            ck = _causal_conv1d_flat_w4_i32_kernel[(grid_x,)](
                                x,
                                weight,
                                b_ptr,
                                initial_state,
                                out,
                                C,
                                L,
                                N,
                                HAS_BIAS=has_bias,
                                APPLY_SILU=apply_silu,
                                BLOCK=BLOCK,
                                num_warps=num_warps,
                                num_stages=3,
                            )
                            _FLAT_CACHE[key] = (ck.run, ck.function, ck.packed_metadata)
                        else:
                            run_fn, cu_fn, meta = entry
                            run_fn(
                                grid_x,
                                1,
                                1,
                                _get_current_stream(dev_idx),
                                cu_fn,
                                meta,
                                None,
                                None,
                                None,
                                xp,
                                wp,
                                bp,
                                sp,
                                op,
                                C,
                                L,
                                N,
                            )
                        return out

        if (
            x.is_cuda
            and W == 4
            and L >= 1
            and initial_state.ndim == 3
            and initial_state.shape[0] == 1
            and initial_state.shape[1] == C
            and initial_state.shape[2] >= 3
            and (bias is None or bias.is_contiguous())
        ):
            out = torch.empty_like(x)
            state = initial_state[0, :, -3:]
            has_bias = bias is not None
            b_ptr = bias if has_bias else x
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
