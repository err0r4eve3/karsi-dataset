import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _causal_conv1d_decode_t1_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    state_ptr,
    out_ptr,
    D,
    state_len,
    sx_d,
    sw_d, sw_w,
    ss_d, ss_t,
    so_d,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_SILU: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0).to(tl.int64)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = offs_d < D

    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    state_tail = state_len - (WIDTH - 1)
    for j in tl.static_range(0, WIDTH - 1):
        wj = tl.load(w_ptr + offs_d * sw_d + j * sw_w, mask=d_mask, other=0.0).to(tl.float32)
        sj = tl.load(state_ptr + offs_d * ss_d + (state_tail + j) * ss_t, mask=d_mask, other=0.0).to(tl.float32)
        acc += wj * sj

    w_last = tl.load(w_ptr + offs_d * sw_d + (WIDTH - 1) * sw_w, mask=d_mask, other=0.0).to(tl.float32)
    x0 = tl.load(x_ptr + offs_d * sx_d, mask=d_mask, other=0.0).to(tl.float32)
    acc += w_last * x0

    if USE_SILU:
        acc = acc * tl.sigmoid(acc)
    tl.store(out_ptr + offs_d * so_d, acc.to(out_ptr.dtype.element_ty), mask=d_mask)


@triton.jit
def _causal_conv1d_prefill_2d_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    state_ptr,
    out_ptr,
    D,
    T,
    state_len,
    sx_d, sx_t,
    sw_d, sw_w,
    ss_d, ss_t,
    so_d, so_t,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_SILU: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = offs_d < D
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < T

    acc = tl.zeros([BLOCK_D, BLOCK_T], dtype=tl.float32)
    if HAS_BIAS:
        b_val = tl.load(b_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        acc += b_val[:, None]

    x_rows = x_ptr + offs_d[:, None] * sx_d
    s_rows = state_ptr + offs_d[:, None] * ss_d

    for j in tl.static_range(0, WIDTH):
        w_j = tl.load(w_ptr + offs_d * sw_d + j * sw_w, mask=d_mask, other=0.0).to(tl.float32)
        src_t = t_offs - (WIDTH - 1 - j)
        in_x = d_mask[:, None] & t_mask[None, :] & (src_t[None, :] >= 0)
        in_s = d_mask[:, None] & t_mask[None, :] & (src_t[None, :] < 0)
        xv = tl.load(x_rows + tl.maximum(src_t, 0)[None, :] * sx_t, mask=in_x, other=0.0).to(tl.float32)
        sv = tl.load(s_rows + tl.maximum(state_len + src_t, 0)[None, :] * ss_t, mask=in_s, other=0.0).to(tl.float32)
        acc += w_j[:, None] * (xv + sv)

    if USE_SILU:
        acc = acc * tl.sigmoid(acc)

    tl.store(
        out_ptr + offs_d[:, None] * so_d + t_offs[None, :] * so_t,
        acc.to(out_ptr.dtype.element_ty),
        mask=d_mask[:, None] & t_mask[None, :],
    )


class Model(nn.Module):
    def __init__(self, activation: str | None = "silu") -> None:
        super().__init__()
        self.activation = activation
        if activation not in (None, "silu", "swish"):
            raise ValueError(f"unsupported activation: {activation}")
        self.use_silu = activation in ("silu", "swish")

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        initial_state: torch.Tensor,
    ) -> torch.Tensor:
        dim, token_count = x.shape
        width = weight.shape[1]
        st = initial_state.squeeze(0) if initial_state.ndim == 3 else initial_state
        state_len = st.shape[-1]
        out = torch.empty_like(x)
        b_arg = bias if bias is not None else x

        if token_count == 1:
            block_d = 256
            _causal_conv1d_decode_t1_kernel[(triton.cdiv(dim, block_d),)](
                x, weight, b_arg, st, out,
                dim, state_len,
                x.stride(0),
                weight.stride(0), weight.stride(1),
                st.stride(0), st.stride(1),
                out.stride(0),
                WIDTH=width,
                HAS_BIAS=(bias is not None),
                USE_SILU=self.use_silu,
                BLOCK_D=block_d,
                num_warps=4,
            )
            return out

        if token_count <= 256:
            bd, bt, nw = 4, 128, 4
        else:
            bd, bt, nw = 2, 512, 8

        grid = (triton.cdiv(token_count, bt), triton.cdiv(dim, bd))
        _causal_conv1d_prefill_2d_kernel[grid](
            x, weight, b_arg, st, out,
            dim, token_count, state_len,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            st.stride(0), st.stride(1),
            out.stride(0), out.stride(1),
            WIDTH=width,
            HAS_BIAS=(bias is not None),
            USE_SILU=self.use_silu,
            BLOCK_D=bd,
            BLOCK_T=bt,
            num_warps=nw,
        )
        return out
