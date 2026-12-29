import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _causal_conv1d_v1_kernel(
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
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    if pid_d >= D:
        return

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < T

    acc = tl.zeros([BLOCK_T], dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(b_ptr + pid_d).to(tl.float32)

    x_row = x_ptr + pid_d * sx_d
    s_row = state_ptr + pid_d * ss_d
    w_row = w_ptr + pid_d * sw_d

    for j in tl.static_range(0, WIDTH):
        w_j = tl.load(w_row + j * sw_w).to(tl.float32)
        src_t = t_offs - (WIDTH - 1 - j)
        in_x = (src_t >= 0) & t_mask
        in_s = (src_t < 0) & t_mask
        xv = tl.load(x_row + tl.maximum(src_t, 0) * sx_t, mask=in_x, other=0.0).to(tl.float32)
        sv = tl.load(s_row + tl.maximum(state_len + src_t, 0) * ss_t, mask=in_s, other=0.0).to(tl.float32)
        acc += w_j * (xv + sv)

    if USE_SILU:
        acc = acc * tl.sigmoid(acc)

    tl.store(out_ptr + pid_d * so_d + t_offs * so_t, acc.to(out_ptr.dtype.element_ty), mask=t_mask)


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

        block_t = 64 if token_count <= 64 else 256
        nw = 2 if block_t == 64 else 4
        grid = (triton.cdiv(token_count, block_t), dim)
        _causal_conv1d_v1_kernel[grid](
            x, weight, bias if bias is not None else x, st, out,
            dim, token_count, state_len,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            st.stride(0), st.stride(1),
            out.stride(0), out.stride(1),
            WIDTH=width,
            HAS_BIAS=(bias is not None),
            USE_SILU=self.use_silu,
            BLOCK_T=block_t,
            num_warps=nw,
        )
        return out
