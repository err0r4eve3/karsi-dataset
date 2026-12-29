import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_qk_rmsnorm_kernel(
    x_ptr, qw_ptr, kw_ptr, out_ptr,
    rows_per_batch, q_rows, k_rows,
    stride_x0, stride_x1, stride_o0,
    stride_qw, stride_kw,
    eps,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid % rows_per_batch
    b = pid // rows_per_batch
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    x_off = b * stride_x0 + h * (D * stride_x1) + cols * stride_x1
    o_off = b * stride_o0 + h * D + cols
    if h < q_rows:
        x = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(qw_ptr + cols * stride_qw, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        y = x * tl.rsqrt(var + eps) * w
        tl.store(out_ptr + o_off, y.to(tl.float16), mask=mask)
    elif h < q_rows + k_rows:
        x = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(kw_ptr + cols * stride_kw, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        y = x * tl.rsqrt(var + eps) * w
        tl.store(out_ptr + o_off, y.to(tl.float16), mask=mask)
    else:
        x16 = tl.load(x_ptr + x_off, mask=mask, other=0.0)
        tl.store(out_ptr + o_off, x16, mask=mask)


class Model(nn.Module):

    def __init__(self, head_num=None, kv_head_num=None, size_per_head=128, eps: float=1e-06, **kwargs) -> None:
        super().__init__()
        if head_num is None:
            head_num = kwargs.get('nhead', kwargs.get('num_heads', kwargs.get('num_attention_heads', 1)))
        if kv_head_num is None:
            kv_head_num = kwargs.get('nhead_kv', kwargs.get('num_kv_heads', kwargs.get('num_key_value_heads', None)))
        if 'head_dim' in kwargs:
            size_per_head = kwargs['head_dim']
        if 'rms_norm_eps' in kwargs:
            eps = kwargs['rms_norm_eps']
        self.head_num = head_num
        self.kv_head_num = kv_head_num
        self.size_per_head = size_per_head
        self.eps = eps
        self.q_size = head_num * size_per_head
        self.kv_size = None if kv_head_num is None else kv_head_num * size_per_head

    def forward(self, hidden_states: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor) -> torch.Tensor:
        D = self.size_per_head
        shape = hidden_states.shape
        N = shape[-1]
        rows_per_batch = N // D
        q_rows = self.head_num
        if self.kv_size is not None:
            k_rows = self.kv_size // D
        else:
            k_rows = (rows_per_batch - q_rows) // 2
        out = torch.empty(shape, dtype=hidden_states.dtype, device=hidden_states.device)
        n_rows = hidden_states.numel() // D
        BLOCK_D = triton.next_power_of_2(D)
        _fused_qk_rmsnorm_kernel[(n_rows,)](
            hidden_states, q_weight, k_weight, out,
            rows_per_batch, q_rows, k_rows,
            hidden_states.stride(0), hidden_states.stride(-1), out.stride(0),
            q_weight.stride(0), k_weight.stride(0),
            self.eps,
            D=D, BLOCK_D=BLOCK_D,
            num_warps=1,
        )
        return out
