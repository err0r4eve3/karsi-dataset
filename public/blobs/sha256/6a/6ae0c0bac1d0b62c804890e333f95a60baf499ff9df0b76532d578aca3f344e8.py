import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_qk_rmsnorm_kernel(
    x_ptr, qw_ptr, kw_ptr, out_ptr,
    stride_x0, stride_out0,
    HEAD_NUM: tl.constexpr,
    KV_HEAD_NUM: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    SEGS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // SEGS
    seg = pid - token * SEGS
    offs = tl.arange(0, BLOCK)
    x_row = x_ptr + token * stride_x0 + seg * D
    o_row = out_ptr + token * stride_out0 + seg * D
    if BLOCK == D:
        x = tl.load(x_row + offs).to(tl.float32)
        if seg < HEAD_NUM:
            w = tl.load(qw_ptr + offs)
            r = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
            y = (x * r).to(tl.float16) * w
            tl.store(o_row + offs, y)
        elif seg < HEAD_NUM + KV_HEAD_NUM:
            w = tl.load(kw_ptr + offs)
            r = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
            y = (x * r).to(tl.float16) * w
            tl.store(o_row + offs, y)
        else:
            tl.store(o_row + offs, x.to(tl.float16))
    else:
        mask = offs < D
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        if seg < HEAD_NUM:
            w = tl.load(qw_ptr + offs, mask=mask, other=0.0)
            r = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
            tl.store(o_row + offs, (x * r).to(tl.float16) * w, mask=mask)
        elif seg < HEAD_NUM + KV_HEAD_NUM:
            w = tl.load(kw_ptr + offs, mask=mask, other=0.0)
            r = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
            tl.store(o_row + offs, (x * r).to(tl.float16) * w, mask=mask)
        else:
            tl.store(o_row + offs, x.to(tl.float16), mask=mask)


class Model(nn.Module):

    def __init__(self, head_num: int, kv_head_num: int, size_per_head: int=128, eps: float=1e-06) -> None:
        super().__init__()
        self.head_num = head_num
        self.kv_head_num = kv_head_num
        self.size_per_head = size_per_head
        self.eps = eps
        self.q_size = head_num * size_per_head
        self.kv_size = kv_head_num * size_per_head
        self.segs = head_num + 2 * kv_head_num

    def forward(self, hidden_states: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(hidden_states)
        n_tokens = hidden_states.shape[0]
        grid = (n_tokens * self.segs,)
        _fused_qk_rmsnorm_kernel[grid](
            hidden_states, q_weight, k_weight, out,
            hidden_states.stride(0), out.stride(0),
            HEAD_NUM=self.head_num,
            KV_HEAD_NUM=self.kv_head_num,
            D=self.size_per_head,
            EPS=self.eps,
            SEGS=self.segs,
            BLOCK=triton.next_power_of_2(self.size_per_head),
            num_warps=1,
        )
        return out
