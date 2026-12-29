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
    GROUPS: tl.constexpr,
    ROWS_PER: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // GROUPS
    group = pid - token * GROUPS
    rows = group * ROWS_PER + tl.arange(0, ROWS_PER)
    cols = tl.arange(0, BLOCK_D)
    cmask = cols < D
    mask = (rows < SEGS)[:, None] & cmask[None, :]
    x_ptrs = x_ptr + token * stride_x0 + rows[:, None] * D + cols[None, :]
    o_ptrs = out_ptr + token * stride_out0 + rows[:, None] * D + cols[None, :]
    xh = tl.load(x_ptrs, mask=mask, other=0.0)
    x = xh.to(tl.float32)
    qw = tl.load(qw_ptr + cols, mask=cmask, other=0.0)
    kw = tl.load(kw_ptr + cols, mask=cmask, other=0.0)
    r = tl.rsqrt(tl.sum(x * x, axis=1) / D + EPS)
    w = tl.where((rows < HEAD_NUM)[:, None], qw[None, :], kw[None, :])
    y = (x * r[:, None]).to(tl.float16) * w
    y = tl.where((rows < HEAD_NUM + KV_HEAD_NUM)[:, None], y, xh)
    tl.store(o_ptrs, y, mask=mask)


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
        rows_per = 8
        groups = (self.segs + rows_per - 1) // rows_per
        _fused_qk_rmsnorm_kernel[(n_tokens * groups,)](
            hidden_states, q_weight, k_weight, out,
            hidden_states.stride(0), out.stride(0),
            HEAD_NUM=self.head_num,
            KV_HEAD_NUM=self.kv_head_num,
            D=self.size_per_head,
            EPS=self.eps,
            SEGS=self.segs,
            GROUPS=groups,
            ROWS_PER=rows_per,
            BLOCK_D=triton.next_power_of_2(self.size_per_head),
            num_warps=4,
        )
        return out
