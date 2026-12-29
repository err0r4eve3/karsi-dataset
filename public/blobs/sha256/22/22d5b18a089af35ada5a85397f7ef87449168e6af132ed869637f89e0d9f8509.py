import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_qk_rmsnorm_kernel(
    x_ptr,
    qw_ptr,
    kw_ptr,
    out_ptr,
    stride_m,
    eps,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // TOTAL_HEADS
    hid = pid % TOTAL_HEADS

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < HEAD_DIM
    base_off = row * stride_m + hid * HEAD_DIM + d_offs

    if hid >= HQ + HKV:
        v = tl.load(x_ptr + base_off, mask=d_mask, other=0.0)
        tl.store(out_ptr + base_off, v, mask=d_mask)
        return

    x = tl.load(x_ptr + base_off, mask=d_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / HEAD_DIM
    rstd = tl.rsqrt(var + eps)
    norm_cast = (x * rstd).to(out_ptr.dtype.element_ty)

    w_ptr = tl.where(hid < HQ, qw_ptr, kw_ptr)
    w = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0)
    tl.store(out_ptr + base_off, w * norm_cast, mask=d_mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class Model(nn.Module):
    def __init__(self, head_num: int, kv_head_num: int, size_per_head: int = 128, eps: float = 1e-6) -> None:
        super().__init__()
        self.head_num = int(head_num)
        self.kv_head_num = int(kv_head_num)
        self.size_per_head = int(size_per_head)
        self.eps = float(eps)
        self.total_heads = self.head_num + 2 * self.kv_head_num
        self.total_dim = self.total_heads * self.size_per_head
        self.block_d = _next_pow2(max(32, self.size_per_head))
        self.n_warps = 1 if self.block_d <= 128 else 2

    def forward(
        self, hidden_states: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor
    ) -> torch.Tensor:
        x_in = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        out = torch.empty_like(x_in)
        rows = x_in.numel() // self.total_dim
        if rows == 0:
            return out
        x2d = x_in.view(rows, self.total_dim)
        out2d = out.view(rows, self.total_dim)
        _fused_qk_rmsnorm_kernel[(rows * self.total_heads,)](
            x2d,
            q_weight,
            k_weight,
            out2d,
            x2d.stride(0),
            self.eps,
            HQ=self.head_num,
            HKV=self.kv_head_num,
            TOTAL_HEADS=self.total_heads,
            HEAD_DIM=self.size_per_head,
            BLOCK_D=self.block_d,
            num_warps=self.n_warps,
        )
        return out
