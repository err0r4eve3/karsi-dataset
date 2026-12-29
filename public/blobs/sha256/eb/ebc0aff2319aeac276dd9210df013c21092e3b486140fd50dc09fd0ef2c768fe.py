import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_qk_rmsnorm_cat_kernel(
    hidden_ptr, qw_ptr, kw_ptr, out_ptr,
    stride_h_t, stride_h_d, stride_qw, stride_kw,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BH: tl.constexpr,
    HN: tl.constexpr,
    KV: tl.constexpr,
    NB: tl.constexpr,
    NBLK: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid // NBLK
    blk = pid % NBLK
    rows = blk * BH + tl.arange(0, BH)
    rmask = rows < NB
    d = tl.arange(0, BLOCK_D)
    cols = rows[:, None] * D + d[None, :]
    if BLOCK_D == D:
        m2 = rmask[:, None]
        qw = tl.load(qw_ptr + d * stride_qw)
        kw = tl.load(kw_ptr + d * stride_kw)
    else:
        dm = d < D
        m2 = rmask[:, None] & dm[None, :]
        qw = tl.load(qw_ptr + d * stride_qw, mask=dm, other=0.0)
        kw = tl.load(kw_ptr + d * stride_kw, mask=dm, other=0.0)
    x = tl.load(hidden_ptr + t * stride_h_t + cols * stride_h_d, mask=m2, other=0.0)
    is_q = rows < HN
    is_k = (rows >= HN) & (rows < HN + KV)
    w = tl.where(is_q[:, None], qw[None, :], tl.where(is_k[:, None], kw[None, :], 0.0)).to(tl.float32)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, axis=1) / D
    r = tl.rsqrt(var + EPS)
    norm = (xf * r[:, None] * w).to(x.dtype)
    y = tl.where((is_q | is_k)[:, None], norm, x)
    out_ptrs = out_ptr + t * (NB * D) + cols
    tl.store(out_ptrs, y, mask=m2)

class Model(nn.Module):

    def __init__(self, head_num: int, kv_head_num: int, size_per_head: int=128, eps: float=1e-06) -> None:
        super().__init__()
        self.head_num = head_num
        self.kv_head_num = kv_head_num
        self.size_per_head = size_per_head
        self.eps = eps
        self.q_size = head_num * size_per_head
        self.kv_size = kv_head_num * size_per_head

    def _rmsnorm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return weight * x.to(input_dtype)

    def forward(self, hidden_states: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor) -> torch.Tensor:
        D = self.size_per_head
        T = hidden_states.shape[0]
        nb = self.head_num + 2 * self.kv_head_num
        bh = 4
        nblk = (nb + bh - 1) // bh
        out = torch.empty(hidden_states.shape, dtype=hidden_states.dtype, device=hidden_states.device)
        _fused_qk_rmsnorm_cat_kernel[(T * nblk,)](
            hidden_states, q_weight, k_weight, out,
            hidden_states.stride(0), hidden_states.stride(1),
            q_weight.stride(0), k_weight.stride(0),
            D=D,
            BLOCK_D=triton.next_power_of_2(D),
            BH=bh,
            HN=self.head_num,
            KV=self.kv_head_num,
            NB=nb,
            NBLK=nblk,
            EPS=float(self.eps),
            num_warps=4,
            num_stages=1,
        )
        return out
