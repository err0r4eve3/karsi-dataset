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
    HN: tl.constexpr,
    KV: tl.constexpr,
    NB: tl.constexpr,
    EPS: tl.constexpr,
):
    idx = tl.program_id(0)
    t = idx // NB
    hb = idx % NB
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    col = hb * D + d
    x = tl.load(hidden_ptr + t * stride_h_t + col * stride_h_d, mask=mask, other=0.0)
    is_q = hb < HN
    is_k = (hb >= HN) & (hb < HN + KV)
    wq = tl.load(qw_ptr + d * stride_qw, mask=mask & is_q, other=0.0)
    wk = tl.load(kw_ptr + d * stride_kw, mask=mask & is_k, other=0.0)
    w = (wq + wk).to(tl.float32)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) / D
    r = tl.rsqrt(var + EPS)
    norm = (xf * r * w).to(x.dtype)
    y = tl.where(is_q | is_k, norm, x)
    out_ptrs = out_ptr + t * (NB * D) + col
    tl.store(out_ptrs, y, mask=mask)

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
        out = torch.empty(hidden_states.shape, dtype=hidden_states.dtype, device=hidden_states.device)
        _fused_qk_rmsnorm_cat_kernel[(T * nb,)](
            hidden_states, q_weight, k_weight, out,
            hidden_states.stride(0), hidden_states.stride(1),
            q_weight.stride(0), k_weight.stride(0),
            D=D,
            BLOCK_D=triton.next_power_of_2(D),
            HN=self.head_num,
            KV=self.kv_head_num,
            NB=nb,
            EPS=float(self.eps),
            num_warps=1,
        )
        return out
