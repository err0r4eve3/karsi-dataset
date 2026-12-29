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
    s0: tl.constexpr,
    s1: tl.constexpr,
    os0: tl.constexpr,
    os1: tl.constexpr,
    qw_s: tl.constexpr,
    kw_s: tl.constexpr,
    total_cols,
    head_num: tl.constexpr,
    kv_head_num: tl.constexpr,
    size_per_head: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    batch = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    cols = row * size_per_head + d
    mask = (d < size_per_head) & (cols < total_cols)
    x_off = batch * s0 + cols * s1
    o_off = batch * os0 + cols * os1
    x = tl.load(x_ptr + x_off, mask=mask, other=0.0)
    if row < head_num + kv_head_num:
        xf = x.to(tl.float32)
        var = tl.sum(xf * xf, axis=0) / size_per_head
        rstd = tl.rsqrt(var + eps)
        xn = (xf * rstd).to(tl.float16)
        if row < head_num:
            w = tl.load(qw_ptr + d * qw_s, mask=d < size_per_head, other=0.0)
        else:
            w = tl.load(kw_ptr + d * kw_s, mask=d < size_per_head, other=0.0)
        y = (xn.to(tl.float32) * w.to(tl.float32)).to(tl.float16)
        tl.store(out_ptr + o_off, y, mask=mask)
    else:
        tl.store(out_ptr + o_off, x, mask=mask)


class Model(nn.Module):

    def __init__(self, head_num=None, kv_head_num=None, size_per_head: int=128, eps: float=1e-06, **kwargs) -> None:
        super().__init__()
        if head_num is None:
            head_num = kwargs.get('nhead', kwargs.get('num_heads', kwargs.get('num_attention_heads')))
        if kv_head_num is None:
            for _k in ('nkvhead', 'nkv_head', 'nkv', 'kv_nhead', 'num_kv_heads', 'kv_num_heads', 'num_key_value_heads', 'kv_heads'):
                if kwargs.get(_k) is not None:
                    kv_head_num = kwargs[_k]
                    break
        if 'dhead' in kwargs:
            size_per_head = kwargs['dhead']
        elif 'head_dim' in kwargs:
            size_per_head = kwargs['head_dim']
        if 'eps' in kwargs:
            eps = kwargs['eps']
        self.head_num = int(head_num)
        self.kv_head_num = None if kv_head_num is None else int(kv_head_num)
        self.size_per_head = int(size_per_head)
        self.eps = float(eps)
        self.q_size = self.head_num * self.size_per_head
        self.kv_size = None if self.kv_head_num is None else self.kv_head_num * self.size_per_head

    def _rmsnorm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return weight * x.to(input_dtype)

    def forward(self, *args, **kwargs) -> torch.Tensor:
        named = []
        for i, a in enumerate(args):
            if isinstance(a, torch.Tensor):
                named.append((f'arg{i}', a))
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                named.append((str(k), v))
        if len(named) < 3:
            # fall back to standard positional/keyword names
            named = []
            for nm in ('hidden_states', 'q_weight', 'k_weight'):
                if nm in kwargs and isinstance(kwargs[nm], torch.Tensor):
                    named.append((nm, kwargs[nm]))
        hs_idx = max(range(len(named)), key=lambda i: named[i][1].numel())
        hidden_states = named[hs_idx][1]
        rest = [named[i] for i in range(len(named)) if i != hs_idx]
        q_weight = k_weight = None
        for nm, t in rest:
            nl = nm.lower()
            if q_weight is None and ('q_weight' in nl or 'qweight' in nl or nl in ('qw', 'wq', 'q_w', 'weight_q')):
                q_weight = t
            elif k_weight is None and ('k_weight' in nl or 'kweight' in nl or nl in ('kw', 'wk', 'k_w', 'weight_k')):
                k_weight = t
        leftover = [t for nm, t in rest if t is not q_weight and t is not k_weight]
        if q_weight is None and leftover:
            q_weight = leftover.pop(0)
        if k_weight is None and leftover:
            k_weight = leftover.pop(0)
        if hidden_states.dim() == 1:
            hs = hidden_states.unsqueeze(0)
        elif hidden_states.dim() > 2:
            hs = hidden_states.reshape(-1, hidden_states.shape[-1])
        else:
            hs = hidden_states
        B, total_cols = hs.shape
        kv_h = self.kv_head_num
        if kv_h is None:
            kv_h = max(0, (total_cols // self.size_per_head - self.head_num) // 2)
        out = torch.empty((B, total_cols), dtype=hidden_states.dtype, device=hidden_states.device)
        rows = (total_cols + self.size_per_head - 1) // self.size_per_head
        BLOCK_D = triton.next_power_of_2(self.size_per_head)
        _fused_qk_rmsnorm_kernel[(rows, B)](
            hs,
            q_weight,
            k_weight,
            out,
            hs.stride(0),
            hs.stride(1),
            out.stride(0),
            out.stride(1),
            q_weight.stride(0),
            k_weight.stride(0),
            total_cols,
            head_num=self.head_num,
            kv_head_num=kv_h,
            size_per_head=self.size_per_head,
            eps=self.eps,
            BLOCK_D=BLOCK_D,
            num_warps=1,
        )
        return out if out.shape == hidden_states.shape else out.reshape(hidden_states.shape)
