import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_qkv_rope_kernel(
    qkv_ptr,
    pos_ptr,
    bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    s_row,
    s_col,
    s_pos,
    s_brow,
    s_bcol,
    n: tl.constexpr,
    kv_n: tl.constexpr,
    head_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    half_r: tl.constexpr,
    log2_base: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    total = n + 2 * kv_n

    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    row_base = b.to(tl.int64) * s_row
    x = tl.load(qkv_ptr + row_base + offs.to(tl.int64) * s_col, mask=mask, other=0.0)
    if HAS_BIAS:
        bias = tl.load(
            bias_ptr + b.to(tl.int64) * s_brow + offs.to(tl.int64) * s_bcol,
            mask=mask,
            other=0.0,
        )
        x = (x.to(tl.float32) + bias.to(tl.float32)).to(qkv_ptr.dtype.element_ty)
    xf = x.to(tl.float32)

    is_q = offs < n
    is_k = (offs >= n) & (offs < n + kv_n)
    is_v = offs >= n + kv_n
    lc = tl.where(is_q, offs, offs - n)
    d = lc % head_dim
    is_rope = (is_q | is_k) & (d < rope_dim)

    d_safe = tl.where(is_rope, d, 0)
    j = d_safe % half_r
    pos = tl.load(pos_ptr + b.to(tl.int64) * s_pos).to(tl.float32)
    angle = pos * tl.exp2((-2.0 / rope_dim) * log2_base * j.to(tl.float32))
    c = tl.cos(angle)
    s = tl.sin(angle)

    lc_p = tl.where(d_safe < half_r, lc + half_r, lc - half_r)
    partner_off = tl.where(is_q, lc_p, n + lc_p)
    p_mask = is_rope & (partner_off >= 0) & (partner_off < total)
    p = tl.load(
        qkv_ptr + row_base + partner_off.to(tl.int64) * s_col,
        mask=p_mask,
        other=0.0,
    ).to(tl.float32)
    sign = tl.where(d_safe < half_r, -1.0, 1.0)
    rot = xf * c + sign * p * s
    res = tl.where(is_rope, rot, xf).to(qkv_ptr.dtype.element_ty)

    b64 = b.to(tl.int64)
    tl.store(q_ptr + b64 * n + offs, res, mask=mask & is_q)
    tl.store(k_ptr + b64 * kv_n + (offs - n), res, mask=mask & is_k)
    tl.store(v_ptr + b64 * kv_n + (offs - n - kv_n), res, mask=mask & is_v)


class Model(nn.Module):

    def __init__(self, num_heads=None, num_kv_heads=None, head_dim=None, rope_dim=None, rope_base=10000.0, **kwargs) -> None:
        super().__init__()
        if num_heads is None:
            num_heads = kwargs.pop('nhead', kwargs.pop('n_heads', kwargs.pop('num_head', None)))
        if num_kv_heads is None:
            num_kv_heads = kwargs.pop('n_head_kv', kwargs.pop('n_kv_heads', kwargs.pop('num_kv_head', kwargs.pop('nkvhead', kwargs.pop('kv_heads', None)))))
        if head_dim is None:
            head_dim = kwargs.pop('d_head', kwargs.pop('hdim', kwargs.pop('head_size', None)))
        if rope_dim is None:
            rope_dim = kwargs.pop('rotary_dim', kwargs.pop('rope_ndim', None))
        if rope_base == 10000.0 and 'rope_theta' in kwargs:
            rope_base = kwargs.pop('rope_theta')
        if num_heads is None or num_kv_heads is None or head_dim is None or rope_dim is None:
            raise TypeError(
                "INIT_DIAG types: nh=%s nkv=%s hd=%s rd=%s extra=%s"
                % (
                    type(num_heads).__name__,
                    type(num_kv_heads).__name__,
                    type(head_dim).__name__,
                    type(rope_dim).__name__,
                    {k: type(v).__name__ for k, v in kwargs.items()},
                )
            )
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_base = rope_base

    def forward(self, qkv=None, positions=None, qkv_bias=None, **kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if qkv is None:
            for key in ('q', 'x', 'hidden_states', 'input', 'inp', 'qkv_tensor', 'hidden'):
                if key in kwargs:
                    qkv = kwargs.pop(key)
                    break
        if positions is None:
            for key in ('pos', 'position', 'position_ids', 'positions_ids'):
                if key in kwargs:
                    positions = kwargs.pop(key)
                    break
        if qkv_bias is None and 'bias' in kwargs:
            qkv_bias = kwargs.pop('bias')
        if qkv is not None and qkv.dim() == 3:
            qkv = qkv.reshape(-1, qkv.shape[-1])
        if positions is None:
            positions = torch.zeros(qkv.shape[0], dtype=torch.int32, device=qkv.device)
        n = self.num_heads * self.head_dim
        kv_n = self.num_kv_heads * self.head_dim
        total = n + 2 * kv_n

        if qkv.dim() == 1:
            qkv2 = qkv[None, :]
            B = 1
        else:
            qkv2 = qkv
            B = qkv2.numel() // total
        if qkv2.shape[-1] != total:
            B = qkv2.numel() // total

        q = torch.empty((B, self.num_heads, self.head_dim), device=qkv.device, dtype=qkv.dtype)
        k = torch.empty((B, self.num_kv_heads, self.head_dim), device=qkv.device, dtype=qkv.dtype)
        v = torch.empty((B, self.num_kv_heads, self.head_dim), device=qkv.device, dtype=qkv.dtype)

        has_bias = qkv_bias is not None
        if has_bias:
            bias_t = qkv_bias
            if bias_t.dim() == 1:
                s_brow = 0
                s_bcol = bias_t.stride(0)
            else:
                s_brow = bias_t.stride(0)
                s_bcol = bias_t.stride(-1)
        else:
            bias_t = qkv
            s_brow = 0
            s_bcol = 0

        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK), B)
        _fused_qkv_rope_kernel[grid](
            qkv2,
            positions,
            bias_t,
            q,
            k,
            v,
            qkv2.stride(0),
            qkv2.stride(1),
            positions.stride(0),
            s_brow,
            s_bcol,
            n=tl.constexpr(n),
            kv_n=tl.constexpr(kv_n),
            head_dim=tl.constexpr(self.head_dim),
            rope_dim=tl.constexpr(self.rope_dim),
            half_r=tl.constexpr(self.rope_dim // 2),
            log2_base=tl.constexpr(math.log2(float(self.rope_base))),
            HAS_BIAS=tl.constexpr(has_bias),
            BLOCK=tl.constexpr(BLOCK),
            num_warps=4,
        )
        return (q, k, v)
