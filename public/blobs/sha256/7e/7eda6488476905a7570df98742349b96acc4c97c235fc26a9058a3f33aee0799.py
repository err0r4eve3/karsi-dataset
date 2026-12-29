import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _chunk_delta_attn_kernel(
    q_ptr,
    k_ptr,
    g_ptr,
    a_ptr,
    sq_b, sq_t, sq_h, sq_k,
    sk_b, sk_t, sk_h, sk_k,
    sg_b, sg_t, sg_h,
    sa_n, sa_r, sa_c,
    T,
    H_q,
    H_v,
    NT,
    heads_per_q,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
):
    i_tc = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b = i_bh // H_v
    i_hv = i_bh % H_v
    i_hq = tl.minimum(i_hv // heads_per_q, H_q - 1)

    t_offs = i_tc * BT + tl.arange(0, BT)
    t_mask = t_offs < T

    b_A = tl.zeros((BT, BT), dtype=tl.float32)
    for k_start in range(0, K, BK):
        k_offs = k_start + tl.arange(0, BK)
        k_mask = k_offs < K
        q_ptrs = q_ptr + i_b * sq_b + t_offs[:, None] * sq_t + i_hq * sq_h + k_offs[None, :] * sq_k
        k_ptrs = k_ptr + i_b * sk_b + t_offs[:, None] * sk_t + i_hq * sk_h + k_offs[None, :] * sk_k
        b_q = tl.load(q_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0, eviction_policy="evict_last")
        b_k = tl.load(k_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0, eviction_policy="evict_last")
        b_A += tl.dot(b_q, tl.trans(b_k))

    g_ptrs = g_ptr + i_b * sg_b + t_offs * sg_t + i_hv * sg_h
    b_g = tl.load(g_ptrs, mask=t_mask, other=0.0).to(tl.float32)

    o_t = tl.arange(0, BT)
    g_diff = b_g[:, None] - b_g[None, :]
    m_A = (o_t[:, None] >= o_t[None, :]) & (g_diff <= 0.0)
    b_A = tl.where(m_A, b_A * tl.exp2(tl.where(m_A, g_diff * LOG2E, 0.0)), 0.0)

    idx = i_bh * NT + i_tc
    a_ptrs = a_ptr + idx * sa_n + o_t[:, None] * sa_r + o_t[None, :] * sa_c
    tl.store(a_ptrs, b_A.to(a_ptr.dtype.element_ty), eviction_policy="evict_last")


@triton.jit
def _chunk_delta_out_kernel(
    q_ptr,
    v_ptr,
    h_ptr,
    g_ptr,
    a_ptr,
    o_ptr,
    sq_b, sq_t, sq_h, sq_k,
    sv_b, sv_t, sv_h, sv_v,
    sh_b, sh_c, sh_h, sh_k, sh_v,
    sg_b, sg_t, sg_h,
    sa_n, sa_r, sa_c,
    so_b, so_t, so_h, so_v,
    T,
    H_q,
    H_v,
    NT,
    heads_per_q,
    scale,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_tc = tl.program_id(1)
    i_bh = tl.program_id(2)
    i_b = i_bh // H_v
    i_hv = i_bh % H_v
    i_hq = tl.minimum(i_hv // heads_per_q, H_q - 1)

    t_offs = i_tc * BT + tl.arange(0, BT)
    v_offs = i_v * BV + tl.arange(0, BV)
    t_mask = t_offs < T
    v_mask = v_offs < V

    b_o = tl.zeros((BT, BV), dtype=tl.float32)
    for k_start in range(0, K, BK):
        k_offs = k_start + tl.arange(0, BK)
        k_mask = k_offs < K
        q_ptrs = q_ptr + i_b * sq_b + t_offs[:, None] * sq_t + i_hq * sq_h + k_offs[None, :] * sq_k
        h_ptrs = h_ptr + i_b * sh_b + i_tc * sh_c + i_hv * sh_h + k_offs[:, None] * sh_k + v_offs[None, :] * sh_v
        b_q = tl.load(q_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0, eviction_policy="evict_last")
        b_h = tl.load(h_ptrs, mask=k_mask[:, None] & v_mask[None, :], other=0.0, eviction_policy="evict_first")
        b_o += tl.dot(b_q, b_h)

    g_ptrs = g_ptr + i_b * sg_b + t_offs * sg_t + i_hv * sg_h
    b_g = tl.load(g_ptrs, mask=t_mask, other=0.0).to(tl.float32)
    b_o = b_o * tl.exp2(b_g * LOG2E)[:, None]

    o_t = tl.arange(0, BT)
    idx = i_bh * NT + i_tc
    a_ptrs = a_ptr + idx * sa_n + o_t[:, None] * sa_r + o_t[None, :] * sa_c
    v_ptrs = v_ptr + i_b * sv_b + t_offs[:, None] * sv_t + i_hv * sv_h + v_offs[None, :] * sv_v
    b_A = tl.load(a_ptrs)
    b_v = tl.load(v_ptrs, mask=t_mask[:, None] & v_mask[None, :], other=0.0)
    b_o = (b_o + tl.dot(b_A, b_v)) * scale

    o_ptrs = o_ptr + i_b * so_b + t_offs[:, None] * so_t + i_hv * so_h + v_offs[None, :] * so_v
    tl.store(o_ptrs, b_o.to(o_ptr.dtype.element_ty), mask=t_mask[:, None] & v_mask[None, :], eviction_policy="evict_first")


class Model(nn.Module):
    def __init__(self, chunk_size: int = 64, scale: float | None = None) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.scale = scale

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        h: torch.Tensor,
        g: torch.Tensor,
    ) -> torch.Tensor:
        B, T, H_q, K = q.shape
        H_v, V = v.shape[2], v.shape[3]
        heads_per_q = max(H_v // H_q, 1)
        BT = self.chunk_size
        scale = float(self.scale if self.scale is not None else K ** (-0.5))
        NT = math.ceil(T / BT)

        a_buf = torch.empty((B * H_v * NT, BT, BT), device=v.device, dtype=v.dtype)
        o = torch.empty((B, T, H_v, V), device=v.device, dtype=v.dtype)

        _chunk_delta_attn_kernel[(NT, B * H_v)](
            q, k, g, a_buf,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            g.stride(0), g.stride(1), g.stride(2),
            a_buf.stride(0), a_buf.stride(1), a_buf.stride(2),
            T, H_q, H_v, NT, heads_per_q,
            K=K, BT=BT, BK=32,
            num_warps=8, num_stages=1,
        )

        BV = 64
        _chunk_delta_out_kernel[(triton.cdiv(V, BV), NT, B * H_v)](
            q, v, h, g, a_buf, o,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            a_buf.stride(0), a_buf.stride(1), a_buf.stride(2),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            T, H_q, H_v, NT, heads_per_q, scale,
            K=K, V=V, BT=BT, BK=32, BV=BV,
            num_warps=4, num_stages=1,
        )
        return o
