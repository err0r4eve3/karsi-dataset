import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _chunk_delta_rule_output_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    h_ptr,
    g_ptr,
    o_ptr,
    # strides for q: [B, T, H_q, K]
    sq_b, sq_t, sq_h, sq_k,
    # strides for k: [B, T, H_q, K]
    sk_b, sk_t, sk_h, sk_k,
    # strides for v: [B, T, H_v, V]
    sv_b, sv_t, sv_h, sv_v,
    # strides for h: [B, C, H_v, K, V]
    sh_b, sh_c, sh_h, sh_k, sh_v,
    # strides for g: [B, T, H_v]
    sg_b, sg_t, sg_h,
    # strides for o: [B, T, H_v, V]
    so_b, so_t, so_h, so_v,
    T,
    H_q,
    H_v,
    heads_per_q,
    scale,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_bh = tl.program_id(1)  # b * H_v + hv (contiguous in h, shares q/k across GQA)
    i_tc = tl.program_id(2)  # chunk index
    i_b = i_bh // H_v
    i_hv = i_bh % H_v
    i_hq = tl.minimum(i_hv // heads_per_q, H_q - 1)

    t_offs = i_tc * BT + tl.arange(0, BT)
    v_offs = i_v * BV + tl.arange(0, BV)
    t_mask = t_offs < T
    v_mask = v_offs < V

    # Load g for this chunk: [BT]
    g_ptrs = g_ptr + i_b * sg_b + t_offs * sg_t + i_hv * sg_h
    b_g_log2 = tl.load(g_ptrs, mask=t_mask, other=0.0).to(tl.float32) * LOG2E

    # Accumulators
    b_o = tl.zeros((BT, BV), dtype=tl.float32)
    b_A = tl.zeros((BT, BT), dtype=tl.float32)

    # Dynamic loop over K to keep register spills at 0
    for k_start in range(0, K, BK):
        k_offs = k_start + tl.arange(0, BK)
        k_mask = k_offs < K

        q_ptrs = q_ptr + i_b * sq_b + t_offs[:, None] * sq_t + i_hq * sq_h + k_offs[None, :] * sq_k
        k_ptrs = k_ptr + i_b * sk_b + t_offs[:, None] * sk_t + i_hq * sk_h + k_offs[None, :] * sk_k
        h_ptrs = h_ptr + i_b * sh_b + i_tc * sh_c + i_hv * sh_h + k_offs[:, None] * sh_k + v_offs[None, :] * sh_v

        b_q = tl.load(q_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0, eviction_policy="evict_last")
        b_k = tl.load(k_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0, eviction_policy="evict_last")
        b_h = tl.load(h_ptrs, mask=k_mask[:, None] & v_mask[None, :], other=0.0, eviction_policy="evict_first")

        b_o += tl.dot(b_q, b_h)
        b_A += tl.dot(b_q, tl.trans(b_k))

    # Apply g decay to o using fast exp2
    b_o = b_o * tl.exp2(b_g_log2)[:, None]

    # Apply causal & g_diff <= 0 mask and decay to A
    o_t = tl.arange(0, BT)
    g_diff = b_g_log2[:, None] - b_g_log2[None, :]
    m_A = (o_t[:, None] >= o_t[None, :]) & (g_diff <= 0.0)
    b_A = tl.where(m_A, b_A * tl.exp2(tl.where(m_A, g_diff, 0.0)), 0.0)

    # Load v: [BT, BV]
    v_ptrs = v_ptr + i_b * sv_b + t_offs[:, None] * sv_t + i_hv * sv_h + v_offs[None, :] * sv_v
    b_v = tl.load(v_ptrs, mask=t_mask[:, None] & v_mask[None, :], other=0.0)

    b_o = (b_o + tl.dot(b_A.to(b_v.dtype), b_v)) * scale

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

        o = torch.empty((B, T, H_v, V), device=v.device, dtype=v.dtype)

        BK = 32
        BV = 64
        grid = (triton.cdiv(V, BV), B * H_v, NT)

        _chunk_delta_rule_output_kernel[grid](
            q, k, v, h, g, o,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            h.stride(0), h.stride(1), h.stride(2), h.stride(3), h.stride(4),
            g.stride(0), g.stride(1), g.stride(2),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            T, H_q, H_v, heads_per_q, scale,
            K=K, V=V, BT=BT, BK=BK, BV=BV,
            num_warps=4, num_stages=1,
        )
        return o
