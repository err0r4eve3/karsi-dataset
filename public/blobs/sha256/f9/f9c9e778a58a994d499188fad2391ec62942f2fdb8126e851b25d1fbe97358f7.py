import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _chunk_gdr_state_kernel_k128(
    k_ptr, w_ptr, u_ptr, g_ptr,
    init_state_ptr, state_idx_ptr,
    h_chunks_ptr, v_new_ptr, final_state_ptr,
    T,
    num_chunks,
    H_v,
    HEADS_PER_K: tl.constexpr,
    stride_kb, stride_kt, stride_kh, stride_kk,
    stride_wb, stride_wt, stride_wh, stride_wk,
    stride_ub, stride_ut, stride_uh, stride_uv,
    stride_gb, stride_gt, stride_gh,
    stride_isn, stride_ish, stride_isk, stride_isv,
    stride_si,
    stride_hcb, stride_hcc, stride_hch, stride_hck, stride_hcv,
    stride_vb, stride_vt, stride_vh, stride_vv,
    stride_fsn, stride_fsh, stride_fsk, stride_fsv,
    CS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    pid_v = tl.program_id(0)
    pid_bh = tl.program_id(1)
    i_b = pid_bh // H_v
    i_hv = pid_bh % H_v
    i_hk = i_hv // HEADS_PER_K

    state_idx = tl.load(state_idx_ptr + i_b * stride_si).to(tl.int64)

    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_v = offs_v < V
    offs_k0 = tl.arange(0, BK)
    offs_k1 = BK + tl.arange(0, BK)
    offs_cs = tl.arange(0, CS)

    is_base = init_state_ptr + state_idx * stride_isn + i_hv * stride_ish
    b_h0 = tl.load(
        is_base + offs_k0[:, None] * stride_isk + offs_v[None, :] * stride_isv,
        mask=mask_v[None, :],
        other=0.0,
    ).to(tl.float32)
    b_h1 = tl.load(
        is_base + offs_k1[:, None] * stride_isk + offs_v[None, :] * stride_isv,
        mask=mask_v[None, :],
        other=0.0,
    ).to(tl.float32)

    k_base = k_ptr + i_b * stride_kb + i_hk * stride_kh
    w_base = w_ptr + i_b * stride_wb + i_hv * stride_wh
    u_base = u_ptr + i_b * stride_ub + i_hv * stride_uh
    g_base = g_ptr + i_b * stride_gb + i_hv * stride_gh
    hc_base = h_chunks_ptr + i_b * stride_hcb + i_hv * stride_hch
    v_base = v_new_ptr + i_b * stride_vb + i_hv * stride_vh

    for c_idx in range(0, num_chunks):
        t_start = c_idx * CS
        t_end = tl.minimum(t_start + CS, T)
        t_last = t_end - 1
        offs_t = t_start + offs_cs
        mask_t = offs_t < T

        # 1. Store current h_flat (before chunk update) to h_chunks
        hc_ptr_c = hc_base + c_idx * stride_hcc
        tl.store(
            hc_ptr_c + offs_k0[:, None] * stride_hck + offs_v[None, :] * stride_hcv,
            b_h0.to(hc_ptr_c.dtype.element_ty),
            mask=mask_v[None, :],
        )
        tl.store(
            hc_ptr_c + offs_k1[:, None] * stride_hck + offs_v[None, :] * stride_hcv,
            b_h1.to(hc_ptr_c.dtype.element_ty),
            mask=mask_v[None, :],
        )

        # 2. v_blk = u_blk - w_blk @ h_flat (with w and h cast to k.dtype)
        b_u = tl.load(
            u_base + offs_t[:, None] * stride_ut + offs_v[None, :] * stride_uv,
            mask=mask_t[:, None] & mask_v[None, :],
            other=0.0,
        ).to(tl.float32)

        b_w0 = tl.load(
            w_base + offs_t[:, None] * stride_wt + offs_k0[None, :] * stride_wk,
            mask=mask_t[:, None],
            other=0.0,
        )
        b_w1 = tl.load(
            w_base + offs_t[:, None] * stride_wt + offs_k1[None, :] * stride_wk,
            mask=mask_t[:, None],
            other=0.0,
        )

        b_wh = tl.dot(b_w0, b_h0.to(b_w0.dtype)) + tl.dot(b_w1, b_h1.to(b_w1.dtype))
        b_v = b_u - b_wh

        # Store v_new
        tl.store(
            v_base + offs_t[:, None] * stride_vt + offs_v[None, :] * stride_vv,
            b_v.to(v_base.dtype.element_ty),
            mask=mask_t[:, None] & mask_v[None, :],
        )

        # 3. Decay gating (strictly fp32 before g_diff <= 0.0 mask)
        b_g = tl.load(
            g_base + offs_t * stride_gt,
            mask=mask_t,
            other=0.0,
        ).to(tl.float32)
        g_last = tl.load(g_base + t_last * stride_gt).to(tl.float32)
        g_diff = g_last - b_g
        decay = tl.where(mask_t & (g_diff <= 0.0), tl.exp2(g_diff * LOG2E), 0.0)
        b_v_scaled = (b_v * decay[:, None]).to(k_ptr.dtype.element_ty)

        # 4. Update h_flat = h_flat * exp(g_last) + k^T @ v_scaled
        h_decay = tl.exp2(g_last * LOG2E)
        b_k0 = tl.load(
            k_base + offs_t[:, None] * stride_kt + offs_k0[None, :] * stride_kk,
            mask=mask_t[:, None],
            other=0.0,
        )
        b_k1 = tl.load(
            k_base + offs_t[:, None] * stride_kt + offs_k1[None, :] * stride_kk,
            mask=mask_t[:, None],
            other=0.0,
        )

        b_h0 = b_h0 * h_decay + tl.dot(tl.trans(b_k0), b_v_scaled)
        b_h1 = b_h1 * h_decay + tl.dot(tl.trans(b_k1), b_v_scaled)

    # 5. Write final h_flat directly to final_state[state_idx, i_hv]
    fs_base = final_state_ptr + state_idx * stride_fsn + i_hv * stride_fsh
    tl.store(
        fs_base + offs_k0[:, None] * stride_fsk + offs_v[None, :] * stride_fsv,
        b_h0.to(tl.float32),
        mask=mask_v[None, :],
    )
    tl.store(
        fs_base + offs_k1[:, None] * stride_fsk + offs_v[None, :] * stride_fsv,
        b_h1.to(tl.float32),
        mask=mask_v[None, :],
    )


class Model(nn.Module):
    def __init__(self, chunk_size: int = 64) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)

    def forward(
        self,
        k: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
        g: torch.Tensor,
        initial_state: torch.Tensor,
        initial_state_indices: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, tokens, num_k_heads, key_dim = k.shape
        num_heads, value_dim = u.shape[2], u.shape[3]
        heads_per_k = max(num_heads // num_k_heads, 1)
        cs = self.chunk_size
        num_chunks = math.ceil(tokens / cs)

        final_state = initial_state.clone() if initial_state.dtype == torch.float32 else initial_state.float().clone()
        h_chunks = torch.empty(
            batch, num_chunks, num_heads, key_dim, value_dim,
            dtype=k.dtype, device=k.device,
        )
        v_new = torch.empty_like(u)

        BV = 32
        BK = 64
        grid = (triton.cdiv(value_dim, BV), batch * num_heads)
        _chunk_gdr_state_kernel_k128[grid](
            k, w, u, g,
            initial_state, initial_state_indices,
            h_chunks, v_new, final_state,
            tokens, num_chunks, num_heads,
            HEADS_PER_K=heads_per_k,
            stride_kb=k.stride(0), stride_kt=k.stride(1), stride_kh=k.stride(2), stride_kk=k.stride(3),
            stride_wb=w.stride(0), stride_wt=w.stride(1), stride_wh=w.stride(2), stride_wk=w.stride(3),
            stride_ub=u.stride(0), stride_ut=u.stride(1), stride_uh=u.stride(2), stride_uv=u.stride(3),
            stride_gb=g.stride(0), stride_gt=g.stride(1), stride_gh=g.stride(2),
            stride_isn=initial_state.stride(0), stride_ish=initial_state.stride(1),
            stride_isk=initial_state.stride(2), stride_isv=initial_state.stride(3),
            stride_si=initial_state_indices.stride(0),
            stride_hcb=h_chunks.stride(0), stride_hcc=h_chunks.stride(1),
            stride_hch=h_chunks.stride(2), stride_hck=h_chunks.stride(3), stride_hcv=h_chunks.stride(4),
            stride_vb=v_new.stride(0), stride_vt=v_new.stride(1), stride_vh=v_new.stride(2), stride_vv=v_new.stride(3),
            stride_fsn=final_state.stride(0), stride_fsh=final_state.stride(1),
            stride_fsk=final_state.stride(2), stride_fsv=final_state.stride(3),
            CS=cs, K=key_dim, V=value_dim, BK=BK, BV=BV,
            num_warps=4, num_stages=1,
        )
        return {'h': h_chunks, 'v_new': v_new, 'final_state': final_state}
