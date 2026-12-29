import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cgdrs_fwd_kernel(
    K, W, U, G, InitState, StateIdx, HChunks, VNew, FinalState,
    stride_kb, stride_kt, stride_kh, stride_kd,
    stride_wb, stride_wt, stride_wh, stride_wd,
    stride_ub, stride_ut, stride_uh, stride_ud,
    stride_gb, stride_gt, stride_gh,
    stride_is0, stride_ish, stride_isk, stride_isv,
    stride_idx,
    stride_hcb, stride_hcc, stride_hch, stride_hck, stride_hcv,
    stride_vnb, stride_vnt, stride_vnh, stride_vnd,
    stride_fs0, stride_fsh, stride_fsk, stride_fsv,
    tokens, num_chunks, num_k_heads, num_v_heads, heads_per_k,
    key_dim, value_dim, chunk_size,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    hv = tl.program_id(0).to(tl.int64)
    pid_v = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    hk = hv // heads_per_k.to(tl.int64)
    nkh = num_k_heads.to(tl.int64)
    if hk >= nkh:
        hk = nkh - 1

    s_idx = tl.load(StateIdx + b * stride_idx).to(tl.int64)

    offs_k = tl.arange(0, BLOCK_K)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    offs_t = tl.arange(0, BLOCK_T)
    mask_k = offs_k < key_dim
    mask_v = offs_v < value_dim
    ok_i64 = offs_k.to(tl.int64)
    ov_i64 = offs_v.to(tl.int64)
    ot_i64 = offs_t.to(tl.int64)

    LOG2E: tl.constexpr = 1.4426950408889634

    # Load initial recurrent state slice [BLOCK_K, BLOCK_V] in FP32 and hold in registers.
    is_ptrs = InitState + s_idx * stride_is0 + hv * stride_ish + ok_i64[:, None] * stride_isk + ov_i64[None, :] * stride_isv
    h_acc = tl.load(is_ptrs, mask=mask_k[:, None] & mask_v[None, :], other=0.0).to(tl.float32)

    k_base = K + b * stride_kb + hk * stride_kh
    w_base = W + b * stride_wb + hv * stride_wh
    u_base = U + b * stride_ub + hv * stride_uh
    g_base = G + b * stride_gb + hv * stride_gh
    hc_base = HChunks + b * stride_hcb + hv * stride_hch
    vn_base = VNew + b * stride_vnb + hv * stride_vnh

    k_dtype = K.dtype.element_ty
    u_dtype = U.dtype.element_ty

    for c in range(0, num_chunks):
        c_i64 = c.to(tl.int64)
        t_start = c_i64 * chunk_size.to(tl.int64)
        t_end = tl.minimum(t_start + chunk_size.to(tl.int64), tokens.to(tl.int64))
        cur_cs = t_end - t_start
        t_idx = t_start + ot_i64
        mask_t = (ot_i64 < cur_cs) & (t_idx < tokens.to(tl.int64))

        # Store current state h_chunks[b, c, hv, :, offs_v] in k.dtype
        h_cast = h_acc.to(k_dtype)
        hc_ptrs = hc_base + c_i64 * stride_hcc + ok_i64[:, None] * stride_hck + ov_i64[None, :] * stride_hcv
        tl.store(hc_ptrs, h_cast, mask=mask_k[:, None] & mask_v[None, :])

        # Load w, u, k, g tiles for this chunk
        w_ptrs = w_base + t_idx[:, None] * stride_wt + ok_i64[None, :] * stride_wd
        u_ptrs = u_base + t_idx[:, None] * stride_ut + ov_i64[None, :] * stride_ud
        k_ptrs = k_base + t_idx[:, None] * stride_kt + ok_i64[None, :] * stride_kd
        g_ptrs = g_base + t_idx * stride_gt

        w_tile = tl.load(w_ptrs, mask=mask_t[:, None] & mask_k[None, :], other=0.0).to(k_dtype)
        u_tile = tl.load(u_ptrs, mask=mask_t[:, None] & mask_v[None, :], other=0.0).to(tl.float32)
        k_tile = tl.load(k_ptrs, mask=mask_t[:, None] & mask_k[None, :], other=0.0).to(k_dtype)
        g_blk = tl.load(g_ptrs, mask=mask_t, other=0.0).to(tl.float32)

        # v_blk = u_bh - w_bh @ h_flat (both cast to k.dtype before dot, matching reference.py)
        v_blk = u_tile - tl.dot(w_tile, h_cast, out_dtype=tl.float32)

        vn_ptrs = vn_base + t_idx[:, None] * stride_vnt + ov_i64[None, :] * stride_vnd
        tl.store(vn_ptrs, v_blk.to(u_dtype), mask=mask_t[:, None] & mask_v[None, :])

        # Exact g_last at end-1 (last valid token in this chunk)
        g_last = tl.load(g_base + (t_end - 1) * stride_gt).to(tl.float32)
        g_diff = g_last - g_blk
        valid_g = mask_t & (g_diff <= 0.0)
        safe_g = tl.where(valid_g, g_diff * LOG2E, 0.0)
        g_scale = tl.where(valid_g, tl.math.exp2(safe_g), 0.0)
        v_scaled = (v_blk * g_scale[:, None]).to(k_dtype)

        h_acc = h_acc * tl.math.exp2(g_last * LOG2E) + tl.dot(tl.trans(k_tile), v_scaled, out_dtype=tl.float32)

    fs_ptrs = FinalState + s_idx * stride_fs0 + hv * stride_fsh + ok_i64[:, None] * stride_fsk + ov_i64[None, :] * stride_fsv
    tl.store(fs_ptrs, h_acc.to(tl.float32), mask=mask_k[:, None] & mask_v[None, :])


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

        # Clone without mutating read-only input initial_state (KP05).
        final_state = initial_state.clone() if initial_state.dtype == torch.float32 else initial_state.to(torch.float32)
        h_chunks = torch.empty((batch, num_chunks, num_heads, key_dim, value_dim), dtype=k.dtype, device=k.device)
        v_new = torch.empty_like(u)
        if tokens == 0:
            return {"h": h_chunks, "v_new": v_new, "final_state": final_state}

        BLOCK_T = 64
        BLOCK_K = 128
        BLOCK_V = 32
        grid = (num_heads, triton.cdiv(value_dim, BLOCK_V), batch)
        _cgdrs_fwd_kernel[grid](
            k, w, u, g, initial_state, initial_state_indices, h_chunks, v_new, final_state,
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            w.stride(0), w.stride(1), w.stride(2), w.stride(3),
            u.stride(0), u.stride(1), u.stride(2), u.stride(3),
            g.stride(0), g.stride(1), g.stride(2),
            initial_state.stride(0), initial_state.stride(1), initial_state.stride(2), initial_state.stride(3),
            initial_state_indices.stride(0),
            h_chunks.stride(0), h_chunks.stride(1), h_chunks.stride(2), h_chunks.stride(3), h_chunks.stride(4),
            v_new.stride(0), v_new.stride(1), v_new.stride(2), v_new.stride(3),
            final_state.stride(0), final_state.stride(1), final_state.stride(2), final_state.stride(3),
            tokens, num_chunks, num_k_heads, num_heads, heads_per_k,
            key_dim, value_dim, cs,
            BLOCK_T=BLOCK_T,
            BLOCK_K=BLOCK_K,
            BLOCK_V=BLOCK_V,
            num_warps=4,
            num_stages=1,
        )
        return {"h": h_chunks, "v_new": v_new, "final_state": final_state}
