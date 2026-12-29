import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _cgdrs_fwd_kernel(
    k_ptr,
    w_ptr,
    u_ptr,
    g_ptr,
    init_state_ptr,
    init_state_idx_ptr,
    h_out_ptr,
    v_out_ptr,
    final_state_ptr,
    # shapes
    T,
    num_chunks,
    K,
    V,
    H_k,
    H_v,
    heads_per_k,
    # strides k: [B, T, H_k, K]
    sk_b, sk_t, sk_h, sk_k,
    # strides w: [B, T, H_v, K]
    sw_b, sw_t, sw_h, sw_k,
    # strides u: [B, T, H_v, V]
    su_b, su_t, su_h, su_v,
    # strides g: [B, T, H_v]
    sg_b, sg_t, sg_h,
    # strides init_state: [N, H_v, K, V]
    si_n, si_h, si_k, si_v,
    # strides h_out: [B, num_chunks, H_v, K, V]
    sh_b, sh_c, sh_h, sh_k, sh_v,
    # strides v_out: [B, T, H_v, V]
    sv_b, sv_t, sv_h, sv_v,
    # strides final_state: [N, H_v, K, V]
    sf_n, sf_h, sf_k, sf_v,
    # meta
    CS: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    pid_v = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // H_v
    hv = pid_bh - b * H_v
    hk = tl.minimum(hv // heads_per_k, H_k - 1)

    b64 = b.to(tl.int64)
    hv64 = hv.to(tl.int64)
    hk64 = hk.to(tl.int64)

    state_idx = tl.load(init_state_idx_ptr + b64).to(tl.int64)

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    offs_t = tl.arange(0, BT)

    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_kv = mask_k[:, None] & mask_v[None, :]

    # Load initial state [BK, BV] into FP32 registers
    init_base = state_idx * si_n + hv64 * si_h
    init_ptrs = init_state_ptr + init_base + offs_k[:, None].to(tl.int64) * si_k + offs_v[None, :].to(tl.int64) * si_v
    b_h = tl.load(init_ptrs, mask=mask_kv, other=0.0).to(tl.float32)

    # Base pointers for k, w, u, g, h_out, v_out
    k_base = b64 * sk_b + hk64 * sk_h
    w_base = b64 * sw_b + hv64 * sw_h
    u_base = b64 * su_b + hv64 * su_h
    g_base = b64 * sg_b + hv64 * sg_h
    h_base = b64 * sh_b + hv64 * sh_h
    v_base = b64 * sv_b + hv64 * sv_h

    for c_idx in range(num_chunks):
        t_start = c_idx * CS
        t_end = tl.minimum(t_start + CS, T)
        cur_cs = t_end - t_start
        mask_t = offs_t < cur_cs
        mask_tk = mask_t[:, None] & mask_k[None, :]
        mask_tv = mask_t[:, None] & mask_v[None, :]

        # Store current h chunk as k.dtype (bf16)
        h_ptrs = (
            h_out_ptr
            + h_base
            + c_idx.to(tl.int64) * sh_c
            + offs_k[:, None].to(tl.int64) * sh_k
            + offs_v[None, :].to(tl.int64) * sh_v
        )
        tl.store(h_ptrs, b_h.to(h_out_ptr.dtype.element_ty), mask=mask_kv, eviction_policy="evict_first")

        t_idx = (t_start + offs_t).to(tl.int64)

        # Load w [BT, BK] and u [BT, BV]
        w_ptrs = w_ptr + w_base + t_idx[:, None] * sw_t + offs_k[None, :].to(tl.int64) * sw_k
        u_ptrs = u_ptr + u_base + t_idx[:, None] * su_t + offs_v[None, :].to(tl.int64) * su_v
        b_w = tl.load(w_ptrs, mask=mask_tk, other=0.0)
        b_u = tl.load(u_ptrs, mask=mask_tv, other=0.0).to(tl.float32)

        # v_blk = u - w @ h (bf16 inputs, fp32 accumulate)
        b_wh = tl.dot(b_w, b_h.to(w_ptr.dtype.element_ty), out_dtype=tl.float32)
        b_v = b_u - b_wh

        # Store v_new
        v_ptrs = v_out_ptr + v_base + t_idx[:, None] * sv_t + offs_v[None, :].to(tl.int64) * sv_v
        tl.store(v_ptrs, b_v.to(v_out_ptr.dtype.element_ty), mask=mask_tv, eviction_policy="evict_first")

        # Load g [BT] and g_last scalar
        g_ptrs = g_ptr + g_base + t_idx * sg_t
        b_g = tl.load(g_ptrs, mask=mask_t, other=0.0).to(tl.float32)
        b_g_last = tl.load(g_ptr + g_base + (t_end - 1).to(tl.int64) * sg_t).to(tl.float32)
        b_g_diff = b_g_last - b_g
        b_scale = tl.where(mask_t & (b_g_diff <= 0.0), tl.exp2(b_g_diff * LOG2E), 0.0)

        # v_scaled = (v * scale).to(k.dtype)
        b_v_scaled = (b_v * b_scale[:, None]).to(k_ptr.dtype.element_ty)

        # Load k [BT, BK]
        k_ptrs = k_ptr + k_base + t_idx[:, None] * sk_t + offs_k[None, :].to(tl.int64) * sk_k
        b_k = tl.load(k_ptrs, mask=mask_tk, other=0.0)

        # h = h * exp(g_last) + k^T @ v_scaled
        b_decay = tl.exp2(b_g_last * LOG2E)
        b_h = b_h * b_decay + tl.dot(tl.trans(b_k), b_v_scaled, out_dtype=tl.float32)

    # Store final state [BK, BV] as fp32
    f_base = state_idx * sf_n + hv64 * sf_h
    f_ptrs = final_state_ptr + f_base + offs_k[:, None].to(tl.int64) * sf_k + offs_v[None, :].to(tl.int64) * sf_v
    tl.store(f_ptrs, b_h.to(final_state_ptr.dtype.element_ty), mask=mask_kv)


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

        if initial_state.dtype == torch.float32:
            final_state = initial_state.clone()
        else:
            final_state = initial_state.float()

        h_chunks = torch.empty(
            (batch, num_chunks, num_heads, key_dim, value_dim),
            dtype=k.dtype,
            device=k.device,
        )
        v_new = torch.empty_like(u)

        BT = max(16, triton.next_power_of_2(cs))
        BK = max(16, triton.next_power_of_2(key_dim))
        BH = batch * num_heads
        BV = 16 if BH <= 4 else 32
        num_warps = 4

        grid = (triton.cdiv(value_dim, BV), BH)
        _cgdrs_fwd_kernel[grid](
            k, w, u, g, initial_state, initial_state_indices,
            h_chunks, v_new, final_state,
            tokens, num_chunks, key_dim, value_dim, num_k_heads, num_heads, heads_per_k,
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            w.stride(0), w.stride(1), w.stride(2), w.stride(3),
            u.stride(0), u.stride(1), u.stride(2), u.stride(3),
            g.stride(0), g.stride(1), g.stride(2),
            initial_state.stride(0), initial_state.stride(1), initial_state.stride(2), initial_state.stride(3),
            h_chunks.stride(0), h_chunks.stride(1), h_chunks.stride(2), h_chunks.stride(3), h_chunks.stride(4),
            v_new.stride(0), v_new.stride(1), v_new.stride(2), v_new.stride(3),
            final_state.stride(0), final_state.stride(1), final_state.stride(2), final_state.stride(3),
            CS=cs, BT=BT, BK=BK, BV=BV,
            num_warps=num_warps,
            num_stages=1,
        )
        return {"h": h_chunks, "v_new": v_new, "final_state": final_state}
