import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _stream_copy_fp32_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    if base + BLOCK <= n_elements:
        if EVICT_FIRST:
            x = tl.load(src_ptr + offs, eviction_policy="evict_first").to(tl.float32)
            tl.store(dst_ptr + offs, x, eviction_policy="evict_first")
        else:
            x = tl.load(src_ptr + offs).to(tl.float32)
            tl.store(dst_ptr + offs, x)
    else:
        mask = offs < n_elements
        if EVICT_FIRST:
            x = tl.load(src_ptr + offs, mask=mask, eviction_policy="evict_first").to(tl.float32)
            tl.store(dst_ptr + offs, x, mask=mask, eviction_policy="evict_first")
        else:
            x = tl.load(src_ptr + offs, mask=mask).to(tl.float32)
            tl.store(dst_ptr + offs, x, mask=mask)


@triton.jit
def _cgdrs_fused_kernel(
    k_ptr,
    w_ptr,
    u_ptr,
    g_ptr,
    init_state_ptr,
    state_idx_ptr,
    h_chunks_ptr,
    v_new_ptr,
    final_state_ptr,
    # dims
    T,
    num_chunks,
    heads_per_k,
    num_k_heads,
    K: tl.constexpr,
    V: tl.constexpr,
    CS: tl.constexpr,
    # strides k: [B, T, Hk, K]
    sk_b, sk_t, sk_h, sk_k,
    # strides w: [B, T, Hv, K]
    sw_b, sw_t, sw_h, sw_k,
    # strides u: [B, T, Hv, V]
    su_b, su_t, su_h, su_v,
    # strides g: [B, T, Hv]
    sg_b, sg_t, sg_h,
    # strides init_state: [S, Hv, K, V]
    si_s, si_h, si_k, si_v,
    # stride state_idx: [B]
    sidx_b,
    # strides h_chunks: [B, C, Hv, K, V]
    shc_b, shc_c, shc_h, shc_k, shc_v,
    # strides v_new: [B, T, Hv, V]
    sv_b, sv_t, sv_h, sv_v,
    # strides final_state: [S, Hv, K, V]
    sf_s, sf_h, sf_k, sf_v,
    # tile config
    BK: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    EVICT_HC: tl.constexpr,
):
    pid_v = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    hk = pid_h // heads_per_k
    hk = tl.minimum(hk, num_k_heads - 1)

    state_idx = tl.load(state_idx_ptr + pid_b.to(tl.int64) * sidx_b).to(tl.int64)

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    offs_t = tl.arange(0, BC)

    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_kv = mask_k[:, None] & mask_v[None, :]

    # Load initial state slice [BK, BV] into fp32 registers
    h_init_ptrs = (
        init_state_ptr
        + state_idx * si_s
        + pid_h.to(tl.int64) * si_h
        + offs_k[:, None].to(tl.int64) * si_k
        + offs_v[None, :].to(tl.int64) * si_v
    )
    h = tl.load(h_init_ptrs, mask=mask_kv, other=0.0).to(tl.float32)

    # Base pointers for this (b, h) / (b, hk)
    k_base = k_ptr + pid_b.to(tl.int64) * sk_b + hk.to(tl.int64) * sk_h
    w_base = w_ptr + pid_b.to(tl.int64) * sw_b + pid_h.to(tl.int64) * sw_h
    u_base = u_ptr + pid_b.to(tl.int64) * su_b + pid_h.to(tl.int64) * su_h
    g_base = g_ptr + pid_b.to(tl.int64) * sg_b + pid_h.to(tl.int64) * sg_h
    v_base = v_new_ptr + pid_b.to(tl.int64) * sv_b + pid_h.to(tl.int64) * sv_h
    hc_base = (
        h_chunks_ptr
        + pid_b.to(tl.int64) * shc_b
        + pid_h.to(tl.int64) * shc_h
        + offs_k[:, None].to(tl.int64) * shc_k
        + offs_v[None, :].to(tl.int64) * shc_v
    )

    k_dtype = k_ptr.dtype.element_ty
    u_dtype = u_ptr.dtype.element_ty

    for c in range(0, num_chunks):
        start = c * CS
        cur_cs = tl.minimum(CS, T - start)
        mask_t = offs_t < cur_cs
        t_idx = (start + offs_t).to(tl.int64)

        # Store current h chunk (rounded to k.dtype)
        h_cast = h.to(k_dtype)
        if EVICT_HC:
            tl.store(hc_base + c.to(tl.int64) * shc_c, h_cast, mask=mask_kv, eviction_policy="evict_first")
        else:
            tl.store(hc_base + c.to(tl.int64) * shc_c, h_cast, mask=mask_kv)

        mask_tk = mask_t[:, None] & mask_k[None, :]
        mask_tv = mask_t[:, None] & mask_v[None, :]

        # w is shared across V-tiles of same head
        w_blk = tl.load(
            w_base + t_idx[:, None] * sw_t + offs_k[None, :].to(tl.int64) * sw_k,
            mask=mask_tk,
            other=0.0,
            eviction_policy="evict_last",
        ).to(k_dtype)
        u_blk = tl.load(
            u_base + t_idx[:, None] * su_t + offs_v[None, :].to(tl.int64) * su_v,
            mask=mask_tv,
            other=0.0,
        ).to(tl.float32)

        # v_blk = u_blk - w_blk @ h_cast
        v_blk = u_blk - tl.dot(w_blk, h_cast, out_dtype=tl.float32)

        # Store v_new
        tl.store(
            v_base + t_idx[:, None] * sv_t + offs_v[None, :].to(tl.int64) * sv_v,
            v_blk.to(u_dtype),
            mask=mask_tv,
        )

        # Load g [BC] and g_last scalar
        g_blk = tl.load(g_base + t_idx * sg_t, mask=mask_t, other=0.0).to(tl.float32)
        g_last = tl.load(g_base + (start + cur_cs - 1).to(tl.int64) * sg_t).to(tl.float32)

        g_diff = g_last - g_blk
        # Keep comparison in unscaled fp32 before multiplying by LOG2E
        scale = tl.where(mask_t & (g_diff <= 0.0), tl.exp2(g_diff * LOG2E), 0.0)
        v_scaled = (v_blk * scale[:, None]).to(k_dtype)

        # k is shared across V-tiles AND GQA heads
        k_blk = tl.load(
            k_base + t_idx[:, None] * sk_t + offs_k[None, :].to(tl.int64) * sk_k,
            mask=mask_tk,
            other=0.0,
            eviction_policy="evict_last",
        ).to(k_dtype)

        decay = tl.exp2(g_last * LOG2E)
        h = h * decay + tl.dot(tl.trans(k_blk), v_scaled, out_dtype=tl.float32)

    # Store final state slice [BK, BV] in fp32
    h_final_ptrs = (
        final_state_ptr
        + state_idx * sf_s
        + pid_h.to(tl.int64) * sf_h
        + offs_k[:, None].to(tl.int64) * sf_k
        + offs_v[None, :].to(tl.int64) * sf_v
    )
    tl.store(h_final_ptrs, h, mask=mask_kv)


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

        if initial_state.is_contiguous():
            final_state = torch.empty(
                initial_state.shape, dtype=torch.float32, device=initial_state.device
            )
            n_state = initial_state.numel()
            n_bytes = n_state * 4
            evict_state = n_bytes > (41 * 1024 * 1024)  # R+W > 82 MiB
            COPY_BLOCK = 4096
            _stream_copy_fp32_kernel[(triton.cdiv(n_state, COPY_BLOCK),)](
                initial_state,
                final_state,
                n_state,
                BLOCK=COPY_BLOCK,
                EVICT_FIRST=evict_state,
                num_warps=8,
                num_stages=1,
            )
        elif initial_state.dtype == torch.float32:
            final_state = initial_state.clone()
        else:
            final_state = initial_state.float().clone()

        h_chunks = torch.empty(
            batch, num_chunks, num_heads, key_dim, value_dim, dtype=k.dtype, device=k.device
        )
        v_new = torch.empty_like(u)

        BK = max(16, triton.next_power_of_2(key_dim))
        BC = max(16, triton.next_power_of_2(cs))
        BV = 16
        num_warps = 4
        num_stages = 1
        evict_hc = (h_chunks.numel() * h_chunks.element_size()) > (32 * 1024 * 1024)

        grid = (triton.cdiv(value_dim, BV), num_heads, batch)
        _cgdrs_fused_kernel[grid](
            k, w, u, g,
            initial_state, initial_state_indices,
            h_chunks, v_new, final_state,
            tokens, num_chunks, heads_per_k, num_k_heads,
            K=key_dim, V=value_dim, CS=cs,
            sk_b=k.stride(0), sk_t=k.stride(1), sk_h=k.stride(2), sk_k=k.stride(3),
            sw_b=w.stride(0), sw_t=w.stride(1), sw_h=w.stride(2), sw_k=w.stride(3),
            su_b=u.stride(0), su_t=u.stride(1), su_h=u.stride(2), su_v=u.stride(3),
            sg_b=g.stride(0), sg_t=g.stride(1), sg_h=g.stride(2),
            si_s=initial_state.stride(0), si_h=initial_state.stride(1), si_k=initial_state.stride(2), si_v=initial_state.stride(3),
            sidx_b=initial_state_indices.stride(0),
            shc_b=h_chunks.stride(0), shc_c=h_chunks.stride(1), shc_h=h_chunks.stride(2), shc_k=h_chunks.stride(3), shc_v=h_chunks.stride(4),
            sv_b=v_new.stride(0), sv_t=v_new.stride(1), sv_h=v_new.stride(2), sv_v=v_new.stride(3),
            sf_s=final_state.stride(0), sf_h=final_state.stride(1), sf_k=final_state.stride(2), sf_v=final_state.stride(3),
            BK=BK, BV=BV, BC=BC, EVICT_HC=evict_hc,
            num_warps=num_warps, num_stages=num_stages,
        )
        return {'h': h_chunks, 'v_new': v_new, 'final_state': final_state}
