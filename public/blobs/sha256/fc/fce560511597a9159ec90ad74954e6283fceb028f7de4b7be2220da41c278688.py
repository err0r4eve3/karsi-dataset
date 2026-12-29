import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mrope_fused_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    out_q_ptr,
    out_k_ptr,
    stride_q_t,
    stride_q_d,
    stride_k_t,
    stride_k_d,
    stride_oq_t,
    stride_oq_d,
    stride_ok_t,
    stride_ok_d,
    stride_cos_a,
    stride_cos_t,
    stride_cos_f,
    stride_sin_a,
    stride_sin_t,
    stride_sin_f,
    tokens,
    hq,
    hk,
    HEAD_SIZE: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF: tl.constexpr,
    SEC0: tl.constexpr,
    SEC1: tl.constexpr,
    SEC2: tl.constexpr,
    MROPE_INTERLEAVED: tl.constexpr,
    IS_NEOX: tl.constexpr,
    IS_CONTIG: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    BLOCK_HK: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_TAIL: tl.constexpr,
    NO_HQ_LOOP: tl.constexpr,
    NO_HK_LOOP: tl.constexpr,
    NO_MASK_F: tl.constexpr,
    NO_MASK_Q: tl.constexpr,
    NO_MASK_K: tl.constexpr,
    STREAMING: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= tokens:
        return

    f = tl.arange(0, BLOCK_HALF)
    f_mask = f < HALF

    if MROPE_INTERLEAVED:
        is_h = ((f % 3) == 1) & (f <= 3 * SEC1)
        is_w = ((f % 3) == 2) & (f <= 3 * SEC2)
        axis = tl.where(is_h, 1, tl.where(is_w, 2, 0)).to(tl.int64)
    else:
        axis = tl.where(f < SEC0, 0, tl.where(f < SEC0 + SEC1, 1, 2)).to(tl.int64)

    if IS_CONTIG:
        cos_off = axis * stride_cos_a + tok * stride_cos_t + f
        sin_off = axis * stride_sin_a + tok * stride_sin_t + f
    else:
        f64 = f.to(tl.int64)
        cos_off = axis * stride_cos_a + tok * stride_cos_t + f64 * stride_cos_f
        sin_off = axis * stride_sin_a + tok * stride_sin_t + f64 * stride_sin_f

    if NO_MASK_F:
        c = tl.load(cos_ptr + cos_off).to(tl.float32)
        s = tl.load(sin_ptr + sin_off).to(tl.float32)
    else:
        c = tl.load(cos_ptr + cos_off, mask=f_mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + sin_off, mask=f_mask, other=0.0).to(tl.float32)

    q_base = q_ptr + tok * stride_q_t
    oq_base = out_q_ptr + tok * stride_oq_t
    k_base = k_ptr + tok * stride_k_t
    ok_base = out_k_ptr + tok * stride_ok_t
    q_dtype = q_ptr.dtype.element_ty
    k_dtype = k_ptr.dtype.element_ty

    evict_pol: tl.constexpr = "evict_first" if STREAMING else ""

    if NO_HQ_LOOP and NO_HK_LOOP and IS_CONTIG:
        hq_offs = tl.arange(0, BLOCK_HQ)
        hq_base = hq_offs[:, None] * HEAD_SIZE
        if IS_NEOX:
            qd1 = hq_base + f[None, :]
            qd2 = hq_base + (HALF + f[None, :])
        else:
            qd1 = hq_base + 2 * f[None, :]
            qd2 = qd1 + 1

        hk_offs = tl.arange(0, BLOCK_HK)
        hk_base = hk_offs[:, None] * HEAD_SIZE
        if IS_NEOX:
            kd1 = hk_base + f[None, :]
            kd2 = hk_base + (HALF + f[None, :])
        else:
            kd1 = hk_base + 2 * f[None, :]
            kd2 = kd1 + 1

        # Issue all Q and K loads upfront
        if NO_MASK_Q and NO_MASK_F:
            qx1 = tl.load(q_base + qd1, eviction_policy=evict_pol)
            qx2 = tl.load(q_base + qd2, eviction_policy=evict_pol)
        else:
            q_mask = (hq_offs < hq)[:, None] & f_mask[None, :]
            qx1 = tl.load(q_base + qd1, mask=q_mask, other=0.0, eviction_policy=evict_pol)
            qx2 = tl.load(q_base + qd2, mask=q_mask, other=0.0, eviction_policy=evict_pol)

        if NO_MASK_K and NO_MASK_F:
            kx1 = tl.load(k_base + kd1, eviction_policy=evict_pol)
            kx2 = tl.load(k_base + kd2, eviction_policy=evict_pol)
        else:
            k_mask = (hk_offs < hk)[:, None] & f_mask[None, :]
            kx1 = tl.load(k_base + kd1, mask=k_mask, other=0.0, eviction_policy=evict_pol)
            kx2 = tl.load(k_base + kd2, mask=k_mask, other=0.0, eviction_policy=evict_pol)

        qx1f = qx1.to(tl.float32)
        qx2f = qx2.to(tl.float32)
        qy1 = qx1f * c[None, :] - qx2f * s[None, :]
        qy2 = qx2f * c[None, :] + qx1f * s[None, :]
        if NO_MASK_Q and NO_MASK_F:
            tl.store(oq_base + qd1, qy1.to(q_dtype), eviction_policy=evict_pol)
            tl.store(oq_base + qd2, qy2.to(q_dtype), eviction_policy=evict_pol)
        else:
            q_mask = (hq_offs < hq)[:, None] & f_mask[None, :]
            tl.store(oq_base + qd1, qy1.to(q_dtype), mask=q_mask, eviction_policy=evict_pol)
            tl.store(oq_base + qd2, qy2.to(q_dtype), mask=q_mask, eviction_policy=evict_pol)

        kx1f = kx1.to(tl.float32)
        kx2f = kx2.to(tl.float32)
        ky1 = kx1f * c[None, :] - kx2f * s[None, :]
        ky2 = kx2f * c[None, :] + kx1f * s[None, :]
        if NO_MASK_K and NO_MASK_F:
            tl.store(ok_base + kd1, ky1.to(k_dtype), eviction_policy=evict_pol)
            tl.store(ok_base + kd2, ky2.to(k_dtype), eviction_policy=evict_pol)
        else:
            k_mask = (hk_offs < hk)[:, None] & f_mask[None, :]
            tl.store(ok_base + kd1, ky1.to(k_dtype), mask=k_mask, eviction_policy=evict_pol)
            tl.store(ok_base + kd2, ky2.to(k_dtype), mask=k_mask, eviction_policy=evict_pol)

        if ROTARY_DIM < HEAD_SIZE:
            t_offs = tl.arange(0, BLOCK_TAIL)
            qt_mask = (hq_offs < hq)[:, None] & ((ROTARY_DIM + t_offs[None, :]) < HEAD_SIZE)
            qdt = hq_base + (ROTARY_DIM + t_offs[None, :])
            tl.store(oq_base + qdt, tl.load(q_base + qdt, mask=qt_mask, other=0.0), mask=qt_mask)
            kt_mask = (hk_offs < hk)[:, None] & ((ROTARY_DIM + t_offs[None, :]) < HEAD_SIZE)
            kdt = hk_base + (ROTARY_DIM + t_offs[None, :])
            tl.store(ok_base + kdt, tl.load(k_base + kdt, mask=kt_mask, other=0.0), mask=kt_mask)
        return

    for h_start in range(0, hq, BLOCK_HQ):
        h_offs = h_start + tl.arange(0, BLOCK_HQ)
        h_mask = h_offs < hq
        mask_2d = h_mask[:, None] & f_mask[None, :]
        h_base = h_offs[:, None] * HEAD_SIZE
        if IS_NEOX:
            d1 = h_base + f[None, :]
            d2 = h_base + (HALF + f[None, :])
        else:
            d1 = h_base + 2 * f[None, :]
            d2 = d1 + 1

        if IS_CONTIG:
            x1 = tl.load(q_base + d1, mask=mask_2d, other=0.0).to(tl.float32)
            x2 = tl.load(q_base + d2, mask=mask_2d, other=0.0).to(tl.float32)
            y1 = x1 * c[None, :] - x2 * s[None, :]
            y2 = x2 * c[None, :] + x1 * s[None, :]
            tl.store(oq_base + d1, y1.to(q_dtype), mask=mask_2d)
            tl.store(oq_base + d2, y2.to(q_dtype), mask=mask_2d)
        else:
            x1 = tl.load(q_base + d1.to(tl.int64) * stride_q_d, mask=mask_2d, other=0.0).to(tl.float32)
            x2 = tl.load(q_base + d2.to(tl.int64) * stride_q_d, mask=mask_2d, other=0.0).to(tl.float32)
            y1 = x1 * c[None, :] - x2 * s[None, :]
            y2 = x2 * c[None, :] + x1 * s[None, :]
            tl.store(oq_base + d1.to(tl.int64) * stride_oq_d, y1.to(q_dtype), mask=mask_2d)
            tl.store(oq_base + d2.to(tl.int64) * stride_oq_d, y2.to(q_dtype), mask=mask_2d)

        if ROTARY_DIM < HEAD_SIZE:
            t_offs = tl.arange(0, BLOCK_TAIL)
            t_mask = h_mask[:, None] & ((ROTARY_DIM + t_offs[None, :]) < HEAD_SIZE)
            dt = h_base + (ROTARY_DIM + t_offs[None, :])
            if IS_CONTIG:
                xt = tl.load(q_base + dt, mask=t_mask, other=0.0)
                tl.store(oq_base + dt, xt, mask=t_mask)
            else:
                xt = tl.load(q_base + dt.to(tl.int64) * stride_q_d, mask=t_mask, other=0.0)
                tl.store(oq_base + dt.to(tl.int64) * stride_oq_d, xt, mask=t_mask)

    for h_start in range(0, hk, BLOCK_HK):
        h_offs = h_start + tl.arange(0, BLOCK_HK)
        h_mask = h_offs < hk
        mask_2d = h_mask[:, None] & f_mask[None, :]
        h_base = h_offs[:, None] * HEAD_SIZE
        if IS_NEOX:
            d1 = h_base + f[None, :]
            d2 = h_base + (HALF + f[None, :])
        else:
            d1 = h_base + 2 * f[None, :]
            d2 = d1 + 1

        if IS_CONTIG:
            x1 = tl.load(k_base + d1, mask=mask_2d, other=0.0).to(tl.float32)
            x2 = tl.load(k_base + d2, mask=mask_2d, other=0.0).to(tl.float32)
            y1 = x1 * c[None, :] - x2 * s[None, :]
            y2 = x2 * c[None, :] + x1 * s[None, :]
            tl.store(ok_base + d1, y1.to(k_dtype), mask=mask_2d)
            tl.store(ok_base + d2, y2.to(k_dtype), mask=mask_2d)
        else:
            x1 = tl.load(k_base + d1.to(tl.int64) * stride_k_d, mask=mask_2d, other=0.0).to(tl.float32)
            x2 = tl.load(k_base + d2.to(tl.int64) * stride_k_d, mask=mask_2d, other=0.0).to(tl.float32)
            y1 = x1 * c[None, :] - x2 * s[None, :]
            y2 = x2 * c[None, :] + x1 * s[None, :]
            tl.store(ok_base + d1.to(tl.int64) * stride_ok_d, y1.to(k_dtype), mask=mask_2d)
            tl.store(ok_base + d2.to(tl.int64) * stride_ok_d, y2.to(k_dtype), mask=mask_2d)

        if ROTARY_DIM < HEAD_SIZE:
            t_offs = tl.arange(0, BLOCK_TAIL)
            t_mask = h_mask[:, None] & ((ROTARY_DIM + t_offs[None, :]) < HEAD_SIZE)
            dt = h_base + (ROTARY_DIM + t_offs[None, :])
            if IS_CONTIG:
                xt = tl.load(k_base + dt, mask=t_mask, other=0.0)
                tl.store(ok_base + dt, xt, mask=t_mask)
            else:
                xt = tl.load(k_base + dt.to(tl.int64) * stride_k_d, mask=t_mask, other=0.0)
                tl.store(ok_base + dt.to(tl.int64) * stride_ok_d, xt, mask=t_mask)


class Model(nn.Module):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        mrope_section: list[int],
        mrope_interleaved: bool = False,
        is_neox_style: bool = True,
    ) -> None:
        super().__init__()
        self.head_size = int(head_size)
        self.rotary_dim = int(rotary_dim)
        self.half = self.rotary_dim // 2
        self.mrope_section = [int(x) for x in mrope_section]
        self.sec0 = self.mrope_section[0]
        self.sec1 = self.mrope_section[1]
        self.sec2 = self.mrope_section[2]
        self.mrope_interleaved = bool(mrope_interleaved)
        self.is_neox_style = bool(is_neox_style)
        self.block_half = triton.next_power_of_2(self.half)
        self.no_mask_f = self.half == self.block_half
        tail = self.head_size - self.rotary_dim
        self.block_tail = triton.next_power_of_2(tail) if tail > 0 else 1

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        tokens = q.shape[0]
        hq = q.shape[1] // self.head_size
        hk = k.shape[1] // self.head_size
        out_q = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        out_k = torch.empty(k.shape, dtype=k.dtype, device=k.device)

        if tokens == 0:
            return {"q": out_q, "k": out_k}

        sq_t, sq_d = q.stride(0), q.stride(1)
        sk_t, sk_d = k.stride(0), k.stride(1)
        soq_t, soq_d = out_q.stride(0), out_q.stride(1)
        sok_t, sok_d = out_k.stride(0), out_k.stride(1)
        sc_a, sc_t, sc_f = cos.stride(0), cos.stride(1), cos.stride(2)
        ss_a, ss_t, ss_f = sin.stride(0), sin.stride(1), sin.stride(2)

        is_contig = (
            sq_d == 1
            and sk_d == 1
            and soq_d == 1
            and sok_d == 1
            and sc_f == 1
            and ss_f == 1
        )
        block_hq = min(16, max(1, triton.next_power_of_2(hq)))
        block_hk = min(16, max(1, triton.next_power_of_2(hk)))
        no_hq_loop = hq <= block_hq
        no_hk_loop = hk <= block_hk

        total_bytes = (
            tokens * (q.shape[1] + k.shape[1]) * q.element_size() * 2
            + tokens * self.half * cos.element_size() * 2
        )
        streaming = total_bytes > 41 * 1024 * 1024

        _mrope_fused_kernel[(tokens,)](
            q,
            k,
            cos,
            sin,
            out_q,
            out_k,
            sq_t,
            sq_d,
            sk_t,
            sk_d,
            soq_t,
            soq_d,
            sok_t,
            sok_d,
            sc_a,
            sc_t,
            sc_f,
            ss_a,
            ss_t,
            ss_f,
            tokens,
            hq,
            hk,
            HEAD_SIZE=self.head_size,
            ROTARY_DIM=self.rotary_dim,
            HALF=self.half,
            SEC0=self.sec0,
            SEC1=self.sec1,
            SEC2=self.sec2,
            MROPE_INTERLEAVED=self.mrope_interleaved,
            IS_NEOX=self.is_neox_style,
            IS_CONTIG=is_contig,
            BLOCK_HQ=block_hq,
            BLOCK_HK=block_hk,
            BLOCK_HALF=self.block_half,
            BLOCK_TAIL=self.block_tail,
            NO_HQ_LOOP=no_hq_loop,
            NO_HK_LOOP=no_hk_loop,
            NO_MASK_F=self.no_mask_f,
            NO_MASK_Q=(hq == block_hq),
            NO_MASK_K=(hk == block_hk),
            STREAMING=streaming,
            num_warps=4,
        )
        return {"q": out_q, "k": out_k}
