import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr,
    kv_indptr_ptr, kv_indices_ptr,
    out_ptr, lse_ptr,
    partial_acc_ptr, partial_m_ptr, partial_l_ptr,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_o_b, stride_o_h, stride_o_d,
    sm_scale_log2e,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    D_PE: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    beg = tl.load(kv_indptr_ptr + b)
    end = tl.load(kv_indptr_ptr + b + 1)
    L = end - beg
    chunk = (L + NUM_SPLITS - 1) // NUM_SPLITS
    t0 = s * chunk
    t1 = tl.minimum(L, t0 + chunk)

    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    offs_pe = tl.arange(0, D_PE)

    m_i = tl.full([H], -float("inf"), tl.float32)
    l_i = tl.zeros([H], tl.float32)
    acc = tl.zeros([H, D], tl.float32)

    for start in range(t0, t1, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < t1
        tok = tl.load(kv_indices_ptr + beg + offs_n, mask=mask_n, other=0)

        qk = tl.zeros([H, BLOCK_N], tl.float32)
        for k0 in range(0, D, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            qn_k = tl.load(q_nope_ptr + b * stride_qn_b
                           + offs_h[:, None] * stride_qn_h
                           + offs_k[None, :] * stride_qn_d)
            kc_k = tl.load(ckv_ptr + tok[:, None] * stride_ckv_p
                           + offs_k[None, :] * stride_ckv_d,
                           mask=mask_n[:, None], other=0.0)
            qk += tl.dot(qn_k, tl.trans(kc_k), out_dtype=tl.float32)

        qp = tl.load(q_pe_ptr + b * stride_qp_b
                     + offs_h[:, None] * stride_qp_h
                     + offs_pe[None, :] * stride_qp_d)
        kp = tl.load(kpe_ptr + tok[:, None] * stride_kpe_p
                     + offs_pe[None, :] * stride_kpe_d,
                     mask=mask_n[:, None], other=0.0)
        qk += tl.dot(qp, tl.trans(kp), out_dtype=tl.float32)
        qk = qk * sm_scale_log2e
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        kc = tl.load(ckv_ptr + tok[:, None] * stride_ckv_p
                     + offs_d[None, :] * stride_ckv_d,
                     mask=mask_n[:, None], other=0.0)
        acc = acc + tl.dot(p.to(tl.bfloat16), kc, out_dtype=tl.float32)
        m_i = m_new

    if NUM_SPLITS == 1:
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = acc * inv_l[:, None]
        out = tl.where(l_i[:, None] > 0.0, out, 0.0)
        lse_safe = tl.where(l_i > 0.0, l_i, 1.0)
        lse = tl.where(l_i > 0.0, m_i + tl.math.log2(lse_safe), -float("inf"))
        tl.store(out_ptr + b * stride_o_b
                 + offs_h[:, None] * stride_o_h
                 + offs_d[None, :] * stride_o_d,
                 out.to(tl.bfloat16))
        tl.store(lse_ptr + b * H + offs_h, lse)
    else:
        pbase = (b * NUM_SPLITS + s)
        tl.store(partial_acc_ptr + pbase * H * D
                 + offs_h[:, None] * D + offs_d[None, :], acc)
        tl.store(partial_m_ptr + pbase * H + offs_h, m_i)
        tl.store(partial_l_ptr + pbase * H + offs_h, l_i)


@triton.jit
def _mla_reduce_kernel(
    partial_acc_ptr, partial_m_ptr, partial_l_ptr,
    out_ptr, lse_ptr,
    stride_o_b, stride_o_h, stride_o_d,
    NUM_SPLITS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_h = tl.arange(0, H)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    base = b * NUM_SPLITS

    m_global = tl.full([H], -float("inf"), tl.float32)
    for sp in range(NUM_SPLITS):
        m_s = tl.load(partial_m_ptr + (base + sp) * H + offs_h)
        m_global = tl.maximum(m_global, m_s)

    l_global = tl.zeros([H], tl.float32)
    acc = tl.zeros([H, BLOCK_D], tl.float32)
    for sp in range(NUM_SPLITS):
        m_s = tl.load(partial_m_ptr + (base + sp) * H + offs_h)
        l_s = tl.load(partial_l_ptr + (base + sp) * H + offs_h)
        w = tl.where(l_s > 0.0, tl.math.exp2(m_s - m_global), 0.0)
        l_global += l_s * w
        acc_s = tl.load(partial_acc_ptr + (base + sp) * H * D
                        + offs_h[:, None] * D + offs_d[None, :],
                        mask=(l_s > 0.0)[:, None], other=0.0)
        acc += acc_s * w[:, None]

    inv_l = tl.where(l_global > 0.0, 1.0 / l_global, 0.0)
    out = acc * inv_l[:, None]
    tl.store(out_ptr + b * stride_o_b
             + offs_h[:, None] * stride_o_h
             + offs_d[None, :] * stride_o_d,
             out.to(tl.bfloat16))
    if pid_d == 0:
        lse_safe = tl.where(l_global > 0.0, l_global, 1.0)
        lse = tl.where(l_global > 0.0, m_global + tl.math.log2(lse_safe), -float("inf"))
        tl.store(lse_ptr + b * H + offs_h, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    device = q_nope.device

    output = torch.zeros(
        (batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device
    )
    lse = torch.full(
        (batch_size, num_qo_heads), -float("inf"), dtype=torch.float32, device=device
    )

    BLOCK_N = 32
    num_kv = kv_indices.shape[0]
    if num_kv <= 32:
        S = 1
    elif batch_size <= 2:
        S = 32
    elif batch_size <= 4:
        S = 16
    else:
        S = 16

    if S > 1:
        partial_acc = torch.empty(
            (batch_size, S, num_qo_heads, head_dim_ckv), dtype=torch.float32, device=device
        )
        partial_m = torch.empty(
            (batch_size, S, num_qo_heads), dtype=torch.float32, device=device
        )
        partial_l = torch.empty(
            (batch_size, S, num_qo_heads), dtype=torch.float32, device=device
        )
    else:
        partial_acc = output
        partial_m = lse
        partial_l = lse

    _mla_decode_kernel[(batch_size, S)](
        q_nope, q_pe, ckv_cache, kpe_cache,
        kv_indptr, kv_indices,
        output, lse,
        partial_acc, partial_m, partial_l,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        float(sm_scale) * 1.4426950408889634,
        BLOCK_N=BLOCK_N,
        BLOCK_K=64,
        NUM_SPLITS=S,
        H=num_qo_heads,
        D=head_dim_ckv,
        D_PE=head_dim_kpe,
        num_warps=8,
        num_stages=1,
    )
    if S > 1:
        _mla_reduce_kernel[(batch_size, 4)](
            partial_acc, partial_m, partial_l,
            output, lse,
            output.stride(0), output.stride(1), output.stride(2),
            NUM_SPLITS=S,
            H=num_qo_heads,
            D=head_dim_ckv,
            BLOCK_D=head_dim_ckv // 4,
            num_warps=4,
            num_stages=1,
        )
    return output, lse
