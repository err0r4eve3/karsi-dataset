# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM, monotonic physical thresholds).
import torch
import math
import triton
import triton.language as tl

# --- Specialist v0 (dsa_sparse_attention-wave2a-s0002) ---
@triton.jit
def spec_v0_dsa_tok_kernel(
    qn_ptr, qp_ptr, ckv_ptr, kpe_ptr, idx_ptr, out_ptr, lse_ptr,
    sm_scale,
    stride_qnt, stride_qnh, stride_qnd,
    stride_qpt, stride_qph, stride_qpd,
    stride_ckp, stride_cks, stride_ckd,
    stride_kpp, stride_kps, stride_kpd,
    stride_it, stride_itk,
    stride_ot, stride_oh, stride_od,
    TOPK: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    D_CKV: tl.constexpr,
    D_KPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    t = tl.program_id(0)
    offs_h = tl.arange(0, NUM_HEADS)
    offs_d = tl.arange(0, D_CKV)
    offs_p = tl.arange(0, D_KPE)

    qn = tl.load(qn_ptr + t * stride_qnt + offs_h[:, None] * stride_qnh + offs_d[None, :] * stride_qnd)
    qp = tl.load(qp_ptr + t * stride_qpt + offs_h[:, None] * stride_qph + offs_p[None, :] * stride_qpd)

    m_i = tl.full([NUM_HEADS], float("-inf"), tl.float32)
    l_i = tl.zeros([NUM_HEADS], tl.float32)
    acc = tl.zeros([NUM_HEADS, D_CKV], tl.float32)

    idx_base = idx_ptr + t * stride_it

    for start in range(0, TOPK, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        idx = tl.load(idx_base + offs_n * stride_itk)
        valid = idx >= 0
        safe = tl.where(valid, idx, 0)
        page = (safe // PAGE_SIZE).to(tl.int64)
        poff = (safe % PAGE_SIZE).to(tl.int64)
        cbase = page * stride_ckp + poff * stride_cks
        pbase = page * stride_kpp + poff * stride_kps

        kn = tl.load(ckv_ptr + cbase[:, None] + offs_d[None, :] * stride_ckd,
                     mask=valid[:, None], other=0.0)
        kp = tl.load(kpe_ptr + pbase[:, None] + offs_p[None, :] * stride_kpd,
                     mask=valid[:, None], other=0.0)

        logits = tl.dot(qn, tl.trans(kn)) + tl.dot(qp, tl.trans(kp))
        logits = logits * (sm_scale * LOG2E)
        logits = tl.where(valid[None, :], logits, float("-inf"))

        blk_max = tl.max(logits, axis=1)
        m_new = tl.maximum(m_i, blk_max)
        alpha = tl.where(m_new > float("-inf"), tl.exp2(m_i - m_new), 0.0)
        p = tl.where(valid[None, :], tl.exp2(logits - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kn)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(out_ptr + t * stride_ot + offs_h[:, None] * stride_oh + offs_d[None, :] * stride_od,
             out.to(tl.bfloat16))
    lse = m_i + tl.log2(l_i)
    tl.store(lse_ptr + t * NUM_HEADS + offs_h, lse)


@torch.no_grad()
def bucket_variant0_run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    num_pages, page_size, _ = ckv_cache.shape
    topk = sparse_indices.shape[-1]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 64
    assert topk == 2048
    assert sparse_indices.shape[0] == num_tokens
    assert sparse_indices.shape[-1] == topk
    assert ckv_cache.shape[1] == page_size

    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=q_nope.device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=q_nope.device)

    grid = (num_tokens,)
    spec_v0_dsa_tok_kernel[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        TOPK=topk,
        NUM_HEADS=num_qo_heads,
        D_CKV=head_dim_ckv,
        D_KPE=head_dim_kpe,
        PAGE_SIZE=page_size,
        BLOCK_N=16,
        num_warps=8,
        num_stages=1,
    )
    return out, lse

# --- Specialist v1 (dsa_sparse_attention-wave2a-s0003) ---
@triton.jit
def spec_v1_dsa_kernel(
    qn_ptr, qp_ptr, ckv_ptr, kpe_ptr, idx_ptr, out_ptr, lse_ptr,
    sm_scale,
    stride_qnt, stride_qnh, stride_qnd,
    stride_qpt, stride_qph, stride_qpd,
    stride_ckp, stride_cks, stride_ckd,
    stride_kpp, stride_kps, stride_kpd,
    stride_it, stride_itk,
    stride_ot, stride_oh, stride_od,
    TOPK: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    D_CKV: tl.constexpr,
    D_KPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    C_INNER1: tl.constexpr,
    K_INNER1: tl.constexpr,
    C_ALIGN: tl.constexpr,
    K_ALIGN: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    pid = tl.program_id(0)
    t = pid // NUM_HEADS
    h = pid % NUM_HEADS
    offs_d = tl.arange(0, D_CKV)
    offs_p = tl.arange(0, D_KPE)

    qn = tl.load(qn_ptr + t * stride_qnt + h * stride_qnh + offs_d * stride_qnd).to(tl.float32)
    qp = tl.load(qp_ptr + t * stride_qpt + h * stride_qph + offs_p * stride_qpd).to(tl.float32)

    m_i = tl.full([], float("-inf"), tl.float32)
    l_i = tl.full([], 0.0, tl.float32)
    acc = tl.zeros([D_CKV], dtype=tl.float32)
    idx_base = idx_ptr + t * stride_it

    for start in range(0, TOPK, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        idx = tl.load(idx_base + offs_n * stride_itk)
        valid = idx >= 0
        safe = tl.where(valid, idx, 0)
        poff = safe % PAGE_SIZE
        page = safe // PAGE_SIZE
        cbase = page * stride_ckp + poff * stride_cks
        kbase = page * stride_kpp + poff * stride_kps
        if C_ALIGN > 1:
            cbase = tl.multiple_of(cbase, C_ALIGN)
        if K_ALIGN > 1:
            kbase = tl.multiple_of(kbase, K_ALIGN)
        if C_INNER1:
            kn = tl.load(ckv_ptr + cbase[:, None] + offs_d[None, :], mask=valid[:, None], other=0.0)
        else:
            kn = tl.load(ckv_ptr + cbase[:, None] + offs_d[None, :] * stride_ckd, mask=valid[:, None], other=0.0)
        if K_INNER1:
            kp = tl.load(kpe_ptr + kbase[:, None] + offs_p[None, :], mask=valid[:, None], other=0.0)
        else:
            kp = tl.load(kpe_ptr + kbase[:, None] + offs_p[None, :] * stride_kpd, mask=valid[:, None], other=0.0)

        knf = kn.to(tl.float32)
        logits = tl.sum(knf * qn[None, :], axis=1) + tl.sum(kp.to(tl.float32) * qp[None, :], axis=1)
        logits = logits * (sm_scale * LOG2E)
        logits = tl.where(valid, logits, float("-inf"))

        blk_max = tl.max(logits, axis=0)
        m_new = tl.maximum(m_i, blk_max)
        alpha = tl.where(m_new > float("-inf"), tl.exp2(m_i - m_new), 0.0)
        p = tl.where(valid, tl.exp2(logits - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * knf, axis=0)
        m_i = m_new

    o_off = t * stride_ot + h * stride_oh
    tl.store(out_ptr + o_off + offs_d * stride_od, (acc / l_i).to(tl.bfloat16))
    tl.store(lse_ptr + t * NUM_HEADS + h, m_i + tl.log2(l_i))


@torch.no_grad()
def bucket_variant1_run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    num_pages, page_size, _ = ckv_cache.shape
    topk = sparse_indices.shape[-1]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 64
    assert topk == 2048
    assert sparse_indices.shape[0] == num_tokens
    assert sparse_indices.shape[-1] == topk
    assert ckv_cache.shape[1] == page_size

    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=q_nope.device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=q_nope.device)

    C_INNER1 = ckv_cache.stride(2) == 1
    K_INNER1 = kpe_cache.stride(2) == 1
    C_ALIGN = 8 if (ckv_cache.stride(0) % 8 == 0 and ckv_cache.stride(1) % 8 == 0) else 1
    K_ALIGN = 8 if (kpe_cache.stride(0) % 8 == 0 and kpe_cache.stride(1) % 8 == 0) else 1

    grid = (num_tokens * num_qo_heads,)
    spec_v1_dsa_kernel[grid](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        TOPK=topk,
        NUM_HEADS=num_qo_heads,
        D_CKV=head_dim_ckv,
        D_KPE=head_dim_kpe,
        PAGE_SIZE=page_size,
        BLOCK_N=8,
        C_INNER1=C_INNER1,
        K_INNER1=K_INNER1,
        C_ALIGN=C_ALIGN,
        K_ALIGN=K_ALIGN,
        num_warps=4,
        num_stages=1,
    )
    return out, lse

BUCKET_NUMEL_THRESHOLDS = (
    (238725632, 1),
)

def select_bucket_slot(args, kwargs) -> int:
    numel = 0
    for a in args:
        if torch.is_tensor(a):
            numel += a.numel()
    if numel == 0 and kwargs:
        for a in kwargs.values():
            if torch.is_tensor(a):
                numel += a.numel()
    if numel <= 238725632:
        return 1
    return 0

def run(*args, **kwargs):
    slot = select_bucket_slot(args, kwargs)
    if slot == 1:
        return bucket_variant1_run(*args, **kwargs)
    return bucket_variant0_run(*args, **kwargs)
