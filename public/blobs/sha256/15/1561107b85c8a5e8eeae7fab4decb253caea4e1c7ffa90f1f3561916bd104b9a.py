# Synthesized by kernel-agent-rsi Python per-bucket static router (zero-LLM, monotonic physical thresholds).
import torch
import triton
import triton.language as tl

# --- Specialist v0 (w6L-dsa-glm53-s0007) ---
SPEC_V0_INV_LN2 = tl.constexpr(1.4426950408889634)


@triton.jit
def spec_v0_compact_idx(idx_ptr, packed_ptr, cnt_ptr, s_idx_tok, TOPK: tl.constexpr):
    tok = tl.program_id(0)
    offs = tl.arange(0, TOPK)
    idx = tl.load(idx_ptr + tok * s_idx_tok + offs)
    valid = idx >= 0
    pos = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    tl.store(packed_ptr + tok * TOPK + pos, idx, mask=valid)
    tl.store(cnt_ptr + tok, tl.sum(valid.to(tl.int32), axis=0))


@triton.jit
def spec_v0_dsa_fused(q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, packed_ptr, cnt_ptr, out_ptr, lse_ptr,
               sm_scale,
               s_qn_tok, s_qn_h, s_qp_tok, s_qp_h,
               s_ckv_pg, s_ckv_row, s_kpe_pg, s_kpe_row,
               s_idx_tok, s_out_tok, s_out_h,
               NUM_HEADS: tl.constexpr, D_CKV: tl.constexpr, D_KPE: tl.constexpr,
               TOPK: tl.constexpr, PAGE: tl.constexpr, BLOCK_K: tl.constexpr):
    tok = tl.program_id(0)
    offs_h = tl.arange(0, NUM_HEADS)
    offs_k = tl.arange(0, BLOCK_K)
    offs_e = tl.arange(0, D_KPE)
    offs_d = tl.arange(0, D_CKV)

    qn = tl.load(q_nope_ptr + tok * s_qn_tok + offs_h[:, None] * s_qn_h + offs_d[None, :])
    qp = tl.load(q_pe_ptr + tok * s_qp_tok + offs_h[:, None] * s_qp_h + offs_e[None, :])

    m_i = tl.full([NUM_HEADS], float('-inf'), tl.float32)
    l_i = tl.zeros([NUM_HEADS], tl.float32)
    acc = tl.zeros([NUM_HEADS, D_CKV], tl.float32)

    cnt = tl.load(cnt_ptr + tok)
    idx_base = packed_ptr + tok * TOPK
    n_iter = (cnt + BLOCK_K - 1) // BLOCK_K
    for k0 in range(0, n_iter * BLOCK_K, BLOCK_K):
        valid = (k0 + offs_k) < cnt
        idx = tl.load(idx_base + k0 + offs_k, mask=valid, other=-1)
        page = idx // PAGE
        row = idx % PAGE
        koff = page * s_ckv_pg + row * s_ckv_row
        poff = page * s_kpe_pg + row * s_kpe_row

        kcT = tl.load(ckv_ptr + koff[None, :] + offs_d[:, None],
                      mask=valid[None, :], other=0.0)
        kpT = tl.load(kpe_ptr + poff[None, :] + offs_e[:, None],
                      mask=valid[None, :], other=0.0)
        lg = tl.dot(qn, kcT) + tl.dot(qp, kpT)
        lg = lg * sm_scale
        lg = tl.where(valid[None, :], lg, float('-inf'))

        m_new = tl.maximum(m_i, tl.max(lg, axis=1))
        m_safe = tl.where(m_new == float('-inf'), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(lg - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        kcV = tl.load(ckv_ptr + koff[:, None] + offs_d[None, :],
                      mask=valid[:, None], other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), kcV, acc)
        m_i = m_safe

    lse = (m_i + tl.log(l_i)) * SPEC_V0_INV_LN2
    tl.store(lse_ptr + tok * NUM_HEADS + offs_h, lse)
    out = acc / l_i[:, None]
    tl.store(out_ptr + tok * s_out_tok + offs_h[:, None] * s_out_h + offs_d[None, :],
             out.to(tl.bfloat16))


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

    device = q_nope.device
    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv),
                      dtype=torch.bfloat16, device=device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=device)
    packed = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    counts = torch.empty((num_tokens,), dtype=torch.int32, device=device)

    spec_v0_compact_idx[(num_tokens,)](
        sparse_indices, packed, counts, sparse_indices.stride(0), TOPK=topk,
        num_warps=4,
    )

    spec_v0_dsa_fused[(num_tokens,)](
        q_nope, q_pe, ckv_cache, kpe_cache, packed, counts, out, lse, sm_scale,
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv_cache.stride(0), ckv_cache.stride(1),
        kpe_cache.stride(0), kpe_cache.stride(1),
        sparse_indices.stride(0),
        out.stride(0), out.stride(1),
        NUM_HEADS=num_qo_heads, D_CKV=head_dim_ckv, D_KPE=head_dim_kpe,
        TOPK=topk, PAGE=page_size, BLOCK_K=32,
        num_warps=8, num_stages=1,
    )
    return out, lse

# --- Specialist v1 (w6L-dsa-glm53-s0003) ---
SPEC_V1_INV_LN2 = tl.constexpr(1.4426950408889634)


@triton.jit
def spec_v1_dsa_fused(q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, idx_ptr, out_ptr, lse_ptr,
               sm_scale,
               s_qn_tok, s_qn_h, s_qp_tok, s_qp_h,
               s_ckv_pg, s_ckv_row, s_kpe_pg, s_kpe_row,
               s_idx_tok, s_out_tok, s_out_h,
               NUM_HEADS: tl.constexpr, D_CKV: tl.constexpr, D_KPE: tl.constexpr,
               TOPK: tl.constexpr, PAGE: tl.constexpr, BLOCK_K: tl.constexpr):
    tok = tl.program_id(0)
    offs_h = tl.arange(0, NUM_HEADS)
    offs_k = tl.arange(0, BLOCK_K)
    offs_e = tl.arange(0, D_KPE)
    offs_d = tl.arange(0, D_CKV)

    qn = tl.load(q_nope_ptr + tok * s_qn_tok + offs_h[:, None] * s_qn_h + offs_d[None, :])
    qp = tl.load(q_pe_ptr + tok * s_qp_tok + offs_h[:, None] * s_qp_h + offs_e[None, :])

    m_i = tl.full([NUM_HEADS], float('-inf'), tl.float32)
    l_i = tl.zeros([NUM_HEADS], tl.float32)
    acc = tl.zeros([NUM_HEADS, D_CKV], tl.float32)

    idx_base = idx_ptr + tok * s_idx_tok
    for k0 in range(0, TOPK, BLOCK_K):
        idx = tl.load(idx_base + k0 + offs_k)
        valid = idx >= 0
        page = idx // PAGE
        row = idx % PAGE
        koff = page * s_ckv_pg + row * s_ckv_row
        poff = page * s_kpe_pg + row * s_kpe_row

        kcT = tl.load(ckv_ptr + koff[None, :] + offs_d[:, None],
                      mask=valid[None, :], other=0.0)
        kpT = tl.load(kpe_ptr + poff[None, :] + offs_e[:, None],
                      mask=valid[None, :], other=0.0)
        lg = tl.dot(qn, kcT) + tl.dot(qp, kpT)
        lg = lg * sm_scale
        lg = tl.where(valid[None, :], lg, float('-inf'))

        m_new = tl.maximum(m_i, tl.max(lg, axis=1))
        m_safe = tl.where(m_new == float('-inf'), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(lg - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        kcV = tl.load(ckv_ptr + koff[:, None] + offs_d[None, :],
                      mask=valid[:, None], other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), kcV, acc)
        m_i = m_safe

    lse = (m_i + tl.log(l_i)) * SPEC_V1_INV_LN2
    tl.store(lse_ptr + tok * NUM_HEADS + offs_h, lse)
    out = acc / l_i[:, None]
    tl.store(out_ptr + tok * s_out_tok + offs_h[:, None] * s_out_h + offs_d[None, :],
             out.to(tl.bfloat16))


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

    device = q_nope.device
    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv),
                      dtype=torch.bfloat16, device=device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=device)

    spec_v1_dsa_fused[(num_tokens,)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse, sm_scale,
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv_cache.stride(0), ckv_cache.stride(1),
        kpe_cache.stride(0), kpe_cache.stride(1),
        sparse_indices.stride(0),
        out.stride(0), out.stride(1),
        NUM_HEADS=num_qo_heads, D_CKV=head_dim_ckv, D_KPE=head_dim_kpe,
        TOPK=topk, PAGE=page_size, BLOCK_K=32,
        num_warps=8, num_stages=1,
    )
    return out, lse

BUCKET_NUMEL_THRESHOLDS = (
    (237551104, 0),
    (238539776, 1),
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
    if numel <= 237551104:
        return 0
    if numel <= 238539776:
        return 1
    return 0

def run(*args, **kwargs):
    slot = select_bucket_slot(args, kwargs)
    if slot == 1:
        return bucket_variant1_run(*args, **kwargs)
    return bucket_variant0_run(*args, **kwargs)
