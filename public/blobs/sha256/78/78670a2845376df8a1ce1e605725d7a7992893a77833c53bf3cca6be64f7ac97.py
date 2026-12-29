import math
import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _attn_fwd(
    Q_no, Q_pe, Kc, Kp, IDX, O, LSE,
    sm_scale,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_kc_p, stride_kc_s, stride_kc_d,
    stride_kp_p, stride_kp_s, stride_kp_d,
    stride_idx_b, stride_idx_t,
    stride_o_b, stride_o_h, stride_o_d,
    stride_lse_b, stride_lse_h,
    num_tokens, NUM_PAGES: tl.constexpr,
    TOPK: tl.constexpr, PAGE_SIZE: tl.constexpr,
    D_CKV: tl.constexpr, D_KPE: tl.constexpr,
    BLOCK_K: tl.constexpr, H: tl.constexpr,
):
    # One program per (token, head): load K in BLOCK_K chunks directly from
    # the page cache (gather via sparse_indices), compute QK logits, and
    # online-softmax accumulate O.
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_k = tl.arange(0, BLOCK_K)
    offs_h = tl.arange(0, H)
    offs_d1 = tl.arange(0, D_CKV)  # 512
    offs_d2 = tl.arange(0, D_KPE)  # 64

    qn_ptrs = Q_no + pid_b * stride_qn_b + pid_h * stride_qn_h
    qp_ptrs = Q_pe + pid_b * stride_qp_b + pid_h * stride_qp_h

    # accumulate in fp32
    m_i = tl.full([H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([H], dtype=tl.float32)
    acc = tl.zeros([H, D_KPE], dtype=tl.float32)

    qn = tl.load(qn_ptrs + offs_d1 * stride_qn_d).to(tl.float32)
    qp = tl.load(qp_ptrs + offs_d2 * stride_qp_d).to(tl.float32)
    qn2 = tl.reshape(qn, (H, D_KPE))

    idx_base = IDX + pid_b * stride_idx_b

    for k0 in tl.range(0, TOPK, BLOCK_K):
        idx = tl.load(idx_base + (k0 + offs_k) * stride_idx_t)
        valid = idx >= 0
        # idx is a flattened row id into [num_pages*page_size, D]; scale by
        # page_size to get the row within the page cache.
        idx = tl.where(valid, idx, 0) * PAGE_SIZE

        # Load K chunk: [H, BLOCK_K, 64] slices (H=8 halves of ckv + shared kpe)
        kc_ptrs = Kc + idx[None, :, None] * stride_kc_p + offs_h[:, None, None] * (64 * stride_kc_d) + offs_d2[None, None, :] * stride_kc_d
        kp_ptrs = Kp + idx[None, :, None] * stride_kp_p + offs_d2[None, None, :] * stride_kp_d

        kc = tl.load(kc_ptrs, mask=valid[None, :, None], other=0.0).to(tl.float32)
        kp = tl.load(kp_ptrs, mask=valid[None, :, None], other=0.0).to(tl.float32)

        logits = tl.sum(kc * qn2[:, None, :], axis=2) + tl.sum(kp * qp[None, None, :], axis=2)
        logits = logits * sm_scale  # [H, BLOCK_K]
        logits = tl.where(valid[None, :], logits, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
        p = tl.exp2((logits - m_new[:, None]) * LOG2E)
        alpha = tl.exp2((m_i - m_new) * LOG2E)
        l_new = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.sum(p[:, None, :] * kc, axis=2)
        m_i = m_new
        l_i = l_new

    o = tl.reshape(acc / l_i[:, None], (D_CKV,))
    tl.store(O + pid_b * stride_o_b + pid_h * stride_o_h + offs_d1 * stride_o_d, o.to(tl.bfloat16))

    lse = m_i * (1.0 / 0.6931471805599453) + tl.log2(l_i)
    tl.store(LSE + pid_b * stride_lse_b + pid_h * stride_lse_h + offs_h, lse)



@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    num_pages, page_size, _ = ckv_cache.shape
    topk = sparse_indices.shape[-1]

    device = q_nope.device
    n = num_tokens
    h = num_qo_heads

    o = torch.empty((n, h, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((n, h), dtype=torch.float32, device=device)

    _attn_fwd[(n, h)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, o, lse,
        sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        o.stride(0), o.stride(1), o.stride(2),
        lse.stride(0), lse.stride(1),
        num_tokens, num_pages,
        TOPK=2048, D_CKV=512, D_KPE=64, BLOCK_K=64, H=8, PAGE_SIZE=64,
        num_warps=8, num_stages=2,
    )

    return o, lse
