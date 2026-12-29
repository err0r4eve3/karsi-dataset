import math
import torch
import triton
import triton.language as tl

LOG2E: tl.constexpr = 1.4426950408889634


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
    TOPK: tl.constexpr,
    D_CKV: tl.constexpr, D_KPE: tl.constexpr,
    BLOCK_K: tl.constexpr, H: tl.constexpr,
):
    # One program per (token, head): load K in BLOCK_K chunks directly from
    # the page cache (gather via sparse_indices), compute QK logits, and
    # online-softmax accumulate O.
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_k = tl.arange(0, BLOCK_K)
    offs_d1 = tl.arange(0, D_CKV)  # 512
    offs_d2 = tl.arange(0, D_KPE)  # 64

    qn_ptrs = Q_no + pid_b * stride_qn_b + pid_h * stride_qn_h
    qp_ptrs = Q_pe + pid_b * stride_qp_b + pid_h * stride_qp_h

    # accumulate in fp32
    m_i = tl.full([H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([H], dtype=tl.float32)
    acc = tl.zeros([H, D_CKV], dtype=tl.float32)

    qn = tl.load(qn_ptrs + offs_d1 * stride_qn_d).to(tl.float32)
    qp = tl.load(qp_ptrs + offs_d2 * stride_qp_d).to(tl.float32)

    idx_base = IDX + pid_b * stride_idx_b

    # H = D_CKV // D_KPE = 8 halves; each half covers 64 ckv dims + 64 kpe dims
    for k0 in tl.range(0, TOPK, BLOCK_K):
        idx = tl.load(idx_base + (k0 + offs_k) * stride_idx_t)
        valid = idx >= 0
        idx = tl.where(valid, idx, 0)

        # Load K chunk: [BLOCK_K, 64] slices for each half
        kc_ptrs = Kc + idx[:, None] * stride_kc_p + offs_d2[None, :] * stride_kc_d
        kp_ptrs = Kp + idx[:, None] * stride_kp_p + offs_d2[None, :] * stride_kp_d

        for h in tl.static_range(H):
            kc = tl.load(kc_ptrs + h * (64 * stride_kc_d), mask=valid[:, None], other=0.0).to(tl.float32)
            kp = tl.load(kp_ptrs + h * (64 * stride_kp_d), mask=valid[:, None], other=0.0).to(tl.float32)

            # q slice for this half: qn[h*64:(h+1)*64], qp
            qn_h = tl.sum(tl.where(tl.arange(0, H)[:, None] == h, qn.reshape(H, 64), 0.0), axis=0)
            qp_h = qp  # 64 dims, same for all halves

            logits = tl.sum(kc * qn_h[None, :], axis=1) + tl.sum(kp * qp_h[None, :], axis=1)
            logits = logits * sm_scale
            logits = tl.where(valid, logits, float("-inf"))

            m_new = tl.maximum(m_i[h], tl.max(logits, axis=0))
            p = tl.exp2((logits - m_new) * LOG2E)
            alpha = tl.exp2((m_i[h] - m_new) * LOG2E)
            l_new = l_i[h] * alpha + tl.sum(p, axis=0)
            acc_h = tl.reshape(acc, (H, 64))
            acc_h = tl.where(tl.arange(0, H)[:, None] == h, (acc_h * alpha[:, None] + tl.sum(p[:, None] * kc, axis=0)[None, :]), acc_h)
            acc = tl.reshape(acc_h, (D_CKV,))
            m_i = tl.where(tl.arange(0, H) == h, m_new, m_i)
            l_i = tl.where(tl.arange(0, H) == h, l_new, l_i)

    for h in tl.static_range(H):
        o_h = tl.sum(tl.where(tl.arange(0, H)[:, None] == h, tl.reshape(acc, (H, 64)), 0.0), axis=0) / l_i[h]
        tl.store(O + pid_b * stride_o_b + pid_h * stride_o_h + h * 64 + offs_d2 * stride_o_d, o_h.to(tl.bfloat16))

    lse = m_i / LOG2 + tl.log2(l_i)
    tl.store(LSE + pid_b * stride_lse_b + pid_h * stride_lse_h + tl.arange(0, H), lse)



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
        TOPK=2048, D_CKV=512, D_KPE=64, BLOCK_K=64, H=8,
        num_warps=8, num_stages=2,
    )

    return o, lse
