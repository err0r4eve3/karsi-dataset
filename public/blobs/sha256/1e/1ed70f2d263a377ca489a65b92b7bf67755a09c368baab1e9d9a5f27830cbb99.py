import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _dsa_splitkv_stage1(
    Q_nope_ptr,
    Q_pe_ptr,
    Ckv_ptr,
    Kpe_ptr,
    Idx_ptr,
    Mid_out_ptr,
    Mid_lse_ptr,
    stride_qn_t, stride_qn_h, stride_qn_d,
    stride_qp_t, stride_qp_h, stride_qp_d,
    stride_c_p, stride_c_s, stride_c_d,
    stride_k_p, stride_k_s, stride_k_d,
    stride_i_t, stride_i_k,
    stride_mo_t, stride_mo_s, stride_mo_h, stride_mo_d,
    stride_ml_t, stride_ml_s, stride_ml_h,
    sm_scale_log2,
    TOPK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D_CKV: tl.constexpr,
    D_KPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tok_id = tl.program_id(0)
    h_grp = tl.program_id(1)
    split_id = tl.program_id(2)

    h0 = h_grp * 8
    chunk_k = TOPK // SPLIT_K
    k_start = split_id * chunk_k
    k_end = k_start + chunk_k

    offs_d = tl.arange(0, D_CKV)
    offs_p = tl.arange(0, D_KPE)

    qn_base = Q_nope_ptr + tok_id * stride_qn_t + offs_d * stride_qn_d
    qp_base = Q_pe_ptr + tok_id * stride_qp_t + offs_p * stride_qp_d

    q0 = tl.load(qn_base + (h0 + 0) * stride_qn_h)
    q1 = tl.load(qn_base + (h0 + 1) * stride_qn_h)
    q2 = tl.load(qn_base + (h0 + 2) * stride_qn_h)
    q3 = tl.load(qn_base + (h0 + 3) * stride_qn_h)
    q4 = tl.load(qn_base + (h0 + 4) * stride_qn_h)
    q5 = tl.load(qn_base + (h0 + 5) * stride_qn_h)
    q6 = tl.load(qn_base + (h0 + 6) * stride_qn_h)
    q7 = tl.load(qn_base + (h0 + 7) * stride_qn_h)

    p0 = tl.load(qp_base + (h0 + 0) * stride_qp_h)
    p1 = tl.load(qp_base + (h0 + 1) * stride_qp_h)
    p2 = tl.load(qp_base + (h0 + 2) * stride_qp_h)
    p3 = tl.load(qp_base + (h0 + 3) * stride_qp_h)
    p4 = tl.load(qp_base + (h0 + 4) * stride_qp_h)
    p5 = tl.load(qp_base + (h0 + 5) * stride_qp_h)
    p6 = tl.load(qp_base + (h0 + 6) * stride_qp_h)
    p7 = tl.load(qp_base + (h0 + 7) * stride_qp_h)

    m0 = -float("inf")
    m1 = -float("inf")
    m2 = -float("inf")
    m3 = -float("inf")
    m4 = -float("inf")
    m5 = -float("inf")
    m6 = -float("inf")
    m7 = -float("inf")
    l0 = 0.0
    l1 = 0.0
    l2 = 0.0
    l3 = 0.0
    l4 = 0.0
    l5 = 0.0
    l6 = 0.0
    l7 = 0.0

    acc0 = tl.zeros([D_CKV], dtype=tl.float32)
    acc1 = tl.zeros([D_CKV], dtype=tl.float32)
    acc2 = tl.zeros([D_CKV], dtype=tl.float32)
    acc3 = tl.zeros([D_CKV], dtype=tl.float32)
    acc4 = tl.zeros([D_CKV], dtype=tl.float32)
    acc5 = tl.zeros([D_CKV], dtype=tl.float32)
    acc6 = tl.zeros([D_CKV], dtype=tl.float32)
    acc7 = tl.zeros([D_CKV], dtype=tl.float32)

    idx_base = Idx_ptr + tok_id * stride_i_t
    offs_n = tl.arange(0, BLOCK_N)

    for start_n in range(k_start, k_end, BLOCK_N):
        k_offs = start_n + offs_n
        idx_vec = tl.load(idx_base + k_offs * stride_i_k, mask=k_offs < k_end, other=-1)
        if tl.max(idx_vec, axis=0) >= 0:
            for j in range(BLOCK_N):
                k_pos = start_n + j
                idx = tl.load(idx_base + k_pos * stride_i_k)
                if idx >= 0:
                    page_id = idx // PAGE_SIZE
                    page_off = idx % PAGE_SIZE

                    kc = tl.load(
                        Ckv_ptr + page_id * stride_c_p + page_off * stride_c_s + offs_d * stride_c_d
                    ).to(tl.float32)
                    kp = tl.load(
                        Kpe_ptr + page_id * stride_k_p + page_off * stride_k_s + offs_p * stride_k_d
                    ).to(tl.float32)

                    s0 = (tl.sum(q0.to(tl.float32) * kc, axis=0) + tl.sum(p0.to(tl.float32) * kp, axis=0)) * sm_scale_log2
                    m0_new = tl.maximum(m0, s0); w0 = tl.exp2(s0 - m0_new); a0 = tl.exp2(m0 - m0_new)
                    l0 = l0 * a0 + w0; acc0 = acc0 * a0 + w0 * kc; m0 = m0_new

                    s1 = (tl.sum(q1.to(tl.float32) * kc, axis=0) + tl.sum(p1.to(tl.float32) * kp, axis=0)) * sm_scale_log2
                    m1_new = tl.maximum(m1, s1); w1 = tl.exp2(s1 - m1_new); a1 = tl.exp2(m1 - m1_new)
                    l1 = l1 * a1 + w1; acc1 = acc1 * a1 + w1 * kc; m1 = m1_new

                    s2 = (tl.sum(q2.to(tl.float32) * kc, axis=0) + tl.sum(p2.to(tl.float32) * kp, axis=0)) * sm_scale_log2
                    m2_new = tl.maximum(m2, s2); w2 = tl.exp2(s2 - m2_new); a2 = tl.exp2(m2 - m2_new)
                    l2 = l2 * a2 + w2; acc2 = acc2 * a2 + w2 * kc; m2 = m2_new

                    s3 = (tl.sum(q3.to(tl.float32) * kc, axis=0) + tl.sum(p3.to(tl.float32) * kp, axis=0)) * sm_scale_log2
                    m3_new = tl.maximum(m3, s3); w3 = tl.exp2(s3 - m3_new); a3 = tl.exp2(m3 - m3_new)
                    l3 = l3 * a3 + w3; acc3 = acc3 * a3 + w3 * kc; m3 = m3_new

                    s4 = (tl.sum(q4.to(tl.float32) * kc, axis=0) + tl.sum(p4.to(tl.float32) * kp, axis=0)) * sm_scale_log2
                    m4_new = tl.maximum(m4, s4); w4 = tl.exp2(s4 - m4_new); a4 = tl.exp2(m4 - m4_new)
                    l4 = l4 * a4 + w4; acc4 = acc4 * a4 + w4 * kc; m4 = m4_new

                    s5 = (tl.sum(q5.to(tl.float32) * kc, axis=0) + tl.sum(p5.to(tl.float32) * kp, axis=0)) * sm_scale_log2
                    m5_new = tl.maximum(m5, s5); w5 = tl.exp2(s5 - m5_new); a5 = tl.exp2(m5 - m5_new)
                    l5 = l5 * a5 + w5; acc5 = acc5 * a5 + w5 * kc; m5 = m5_new

                    s6 = (tl.sum(q6.to(tl.float32) * kc, axis=0) + tl.sum(p6.to(tl.float32) * kp, axis=0)) * sm_scale_log2
                    m6_new = tl.maximum(m6, s6); w6 = tl.exp2(s6 - m6_new); a6 = tl.exp2(m6 - m6_new)
                    l6 = l6 * a6 + w6; acc6 = acc6 * a6 + w6 * kc; m6 = m6_new

                    s7 = (tl.sum(q7.to(tl.float32) * kc, axis=0) + tl.sum(p7.to(tl.float32) * kp, axis=0)) * sm_scale_log2
                    m7_new = tl.maximum(m7, s7); w7 = tl.exp2(s7 - m7_new); a7 = tl.exp2(m7 - m7_new)
                    l7 = l7 * a7 + w7; acc7 = acc7 * a7 + w7 * kc; m7 = m7_new

    ml_base = Mid_lse_ptr + tok_id * stride_ml_t + split_id * stride_ml_s
    tl.store(ml_base + (h0 + 0) * stride_ml_h, tl.where(l0 > 0.0, m0 + tl.log2(l0), -float("inf")))
    tl.store(ml_base + (h0 + 1) * stride_ml_h, tl.where(l1 > 0.0, m1 + tl.log2(l1), -float("inf")))
    tl.store(ml_base + (h0 + 2) * stride_ml_h, tl.where(l2 > 0.0, m2 + tl.log2(l2), -float("inf")))
    tl.store(ml_base + (h0 + 3) * stride_ml_h, tl.where(l3 > 0.0, m3 + tl.log2(l3), -float("inf")))
    tl.store(ml_base + (h0 + 4) * stride_ml_h, tl.where(l4 > 0.0, m4 + tl.log2(l4), -float("inf")))
    tl.store(ml_base + (h0 + 5) * stride_ml_h, tl.where(l5 > 0.0, m5 + tl.log2(l5), -float("inf")))
    tl.store(ml_base + (h0 + 6) * stride_ml_h, tl.where(l6 > 0.0, m6 + tl.log2(l6), -float("inf")))
    tl.store(ml_base + (h0 + 7) * stride_ml_h, tl.where(l7 > 0.0, m7 + tl.log2(l7), -float("inf")))

    if l0 > 0.0:
        mo_base = Mid_out_ptr + tok_id * stride_mo_t + split_id * stride_mo_s + offs_d * stride_mo_d
        tl.store(mo_base + (h0 + 0) * stride_mo_h, (acc0 * (1.0 / l0)).to(tl.bfloat16))
        tl.store(mo_base + (h0 + 1) * stride_mo_h, (acc1 * (1.0 / l1)).to(tl.bfloat16))
        tl.store(mo_base + (h0 + 2) * stride_mo_h, (acc2 * (1.0 / l2)).to(tl.bfloat16))
        tl.store(mo_base + (h0 + 3) * stride_mo_h, (acc3 * (1.0 / l3)).to(tl.bfloat16))
        tl.store(mo_base + (h0 + 4) * stride_mo_h, (acc4 * (1.0 / l4)).to(tl.bfloat16))
        tl.store(mo_base + (h0 + 5) * stride_mo_h, (acc5 * (1.0 / l5)).to(tl.bfloat16))
        tl.store(mo_base + (h0 + 6) * stride_mo_h, (acc6 * (1.0 / l6)).to(tl.bfloat16))
        tl.store(mo_base + (h0 + 7) * stride_mo_h, (acc7 * (1.0 / l7)).to(tl.bfloat16))


@triton.jit
def _dsa_splitkv_stage2(
    Mid_out_ptr,
    Mid_lse_ptr,
    Out_ptr,
    Lse_ptr,
    stride_mo_t, stride_mo_s, stride_mo_h, stride_mo_d,
    stride_ml_t, stride_ml_s, stride_ml_h,
    stride_o_t, stride_o_h, stride_o_d,
    stride_l_t, stride_l_h,
    SPLIT_K: tl.constexpr,
    D_CKV: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok_id = tl.program_id(0)
    head_id = tl.program_id(1)
    d_tile = tl.program_id(2)

    offs_s = tl.arange(0, SPLIT_K)
    offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)

    lse_vals = tl.load(
        Mid_lse_ptr + tok_id * stride_ml_t + offs_s * stride_ml_s + head_id * stride_ml_h
    )
    s_valid = lse_vals > -float("inf")
    lse_max = tl.max(lse_vals, axis=0)
    has_valid = lse_max > -float("inf")
    safe_max = tl.where(has_valid, lse_max, 0.0)

    w = tl.where(s_valid, tl.exp2(lse_vals - safe_max), 0.0)
    w_sum = tl.sum(w, axis=0)
    inv_w = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
    final_lse = tl.where(has_valid, safe_max + tl.log2(w_sum), -float("inf"))

    mo_ptrs = (
        Mid_out_ptr
        + tok_id * stride_mo_t
        + offs_s[:, None] * stride_mo_s
        + head_id * stride_mo_h
        + offs_d[None, :] * stride_mo_d
    )
    mid_vals = tl.load(mo_ptrs, mask=s_valid[:, None], other=0.0).to(tl.float32)
    acc = tl.sum(mid_vals * w[:, None], axis=0) * inv_w

    tl.store(
        Out_ptr + tok_id * stride_o_t + head_id * stride_o_h + offs_d * stride_o_d,
        acc.to(tl.bfloat16),
    )
    if d_tile == 0:
        tl.store(Lse_ptr + tok_id * stride_l_t + head_id * stride_l_h, final_lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    _, page_size, _ = ckv_cache.shape
    topk = sparse_indices.shape[-1]

    out = torch.empty_like(q_nope)
    lse = torch.empty((num_tokens, num_qo_heads), device=q_nope.device, dtype=torch.float32)

    h_groups = num_qo_heads // 8
    if num_tokens <= 4:
        split_k = 16
    elif num_tokens <= 16:
        split_k = 16
    else:
        split_k = 8

    mid_out = torch.empty(
        (num_tokens, split_k, num_qo_heads, head_dim_ckv),
        device=q_nope.device,
        dtype=torch.bfloat16,
    )
    mid_lse = torch.empty(
        (num_tokens, split_k, num_qo_heads),
        device=q_nope.device,
        dtype=torch.float32,
    )

    sm_scale_log2 = float(sm_scale) * 1.4426950408889634
    _dsa_splitkv_stage1[(num_tokens, h_groups, split_k)](
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        sparse_indices,
        mid_out,
        mid_lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        sm_scale_log2,
        TOPK=topk,
        SPLIT_K=split_k,
        PAGE_SIZE=page_size,
        D_CKV=head_dim_ckv,
        D_KPE=head_dim_kpe,
        BLOCK_N=16,
        num_warps=1,
        num_stages=1,
    )

    block_d = 128
    _dsa_splitkv_stage2[(num_tokens, num_qo_heads, head_dim_ckv // block_d)](
        mid_out,
        mid_lse,
        out,
        lse,
        mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        SPLIT_K=split_k,
        D_CKV=head_dim_ckv,
        BLOCK_D=block_d,
        num_warps=1,
    )
    return out, lse
