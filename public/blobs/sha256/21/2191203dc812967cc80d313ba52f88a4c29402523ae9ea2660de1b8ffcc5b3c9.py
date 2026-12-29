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
    HEADS: tl.constexpr,
    D_CKV: tl.constexpr,
    D_KPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tok_id = tl.program_id(0)
    split_id = tl.program_id(1)

    chunk_k = TOPK // SPLIT_K
    k_start = split_id * chunk_k
    k_end = k_start + chunk_k

    offs_h = tl.arange(0, HEADS)
    offs_d = tl.arange(0, D_CKV)
    offs_p = tl.arange(0, D_KPE)

    qn = tl.load(
        Q_nope_ptr + tok_id * stride_qn_t + offs_h[:, None] * stride_qn_h + offs_d[None, :] * stride_qn_d
    )
    qp = tl.load(
        Q_pe_ptr + tok_id * stride_qp_t + offs_h[:, None] * stride_qp_h + offs_p[None, :] * stride_qp_d
    )

    m_i = tl.full([HEADS], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([HEADS], dtype=tl.float32)
    acc = tl.zeros([HEADS, D_CKV], dtype=tl.float32)

    idx_base = Idx_ptr + tok_id * stride_i_t
    offs_n = tl.arange(0, BLOCK_N)

    for start_n in range(k_start, k_end, BLOCK_N):
        k_offs = start_n + offs_n
        idx_vec = tl.load(idx_base + k_offs * stride_i_k, mask=k_offs < k_end, other=-1)
        valid_any = tl.sum((idx_vec >= 0).to(tl.int32))
        if valid_any > 0:
            for j in range(BLOCK_N):
                k_pos = start_n + j
                idx = tl.load(idx_base + k_pos * stride_i_k, mask=k_pos < k_end, other=-1)
                if idx >= 0:
                    page_id = idx // PAGE_SIZE
                    page_off = idx % PAGE_SIZE

                    kc = tl.load(
                        Ckv_ptr + page_id * stride_c_p + page_off * stride_c_s + offs_d * stride_c_d
                    ).to(tl.float32)
                    kp = tl.load(
                        Kpe_ptr + page_id * stride_k_p + page_off * stride_k_s + offs_p * stride_k_d
                    ).to(tl.float32)

                    qk = tl.sum(qn.to(tl.float32) * kc[None, :], axis=1)
                    qk += tl.sum(qp.to(tl.float32) * kp[None, :], axis=1)
                    qk = qk * sm_scale_log2

                    m_ij = tl.maximum(m_i, qk)
                    p = tl.exp2(qk - m_ij)
                    alpha = tl.exp2(m_i - m_ij)
                    l_i = l_i * alpha + p
                    acc = acc * alpha[:, None] + p[:, None] * kc[None, :]
                    m_i = m_ij

    lse = tl.where(l_i > 0.0, m_i + tl.log2(l_i), -float("inf"))
    tl.store(
        Mid_lse_ptr + tok_id * stride_ml_t + split_id * stride_ml_s + offs_h * stride_ml_h,
        lse,
    )
    if tl.max(l_i) > 0.0:
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = (acc * inv_l[:, None]).to(tl.bfloat16)
        tl.store(
            Mid_out_ptr
            + tok_id * stride_mo_t
            + split_id * stride_mo_s
            + offs_h[:, None] * stride_mo_h
            + offs_d[None, :] * stride_mo_d,
            out,
        )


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

    if num_tokens <= 4:
        split_k = 32
    elif num_tokens <= 16:
        split_k = 16
    elif num_tokens <= 32:
        split_k = 8
    else:
        split_k = 4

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
    _dsa_splitkv_stage1[(num_tokens, split_k)](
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
        HEADS=num_qo_heads,
        D_CKV=head_dim_ckv,
        D_KPE=head_dim_kpe,
        BLOCK_N=32,
        num_warps=8,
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
        num_warps=4,
    )
    return out, lse
