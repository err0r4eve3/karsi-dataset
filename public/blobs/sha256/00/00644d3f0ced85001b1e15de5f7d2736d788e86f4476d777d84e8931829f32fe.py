import torch
import triton
import triton.language as tl


@triton.jit
def _dsa_sparse_attn_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, idx_ptr,
    out_ptr, lse_ptr,
    stride_qn0, stride_qn1, stride_qn2,
    stride_qp0, stride_qp1, stride_qp2,
    stride_ckv0, stride_ckv1, stride_ckv2,
    stride_kpe0, stride_kpe1, stride_kpe2,
    stride_idx0, stride_idx1,
    stride_out0, stride_out1, stride_out2,
    stride_lse0, stride_lse1,
    sm_scale,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM_CKV: tl.constexpr,
    HEAD_DIM_KPE: tl.constexpr,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    off_h = tl.arange(0, NUM_HEADS)
    off_d = tl.arange(0, HEAD_DIM_CKV)
    off_dp = tl.arange(0, HEAD_DIM_KPE)

    qn_ptrs = q_nope_ptr + pid * stride_qn0 + off_h[:, None] * stride_qn1 + off_d[None, :] * stride_qn2
    qp_ptrs = q_pe_ptr + pid * stride_qp0 + off_h[:, None] * stride_qp1 + off_dp[None, :] * stride_qp2
    qn = tl.load(qn_ptrs)
    qp = tl.load(qp_ptrs)

    qk_scale = sm_scale * 1.4426950408889634

    mx = tl.zeros([NUM_HEADS], dtype=tl.float32) - 1.0e30
    l = tl.zeros([NUM_HEADS], dtype=tl.float32)
    acc = tl.zeros([NUM_HEADS, HEAD_DIM_CKV], dtype=tl.float32)

    idx_base = idx_ptr + pid * stride_idx0
    for start_n in range(0, TOPK, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        idx = tl.load(idx_base + offs_n * stride_idx1, mask=offs_n < TOPK, other=-1)
        valid = idx >= 0
        row = tl.where(valid, idx, 0).to(tl.int64)
        page = row // PAGE_SIZE
        slot = row % PAGE_SIZE

        ckv_ptrs = ckv_ptr + (page * stride_ckv0 + slot * stride_ckv1)[:, None] + off_d[None, :] * stride_ckv2
        kpe_ptrs = kpe_ptr + (page * stride_kpe0 + slot * stride_kpe1)[:, None] + off_dp[None, :] * stride_kpe2
        k = tl.load(ckv_ptrs, mask=valid[:, None], other=0.0)
        kp = tl.load(kpe_ptrs, mask=valid[:, None], other=0.0)

        scores = tl.dot(qn, tl.trans(k)) + tl.dot(qp, tl.trans(kp))
        scores = scores * qk_scale
        scores = tl.where(valid[None, :], scores, float("-inf"))

        bmax = tl.max(scores, axis=1)
        m_new = tl.maximum(mx, bmax)
        alpha = tl.exp2(mx - m_new)
        p = tl.exp2(scores - m_new[:, None])
        p = tl.where(valid[None, :], p, 0.0)
        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k)
        mx = m_new

    l_safe = tl.where(l > 0.0, l, 1.0)
    out = acc / l_safe[:, None]
    out_ptrs = out_ptr + pid * stride_out0 + off_h[:, None] * stride_out1 + off_d[None, :] * stride_out2
    tl.store(out_ptrs, out.to(tl.bfloat16))

    lse = tl.where(l > 0.0, mx + tl.log2(l_safe), float("-inf"))
    lse_ptrs = lse_ptr + pid * stride_lse0 + off_h * stride_lse1
    tl.store(lse_ptrs, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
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
    output = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), device=device, dtype=torch.bfloat16)
    lse = torch.empty((num_tokens, num_qo_heads), device=device, dtype=torch.float32)

    _dsa_sparse_attn_kernel[(num_tokens,)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices,
        output, lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        sm_scale,
        NUM_HEADS=num_qo_heads,
        HEAD_DIM_CKV=head_dim_ckv,
        HEAD_DIM_KPE=head_dim_kpe,
        TOPK=topk,
        PAGE_SIZE=page_size,
        BLOCK_N=16,
        num_warps=8,
        num_stages=1,
    )
    return output, lse
