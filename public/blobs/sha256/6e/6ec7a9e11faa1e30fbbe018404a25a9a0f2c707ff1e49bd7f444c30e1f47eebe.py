import math
import torch
import triton
import triton.language as tl


@triton.jit
def _compact_kernel(
    idx_ptr, out_idx_ptr, cnt_ptr,
    stride_idx_t, stride_idx_k,
    stride_out_t,
    TOPK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, TOPK)
    idx = tl.load(idx_ptr + pid * stride_idx_t + offs * stride_idx_k)
    valid = idx >= 0
    pos = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    tl.store(out_idx_ptr + pid * stride_out_t + pos, idx, mask=valid)
    cnt = tl.sum(valid.to(tl.int32), axis=0)
    tl.store(cnt_ptr + pid, cnt)


@triton.jit
def _attention_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, cidx_ptr, cnt_ptr,
    out_ptr, lse_ptr, sm_scale,
    stride_qn_t, stride_qn_h, stride_qn_d,
    stride_qp_t, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_o, stride_ckv_d,
    stride_kp_p, stride_kp_o, stride_kp_d,
    stride_cidx_t,
    stride_o_t, stride_o_h, stride_o_d,
    stride_l_t, stride_l_h,
    H: tl.constexpr, D: tl.constexpr, DPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    cnt = tl.load(cnt_ptr + pid)
    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    offs_dp = tl.arange(0, DPE)

    qn = tl.load(q_nope_ptr + pid * stride_qn_t
                 + offs_h[:, None] * stride_qn_h
                 + offs_d[None, :] * stride_qn_d)
    qp = tl.load(q_pe_ptr + pid * stride_qp_t
                 + offs_h[:, None] * stride_qp_h
                 + offs_dp[None, :] * stride_qp_d)

    m_i = tl.full([H], float("-inf"), tl.float32)
    l_i = tl.zeros([H], tl.float32)
    acc = tl.zeros([H, D], tl.float32)
    base = cidx_ptr + pid * stride_cidx_t

    for start_n in range(0, cnt, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        msk = offs_n < cnt
        idx = tl.load(base + offs_n, mask=msk, other=0)
        page = idx // PAGE_SIZE
        poff = idx % PAGE_SIZE
        kc = tl.load(ckv_ptr + page[:, None] * stride_ckv_p
                     + poff[:, None] * stride_ckv_o
                     + offs_d[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        kp = tl.load(kpe_ptr + page[:, None] * stride_kp_p
                     + poff[:, None] * stride_kp_o
                     + offs_dp[None, :] * stride_kp_d,
                     mask=msk[:, None], other=0.0)

        s = tl.dot(qn, tl.trans(kc)) + tl.dot(qp, tl.trans(kp))
        s = s * sm_scale
        s = tl.where(msk[None, :], s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2((m_i - m_new) * 1.4426950408889634)
        p = tl.exp2((s - m_new[:, None]) * 1.4426950408889634)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(tl.bfloat16), kc)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(out_ptr + pid * stride_o_t
             + offs_h[:, None] * stride_o_h
             + offs_d[None, :] * stride_o_d,
             out.to(tl.bfloat16))
    lse = m_i * 1.4426950408889634 + tl.log2(l_i)
    tl.store(lse_ptr + pid * stride_l_t + offs_h * stride_l_h, lse)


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

    cidx = torch.empty((num_tokens, topk), device=device, dtype=torch.int32)
    counts = torch.empty((num_tokens,), device=device, dtype=torch.int32)
    _compact_kernel[(num_tokens,)](
        sparse_indices, cidx, counts,
        sparse_indices.stride(0), sparse_indices.stride(1),
        cidx.stride(0),
        TOPK=topk,
        num_warps=4, num_stages=1,
    )

    output = torch.empty((num_tokens, num_qo_heads, head_dim_ckv),
                         device=device, dtype=torch.bfloat16)
    lse = torch.empty((num_tokens, num_qo_heads),
                      device=device, dtype=torch.float32)
    _attention_kernel[(num_tokens,)](
        q_nope, q_pe, ckv_cache, kpe_cache, cidx, counts,
        output, lse, sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        cidx.stride(0),
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0), lse.stride(1),
        H=num_qo_heads, D=head_dim_ckv, DPE=head_dim_kpe,
        PAGE_SIZE=page_size, BLOCK_N=32,
        num_warps=8, num_stages=1,
    )
    return output, lse
