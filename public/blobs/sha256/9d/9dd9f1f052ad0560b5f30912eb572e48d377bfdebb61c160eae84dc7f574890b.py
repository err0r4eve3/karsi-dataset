import math
import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)
PAGE_SIZE = tl.constexpr(64)


@triton.jit
def _dsa_sparse_attn_kernel(
    qn_ptr, qp_ptr, ck_ptr, kp_ptr, idx_ptr, out_ptr, lse_ptr,
    stride_qn_t, stride_qn_h, stride_qn_d,
    stride_qp_t, stride_qp_h, stride_qp_d,
    stride_ck_p, stride_ck_r, stride_ck_d,
    stride_kp_p, stride_kp_r, stride_kp_d,
    stride_idx_t, stride_idx_k,
    stride_o_t, stride_o_h, stride_o_d,
    stride_l_t, stride_l_h,
    sm_scale,
    T, topk,
    NUM_HEADS: tl.constexpr,
    D_CHUNK: tl.constexpr,
    D_KPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_t32 = tl.program_id(0)
    h_offs = tl.arange(0, NUM_HEADS)
    d_offs = tl.arange(0, D_CHUNK)
    dpe_offs = tl.arange(0, D_KPE)
    n_offs = tl.arange(0, BLOCK_N)

    q_base = pid_t * stride_qn_t + h_offs[:, None].to(tl.int64) * stride_qn_h
    q0 = tl.load(qn_ptr + q_base + (0 * D_CHUNK + d_offs)[None, :] * stride_qn_d)
    q1 = tl.load(qn_ptr + q_base + (1 * D_CHUNK + d_offs)[None, :] * stride_qn_d)
    q2 = tl.load(qn_ptr + q_base + (2 * D_CHUNK + d_offs)[None, :] * stride_qn_d)
    q3 = tl.load(qn_ptr + q_base + (3 * D_CHUNK + d_offs)[None, :] * stride_qn_d)

    qp = tl.load(
        qp_ptr
        + pid_t * stride_qp_t
        + h_offs[:, None] * stride_qp_h
        + dpe_offs[None, :] * stride_qp_d
    )

    scale2 = sm_scale * LOG2E

    m_i = tl.full([NUM_HEADS], float("-inf"), tl.float32)
    l_i = tl.zeros([NUM_HEADS], tl.float32)
    acc0 = tl.zeros([NUM_HEADS, D_CHUNK], tl.float32)
    acc1 = tl.zeros([NUM_HEADS, D_CHUNK], tl.float32)
    acc2 = tl.zeros([NUM_HEADS, D_CHUNK], tl.float32)
    acc3 = tl.zeros([NUM_HEADS, D_CHUNK], tl.float32)

    idx_row = idx_ptr + pid_t * stride_idx_t

    for b in range(0, topk, BLOCK_N):
        k_offs = b + n_offs
        idx = tl.load(idx_row + k_offs * stride_idx_k)
        valid = idx >= 0
        if tl.sum(valid.to(tl.int32)) > 0:
            safe = tl.where(valid, idx, 0).to(tl.int64)
            page = safe // PAGE_SIZE
            roff = safe % PAGE_SIZE
            c_base = (page * stride_ck_p + roff * stride_ck_r)[:, None]
            k_base = (page * stride_kp_p + roff * stride_kp_r)[:, None]
            vmask = valid[:, None]

            z = tl.zeros([NUM_HEADS, BLOCK_N], tl.float32)
            c = tl.load(ck_ptr + c_base + (0 * D_CHUNK + d_offs)[None, :] * stride_ck_d, mask=vmask, other=0.0)
            z = tl.dot(q0, tl.trans(c), z)
            c = tl.load(ck_ptr + c_base + (1 * D_CHUNK + d_offs)[None, :] * stride_ck_d, mask=vmask, other=0.0)
            z = tl.dot(q1, tl.trans(c), z)
            c = tl.load(ck_ptr + c_base + (2 * D_CHUNK + d_offs)[None, :] * stride_ck_d, mask=vmask, other=0.0)
            z = tl.dot(q2, tl.trans(c), z)
            c = tl.load(ck_ptr + c_base + (3 * D_CHUNK + d_offs)[None, :] * stride_ck_d, mask=vmask, other=0.0)
            z = tl.dot(q3, tl.trans(c), z)

            kp = tl.load(kp_ptr + k_base + dpe_offs[None, :] * stride_kp_d, mask=vmask, other=0.0)
            z = tl.dot(qp, tl.trans(kp), z)

            z = tl.where(valid[None, :], z * scale2, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(z, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            p = tl.exp2(z - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_bf = p.to(tl.bfloat16)

            c = tl.load(ck_ptr + c_base + (0 * D_CHUNK + d_offs)[None, :] * stride_ck_d, mask=vmask, other=0.0)
            acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, c)
            c = tl.load(ck_ptr + c_base + (1 * D_CHUNK + d_offs)[None, :] * stride_ck_d, mask=vmask, other=0.0)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, c)
            c = tl.load(ck_ptr + c_base + (2 * D_CHUNK + d_offs)[None, :] * stride_ck_d, mask=vmask, other=0.0)
            acc2 = acc2 * alpha[:, None] + tl.dot(p_bf, c)
            c = tl.load(ck_ptr + c_base + (3 * D_CHUNK + d_offs)[None, :] * stride_ck_d, mask=vmask, other=0.0)
            acc3 = acc3 * alpha[:, None] + tl.dot(p_bf, c)

            m_i = m_new

    inv_l = 1.0 / l_i
    out_base = pid_t * stride_o_t + h_offs[:, None] * stride_o_h
    tl.store(out_ptr + out_base + (0 * D_CHUNK + d_offs)[None, :] * stride_o_d, (acc0 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + out_base + (1 * D_CHUNK + d_offs)[None, :] * stride_o_d, (acc1 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + out_base + (2 * D_CHUNK + d_offs)[None, :] * stride_o_d, (acc2 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + out_base + (3 * D_CHUNK + d_offs)[None, :] * stride_o_d, (acc3 * inv_l[:, None]).to(tl.bfloat16))

    lse = m_i + tl.log2(l_i)
    tl.store(lse_ptr + pid_t * stride_l_t + h_offs * stride_l_h, lse)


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
    assert ckv_cache.shape[1] == page_size

    device = q_nope.device
    out = torch.empty((num_tokens, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((num_tokens, num_qo_heads), dtype=torch.float32, device=device)

    _dsa_sparse_attn_kernel[(num_tokens,)](
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        sparse_indices.stride(0), sparse_indices.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        sm_scale,
        num_tokens, topk,
        NUM_HEADS=16, D_CHUNK=128, D_KPE=64, BLOCK_N=64,
        num_warps=8, num_stages=1,
    )
    return out, lse
