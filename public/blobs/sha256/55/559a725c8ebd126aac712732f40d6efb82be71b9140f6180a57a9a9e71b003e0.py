import math
import torch
import triton
import triton.language as tl


@triton.jit
def _compact_kernel(
    idx_ptr, out_idx_ptr, cnt_ptr,
    stride_idx_t, stride_idx_k,
    stride_out_t,
    TOPK: tl.constexpr, CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, CHUNK)
    base = 0
    for c in range(0, TOPK // CHUNK):
        col = c * CHUNK + offs
        idx = tl.load(idx_ptr + pid * stride_idx_t + col * stride_idx_k)
        valid = idx >= 0
        pos = tl.cumsum(valid.to(tl.int32), axis=0) - 1 + base
        tl.store(out_idx_ptr + pid * stride_out_t + pos, idx, mask=valid)
        base = base + tl.sum(valid.to(tl.int32), axis=0)
    tl.store(cnt_ptr + pid, base)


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
    PAGE_SIZE: tl.constexpr, BLOCK_N: tl.constexpr, DCHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    cnt = tl.load(cnt_ptr + pid)
    offs_h = tl.arange(0, H)
    offs_dp = tl.arange(0, DPE)
    offs_dc = tl.arange(0, DCHUNK)

    qp = tl.load(q_pe_ptr + pid * stride_qp_t
                 + offs_h[:, None] * stride_qp_h
                 + offs_dp[None, :] * stride_qp_d)
    qn_base = q_nope_ptr + pid * stride_qn_t + offs_h[:, None] * stride_qn_h

    m_i = tl.full([H], float("-inf"), tl.float32)
    l_i = tl.zeros([H], tl.float32)
    acc0 = tl.zeros([H, DCHUNK], tl.float32)
    acc1 = tl.zeros([H, DCHUNK], tl.float32)
    acc2 = tl.zeros([H, DCHUNK], tl.float32)
    acc3 = tl.zeros([H, DCHUNK], tl.float32)
    base = cidx_ptr + pid * stride_cidx_t
    qscale = sm_scale * 1.4426950408889634

    for start_n in range(0, cnt, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        msk = offs_n < cnt
        idx = tl.load(base + offs_n, mask=msk, other=0)
        page = idx // PAGE_SIZE
        poff = idx % PAGE_SIZE
        row_kc = page * stride_ckv_p + poff * stride_ckv_o
        row_kp = page * stride_kp_p + poff * stride_kp_o

        kc = tl.load(ckv_ptr + row_kc[:, None] + offs_dc[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        qnc = tl.load(qn_base + offs_dc[None, :] * stride_qn_d)
        s = tl.dot(qnc, tl.trans(kc))

        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        qnc = tl.load(qn_base + (DCHUNK + offs_dc)[None, :] * stride_qn_d)
        s += tl.dot(qnc, tl.trans(kc))

        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (2 * DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        qnc = tl.load(qn_base + (2 * DCHUNK + offs_dc)[None, :] * stride_qn_d)
        s += tl.dot(qnc, tl.trans(kc))

        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (3 * DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        qnc = tl.load(qn_base + (3 * DCHUNK + offs_dc)[None, :] * stride_qn_d)
        s += tl.dot(qnc, tl.trans(kc))

        kp = tl.load(kpe_ptr + row_kp[:, None]
                     + offs_dp[None, :] * stride_kp_d,
                     mask=msk[:, None], other=0.0)
        s += tl.dot(qp, tl.trans(kp))

        s = s * qscale
        s = tl.where(msk[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p = p.to(tl.bfloat16)

        kc = tl.load(ckv_ptr + row_kc[:, None] + offs_dc[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        acc0 = acc0 * alpha[:, None] + tl.dot(p, kc)
        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p, kc)
        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (2 * DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        acc2 = acc2 * alpha[:, None] + tl.dot(p, kc)
        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (3 * DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        acc3 = acc3 * alpha[:, None] + tl.dot(p, kc)
        m_i = m_new

    inv_l = 1.0 / l_i[:, None]
    o_base = out_ptr + pid * stride_o_t + offs_h[:, None] * stride_o_h
    tl.store(o_base + offs_dc[None, :] * stride_o_d,
             (acc0 * inv_l).to(tl.bfloat16))
    tl.store(o_base + (DCHUNK + offs_dc)[None, :] * stride_o_d,
             (acc1 * inv_l).to(tl.bfloat16))
    tl.store(o_base + (2 * DCHUNK + offs_dc)[None, :] * stride_o_d,
             (acc2 * inv_l).to(tl.bfloat16))
    tl.store(o_base + (3 * DCHUNK + offs_dc)[None, :] * stride_o_d,
             (acc3 * inv_l).to(tl.bfloat16))
    lse = m_i + tl.log2(l_i)
    tl.store(lse_ptr + pid * stride_l_t + offs_h * stride_l_h, lse)


@triton.jit
def _qk_softmax_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, cidx_ptr, cnt_ptr,
    s_ptr, p_ptr, lse_ptr, invl_ptr, sm_scale,
    stride_qn_t, stride_qn_h, stride_qn_d,
    stride_qp_t, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_o, stride_ckv_d,
    stride_kp_p, stride_kp_o, stride_kp_d,
    stride_cidx_t,
    stride_s_t, stride_s_n, stride_s_h,
    stride_p_t, stride_p_h, stride_p_n,
    stride_l_t, stride_l_h,
    H: tl.constexpr, D: tl.constexpr, DPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr, BLOCK_N: tl.constexpr, DCHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    cnt = tl.load(cnt_ptr + pid)
    offs_h = tl.arange(0, H)
    offs_dp = tl.arange(0, DPE)
    offs_dc = tl.arange(0, DCHUNK)
    qp = tl.load(q_pe_ptr + pid * stride_qp_t
                 + offs_h[:, None] * stride_qp_h
                 + offs_dp[None, :] * stride_qp_d)
    qn_base = q_nope_ptr + pid * stride_qn_t + offs_h[:, None] * stride_qn_h
    base = cidx_ptr + pid * stride_cidx_t
    s_base = s_ptr + pid * stride_s_t
    p_base = p_ptr + pid * stride_p_t

    m_i = tl.full([H], float("-inf"), tl.float32)
    for start_n in range(0, cnt, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        msk = offs_n < cnt
        idx = tl.load(base + offs_n, mask=msk, other=0)
        page = idx // PAGE_SIZE
        poff = idx % PAGE_SIZE
        row_kc = page * stride_ckv_p + poff * stride_ckv_o
        row_kp = page * stride_kp_p + poff * stride_kp_o

        kc = tl.load(ckv_ptr + row_kc[:, None] + offs_dc[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        qnc = tl.load(qn_base + offs_dc[None, :] * stride_qn_d)
        sT = tl.dot(kc, tl.trans(qnc))
        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        qnc = tl.load(qn_base + (DCHUNK + offs_dc)[None, :] * stride_qn_d)
        sT += tl.dot(kc, tl.trans(qnc))
        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (2 * DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        qnc = tl.load(qn_base + (2 * DCHUNK + offs_dc)[None, :] * stride_qn_d)
        sT += tl.dot(kc, tl.trans(qnc))
        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (3 * DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        qnc = tl.load(qn_base + (3 * DCHUNK + offs_dc)[None, :] * stride_qn_d)
        sT += tl.dot(kc, tl.trans(qnc))
        kp = tl.load(kpe_ptr + row_kp[:, None]
                     + offs_dp[None, :] * stride_kp_d,
                     mask=msk[:, None], other=0.0)
        sT += tl.dot(kp, tl.trans(qp))
        sT = sT * sm_scale
        sT = tl.where(msk[:, None], sT, float("-inf"))
        m_i = tl.maximum(m_i, tl.max(sT, axis=0))
        tl.store(s_base + offs_n[:, None] * stride_s_n
                 + offs_h[None, :] * stride_s_h, sT)

    l_i = tl.zeros([H], tl.float32)
    for start_n in range(0, cnt, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        sT = tl.load(s_base + offs_n[:, None] * stride_s_n
                     + offs_h[None, :] * stride_s_h)
        pT = tl.exp2((sT - m_i[None, :]) * 1.4426950408889634)
        l_i += tl.sum(pT, axis=0)
        p = tl.trans(pT).to(tl.bfloat16)
        tl.store(p_base + offs_h[:, None] * stride_p_h
                 + offs_n[None, :] * stride_p_n, p)
    lse = m_i * 1.4426950408889634 + tl.log2(l_i)
    tl.store(lse_ptr + pid * stride_l_t + offs_h * stride_l_h, lse)
    tl.store(invl_ptr + pid * stride_l_t + offs_h * stride_l_h,
             1.0 / l_i)


@triton.jit
def _pv_kernel(
    p_ptr, ckv_ptr, cidx_ptr, cnt_ptr, invl_ptr, out_ptr,
    stride_p_t, stride_p_h, stride_p_n,
    stride_ckv_p, stride_ckv_o, stride_ckv_d,
    stride_cidx_t,
    stride_o_t, stride_o_h, stride_o_d,
    stride_l_t, stride_l_h,
    H: tl.constexpr, D: tl.constexpr,
    PAGE_SIZE: tl.constexpr, BLOCK_N: tl.constexpr, DCHUNK: tl.constexpr,
):
    cid = tl.program_id(0)
    pid = tl.program_id(1)
    cnt = tl.load(cnt_ptr + pid)
    offs_h = tl.arange(0, H)
    offs_dc = tl.arange(0, DCHUNK)
    offs_d = cid * DCHUNK + offs_dc
    base = cidx_ptr + pid * stride_cidx_t
    p_base = p_ptr + pid * stride_p_t
    acc = tl.zeros([H, DCHUNK], tl.float32)
    for start_n in range(0, cnt, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        msk = offs_n < cnt
        idx = tl.load(base + offs_n, mask=msk, other=0)
        page = idx // PAGE_SIZE
        poff = idx % PAGE_SIZE
        row_kc = page * stride_ckv_p + poff * stride_ckv_o
        p = tl.load(p_base + offs_h[:, None] * stride_p_h
                    + offs_n[None, :] * stride_p_n)
        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + offs_d[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        acc += tl.dot(p, kc)
    invl = tl.load(invl_ptr + pid * stride_l_t + offs_h * stride_l_h)
    o_base = out_ptr + pid * stride_o_t + offs_h[:, None] * stride_o_h
    tl.store(o_base + offs_d[None, :] * stride_o_d,
             (acc * invl[:, None]).to(tl.bfloat16))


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
        TOPK=topk, CHUNK=512,
        num_warps=4, num_stages=1,
    )

    output = torch.empty((num_tokens, num_qo_heads, head_dim_ckv),
                         device=device, dtype=torch.bfloat16)
    lse = torch.empty((num_tokens, num_qo_heads),
                      device=device, dtype=torch.float32)
    s_buf = torch.empty((num_tokens, topk, num_qo_heads),
                        device=device, dtype=torch.float32)
    p_buf = torch.empty((num_tokens, num_qo_heads, topk),
                        device=device, dtype=torch.bfloat16)
    invl = torch.empty((num_tokens, num_qo_heads),
                       device=device, dtype=torch.float32)
    _qk_softmax_kernel[(num_tokens,)](
        q_nope, q_pe, ckv_cache, kpe_cache, cidx, counts,
        s_buf, p_buf, lse, invl, sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(1), kpe_cache.stride(2),
        cidx.stride(0),
        s_buf.stride(0), s_buf.stride(1), s_buf.stride(2),
        p_buf.stride(0), p_buf.stride(1), p_buf.stride(2),
        lse.stride(0), lse.stride(1),
        H=num_qo_heads, D=head_dim_ckv, DPE=head_dim_kpe,
        PAGE_SIZE=page_size, BLOCK_N=128, DCHUNK=128,
        num_warps=8, num_stages=1,
    )
    _pv_kernel[(head_dim_ckv // 128, num_tokens)](
        p_buf, ckv_cache, cidx, counts, invl, output,
        p_buf.stride(0), p_buf.stride(1), p_buf.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(1), ckv_cache.stride(2),
        cidx.stride(0),
        output.stride(0), output.stride(1), output.stride(2),
        invl.stride(0), invl.stride(1),
        H=num_qo_heads, D=head_dim_ckv,
        PAGE_SIZE=page_size, BLOCK_N=128, DCHUNK=128,
        num_warps=8, num_stages=1,
    )
    return output, lse
