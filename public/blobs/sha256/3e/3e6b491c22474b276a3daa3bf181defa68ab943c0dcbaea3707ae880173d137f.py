import math
import torch
import triton
import triton.language as tl


@triton.jit
def _compact_kernel(
    idx_ptr, out_idx_ptr, cnt_ptr,
    stride_idx_t, stride_idx_k,
    stride_out_t,
    G: tl.constexpr, C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_g = tl.arange(0, G)
    offs_c = tl.arange(0, C)
    col = offs_g[:, None] * C + offs_c[None, :]
    idx = tl.load(idx_ptr + pid * stride_idx_t + col * stride_idx_k)
    valid = idx >= 0
    vf32 = valid.to(tl.float32)
    vf = valid.to(tl.bfloat16)
    bmat = (offs_c[:, None] < offs_c[None, :]).to(tl.bfloat16)
    plocal = tl.dot(vf, bmat)
    t = tl.sum(vf32, axis=1)
    keep = (offs_g[:, None] < offs_g[None, :]).to(tl.float32)
    gpref = tl.sum(keep * t[:, None], axis=0)
    pos = (gpref[:, None] + plocal).to(tl.int32)
    tl.store(out_idx_ptr + pid * stride_out_t + pos, idx, mask=valid)
    cnt = tl.sum(t, axis=0)
    tl.store(cnt_ptr + pid, cnt.to(tl.int32))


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
    NCHUNK: tl.constexpr,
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
    acc4 = tl.zeros([H, DCHUNK], tl.float32)
    acc5 = tl.zeros([H, DCHUNK], tl.float32)
    acc6 = tl.zeros([H, DCHUNK], tl.float32)
    acc7 = tl.zeros([H, DCHUNK], tl.float32)
    base = cidx_ptr + pid * stride_cidx_t

    for start_n in range(0, cnt, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        msk = offs_n < cnt
        idx = tl.load(base + offs_n, mask=msk, other=0)
        page = idx // PAGE_SIZE
        poff = idx % PAGE_SIZE
        row_kc = page * stride_ckv_p + poff * stride_ckv_o
        row_kp = page * stride_kp_p + poff * stride_kp_o

        sT = tl.zeros([BLOCK_N, H], tl.float32)
        for c in range(0, NCHUNK):
            d_off = c * DCHUNK + offs_dc
            kc = tl.load(ckv_ptr + row_kc[:, None]
                         + d_off[None, :] * stride_ckv_d,
                         mask=msk[:, None], other=0.0)
            qnc = tl.load(qn_base + d_off[None, :] * stride_qn_d)
            sT += tl.dot(kc, tl.trans(qnc))
        kp = tl.load(kpe_ptr + row_kp[:, None]
                     + offs_dp[None, :] * stride_kp_d,
                     mask=msk[:, None], other=0.0)
        sT += tl.dot(kp, tl.trans(qp))

        sT = sT * sm_scale
        sT = tl.where(msk[:, None], sT, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sT, axis=0))
        alpha = tl.exp2((m_i - m_new) * 1.4426950408889634)
        pT = tl.exp2((sT - m_new[None, :]) * 1.4426950408889634)
        l_i = l_i * alpha + tl.sum(pT, axis=0)
        p = tl.trans(pT).to(tl.bfloat16)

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
        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (4 * DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        acc4 = acc4 * alpha[:, None] + tl.dot(p, kc)
        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (5 * DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        acc5 = acc5 * alpha[:, None] + tl.dot(p, kc)
        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (6 * DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        acc6 = acc6 * alpha[:, None] + tl.dot(p, kc)
        kc = tl.load(ckv_ptr + row_kc[:, None]
                     + (7 * DCHUNK + offs_dc)[None, :] * stride_ckv_d,
                     mask=msk[:, None], other=0.0)
        acc7 = acc7 * alpha[:, None] + tl.dot(p, kc)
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
    tl.store(o_base + (4 * DCHUNK + offs_dc)[None, :] * stride_o_d,
             (acc4 * inv_l).to(tl.bfloat16))
    tl.store(o_base + (5 * DCHUNK + offs_dc)[None, :] * stride_o_d,
             (acc5 * inv_l).to(tl.bfloat16))
    tl.store(o_base + (6 * DCHUNK + offs_dc)[None, :] * stride_o_d,
             (acc6 * inv_l).to(tl.bfloat16))
    tl.store(o_base + (7 * DCHUNK + offs_dc)[None, :] * stride_o_d,
             (acc7 * inv_l).to(tl.bfloat16))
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
        G=16, C=128,
        num_warps=8, num_stages=1,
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
        PAGE_SIZE=page_size, BLOCK_N=64, DCHUNK=64, NCHUNK=8,
        num_warps=4, num_stages=1,
    )
    return output, lse
