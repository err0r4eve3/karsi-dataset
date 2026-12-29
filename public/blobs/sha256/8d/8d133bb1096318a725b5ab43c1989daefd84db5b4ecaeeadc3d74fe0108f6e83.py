import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, kv_indptr_ptr, kv_indices_ptr,
    po_ptr, pl_ptr,
    qn_s0, qn_s1, qn_s2,
    qp_s0, qp_s1, qp_s2,
    ckv_s0, ckv_s2, kpe_s0, kpe_s2,
    sm_scale,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM_CKV: tl.constexpr,
    HEAD_DIM_KPE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // NUM_SPLITS
    sp = pid % NUM_SPLITS

    start = tl.load(kv_indptr_ptr + b)
    end = tl.load(kv_indptr_ptr + b + 1)
    L = end - start

    offs_m = tl.arange(0, NUM_HEADS)
    offs_d = tl.arange(0, HEAD_DIM_CKV)
    offs_p = tl.arange(0, HEAD_DIM_KPE)
    offs_k = tl.arange(0, BLOCK_K)

    n_blocks = tl.cdiv(L, BLOCK_N)
    blocks_per_split = tl.cdiv(n_blocks, NUM_SPLITS)
    t_beg = sp * blocks_per_split * BLOCK_N
    t_end = tl.minimum(t_beg + blocks_per_split * BLOCK_N, L)

    m_i = tl.full([NUM_HEADS], float("-inf"), tl.float32)
    l_i = tl.zeros([NUM_HEADS], tl.float32)
    acc = tl.zeros([NUM_HEADS, HEAD_DIM_CKV], tl.float32)
    qk_scale = sm_scale * 1.4426950408889634

    for t in range(t_beg, t_end, BLOCK_N):
        n_idx = t + tl.arange(0, BLOCK_N)
        mask = n_idx < t_end
        tok = tl.load(kv_indices_ptr + start + n_idx, mask=mask, other=0)
        qk = tl.zeros([NUM_HEADS, BLOCK_N], tl.float32)
        for d0 in range(0, HEAD_DIM_CKV, BLOCK_K):
            q_ch = tl.load(
                q_nope_ptr + b * qn_s0 + offs_m[:, None] * qn_s1 + (d0 + offs_k)[None, :] * qn_s2
            )
            k_ch = tl.load(
                ckv_ptr + tok[:, None] * ckv_s0 + (d0 + offs_k)[None, :] * ckv_s2,
                mask=mask[:, None], other=0.0,
            )
            qk += tl.dot(q_ch, tl.trans(k_ch))
        qp = tl.load(q_pe_ptr + b * qp_s0 + offs_m[:, None] * qp_s1 + offs_p[None, :] * qp_s2)
        kp = tl.load(
            kpe_ptr + tok[:, None] * kpe_s0 + offs_p[None, :] * kpe_s2,
            mask=mask[:, None], other=0.0,
        )
        qk += tl.dot(qp, tl.trans(kp))
        qk = qk * qk_scale
        qk = tl.where(mask[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        kc = tl.load(
            ckv_ptr + tok[:, None] * ckv_s0 + offs_d[None, :] * ckv_s2,
            mask=mask[:, None], other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(kc.dtype), kc)
        m_i = m_new

    base_po = ((b * NUM_SPLITS + sp) * NUM_HEADS + offs_m[:, None]) * HEAD_DIM_CKV + offs_d[None, :]
    tl.store(po_ptr + base_po, acc)
    base_pl = ((b * NUM_SPLITS + sp) * NUM_HEADS + offs_m) * 2
    tl.store(pl_ptr + base_pl, m_i)
    tl.store(pl_ptr + base_pl + 1, l_i)


@triton.jit
def _combine_kernel(
    po_ptr, pl_ptr, out_ptr, lse_ptr,
    o_s0, o_s1, o_s2, l_s0,
    NUM_SPLITS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    n_chunks = HEAD_DIM // BLOCK_D
    b = pid // (NUM_HEADS * n_chunks)
    rem = pid % (NUM_HEADS * n_chunks)
    h = rem // n_chunks
    dc = rem % n_chunks

    offs_s = tl.arange(0, NUM_SPLITS)
    base_pl = (b * NUM_SPLITS + offs_s) * (NUM_HEADS * 2) + h * 2
    m_s = tl.load(pl_ptr + base_pl)
    l_s = tl.load(pl_ptr + base_pl + 1)

    m_max = tl.max(m_s, axis=0)
    m_safe = tl.maximum(m_max, -1e30)
    w = tl.math.exp2(m_s - m_safe)
    l_tot = tl.sum(l_s * w, axis=0)

    offs_d = dc * BLOCK_D + tl.arange(0, BLOCK_D)
    base_po = ((b * NUM_SPLITS + offs_s[:, None]) * NUM_HEADS + h) * HEAD_DIM + offs_d[None, :]
    acc = tl.load(po_ptr + base_po)
    o = tl.sum(acc * w[:, None], axis=0)
    o = o / tl.maximum(l_tot, 1e-30)
    tl.store(out_ptr + b * o_s0 + h * o_s1 + offs_d * o_s2, o.to(tl.bfloat16))
    lse_val = m_safe + tl.math.log2(l_tot)
    if dc == 0:
        tl.store(lse_ptr + b * l_s0 + h, lse_val)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]
    num_kv_indices = kv_indices.shape[0]

    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1
    assert len_indptr == batch_size + 1

    device = q_nope.device

    if batch_size >= 32:
        num_splits = 1 if num_kv_indices <= batch_size * 64 else 2
    elif batch_size >= 8:
        num_splits = 4
    else:
        num_splits = 16 if num_kv_indices > 512 else 4

    BLOCK_N = 16
    BLOCK_K = 64
    po = torch.empty((batch_size, num_splits, num_qo_heads, head_dim_ckv), dtype=torch.float32, device=device)
    pl = torch.empty((batch_size, num_splits, num_qo_heads, 2), dtype=torch.float32, device=device)
    output = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    _mla_decode_kernel[(batch_size * num_splits,)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        po, pl,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        sm_scale,
        NUM_SPLITS=num_splits, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        NUM_HEADS=num_qo_heads, HEAD_DIM_CKV=head_dim_ckv, HEAD_DIM_KPE=head_dim_kpe,
        num_warps=8, num_stages=1,
    )

    BLOCK_D = 256
    grid_c = (batch_size * num_qo_heads * (head_dim_ckv // BLOCK_D),)
    _combine_kernel[grid_c](
        po, pl, output, lse,
        output.stride(0), output.stride(1), output.stride(2),
        lse.stride(0),
        NUM_SPLITS=num_splits, NUM_HEADS=num_qo_heads,
        HEAD_DIM=head_dim_ckv, BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return output, lse
