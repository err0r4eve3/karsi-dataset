import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_split_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, indices_ptr,
    mid_acc_ptr, mid_m_ptr, mid_l_ptr,
    sm_scale,
    stride_qn_b, stride_qn_h, stride_qn_d,
    stride_qp_b, stride_qp_h, stride_qp_d,
    stride_ckv_p, stride_ckv_d,
    stride_kpe_p, stride_kpe_d,
    stride_ip, stride_ix,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_HALF: tl.constexpr,
    PE_DIM: tl.constexpr,
    NUM_HEADS: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // NUM_SPLITS
    s = pid % NUM_SPLITS

    beg = tl.load(indptr_ptr + b * stride_ip)
    end = tl.load(indptr_ptr + (b + 1) * stride_ip)
    L = end - beg

    h_offs = tl.arange(0, NUM_HEADS)
    d0 = tl.arange(0, HEAD_HALF)
    d1 = d0 + HEAD_HALF
    dp = tl.arange(0, PE_DIM)

    qn_base = q_nope_ptr + b * stride_qn_b + h_offs[:, None] * stride_qn_h
    qn0 = tl.load(qn_base + d0[None, :] * stride_qn_d)
    qn1 = tl.load(qn_base + d1[None, :] * stride_qn_d)
    qp_base = q_pe_ptr + b * stride_qp_b + h_offs[:, None] * stride_qp_h
    qp = tl.load(qp_base + dp[None, :] * stride_qp_d)

    qk_scale = sm_scale * 1.4426950408889634

    n_blocks = tl.cdiv(L, BLOCK_N)
    blocks_per_split = tl.cdiv(n_blocks, NUM_SPLITS)
    blk_start = s * blocks_per_split
    blk_end = tl.minimum(blk_start + blocks_per_split, n_blocks)

    m_i = tl.full([NUM_HEADS], float("-inf"), tl.float32)
    l_i = tl.zeros([NUM_HEADS], tl.float32)
    acc0 = tl.zeros([NUM_HEADS, HEAD_HALF], tl.float32)
    acc1 = tl.zeros([NUM_HEADS, HEAD_HALF], tl.float32)

    for blk in range(blk_start, blk_end):
        offs_n = beg + blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < end
        idx = tl.load(indices_ptr + offs_n * stride_ix, mask=mask_n, other=0)
        kc0 = tl.load(
            ckv_ptr + idx[:, None] * stride_ckv_p + d0[None, :] * stride_ckv_d,
            mask=mask_n[:, None], other=0.0,
        )
        kc1 = tl.load(
            ckv_ptr + idx[:, None] * stride_ckv_p + d1[None, :] * stride_ckv_d,
            mask=mask_n[:, None], other=0.0,
        )
        kp = tl.load(
            kpe_ptr + idx[:, None] * stride_kpe_p + dp[None, :] * stride_kpe_d,
            mask=mask_n[:, None], other=0.0,
        )

        qk = tl.dot(qn0, tl.trans(kc0)) + tl.dot(qn1, tl.trans(kc1)) + tl.dot(qp, tl.trans(kp))
        qk = qk * qk_scale
        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, kc0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, kc1)
        m_i = m_new

    out_base = pid * NUM_HEADS * HEAD_DIM
    acc_offs = h_offs[:, None] * HEAD_DIM
    tl.store(mid_acc_ptr + out_base + acc_offs + d0[None, :], acc0)
    tl.store(mid_acc_ptr + out_base + acc_offs + d1[None, :], acc1)
    tl.store(mid_m_ptr + pid * NUM_HEADS + h_offs, m_i)
    tl.store(mid_l_ptr + pid * NUM_HEADS + h_offs, l_i)


@triton.jit
def _mla_decode_combine_kernel(
    mid_acc_ptr, mid_m_ptr, mid_l_ptr, out_ptr, lse_ptr,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_HALF: tl.constexpr,
    NUM_HEADS: tl.constexpr,
):
    b = tl.program_id(0)
    h_offs = tl.arange(0, NUM_HEADS)
    d0 = tl.arange(0, HEAD_HALF)
    d1 = d0 + HEAD_HALF

    m_tot = tl.full([NUM_HEADS], float("-inf"), tl.float32)
    l_tot = tl.zeros([NUM_HEADS], tl.float32)
    acc0 = tl.zeros([NUM_HEADS, HEAD_HALF], tl.float32)
    acc1 = tl.zeros([NUM_HEADS, HEAD_HALF], tl.float32)

    for s in range(NUM_SPLITS):
        base = b * NUM_SPLITS + s
        m_s = tl.load(mid_m_ptr + base * NUM_HEADS + h_offs)
        l_s = tl.load(mid_l_ptr + base * NUM_HEADS + h_offs)
        ab = base * NUM_HEADS * HEAD_DIM + h_offs[:, None] * HEAD_DIM
        acc0_s = tl.load(mid_acc_ptr + ab + d0[None, :])
        acc1_s = tl.load(mid_acc_ptr + ab + d1[None, :])
        m_new = tl.maximum(m_tot, m_s)
        a_old = tl.where(m_tot == float("-inf"), 0.0, tl.exp2(m_tot - m_new))
        a_s = tl.where(m_s == float("-inf"), 0.0, tl.exp2(m_s - m_new))
        l_tot = l_tot * a_old + l_s * a_s
        acc0 = acc0 * a_old[:, None] + acc0_s * a_s[:, None]
        acc1 = acc1 * a_old[:, None] + acc1_s * a_s[:, None]
        m_tot = m_new

    valid = l_tot > 0.0
    l_safe = tl.where(valid, l_tot, 1.0)
    inv_l = tl.where(valid, 1.0 / l_safe, 0.0)
    out_base = b * NUM_HEADS * HEAD_DIM + h_offs[:, None] * HEAD_DIM
    tl.store(out_ptr + out_base + d0[None, :], (acc0 * inv_l[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + out_base + d1[None, :], (acc1 * inv_l[:, None]).to(tl.bfloat16))
    lse = tl.where(valid, m_tot + tl.log2(l_safe), float("-inf"))
    tl.store(lse_ptr + b * NUM_HEADS + h_offs, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    device = q_nope.device
    num_kv_indices = kv_indices.shape[0]

    BLOCK_N = 32
    NUM_HEADS = num_qo_heads
    HEAD_DIM = head_dim_ckv
    PE_DIM = head_dim_kpe
    HEAD_HALF = HEAD_DIM // 2

    total_blocks = (num_kv_indices + BLOCK_N - 1) // BLOCK_N
    per_batch_blocks = (total_blocks + batch_size - 1) // batch_size
    target_splits = (192 + batch_size - 1) // batch_size
    num_splits = max(1, min(32, target_splits, max(1, per_batch_blocks)))

    mid_acc = torch.empty((batch_size * num_splits, NUM_HEADS, HEAD_DIM), dtype=torch.float32, device=device)
    mid_m = torch.empty((batch_size * num_splits, NUM_HEADS), dtype=torch.float32, device=device)
    mid_l = torch.empty((batch_size * num_splits, NUM_HEADS), dtype=torch.float32, device=device)
    output = torch.empty((batch_size, NUM_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, NUM_HEADS), dtype=torch.float32, device=device)

    _mla_decode_split_kernel[(batch_size * num_splits,)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        mid_acc, mid_m, mid_l,
        float(sm_scale),
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        kv_indptr.stride(0), kv_indices.stride(0),
        NUM_SPLITS=num_splits,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=HEAD_DIM,
        HEAD_HALF=HEAD_HALF,
        PE_DIM=PE_DIM,
        NUM_HEADS=NUM_HEADS,
        num_warps=8,
        num_stages=1,
    )
    _mla_decode_combine_kernel[(batch_size,)](
        mid_acc, mid_m, mid_l, output, lse,
        NUM_SPLITS=num_splits,
        HEAD_DIM=HEAD_DIM,
        HEAD_HALF=HEAD_HALF,
        NUM_HEADS=NUM_HEADS,
        num_warps=4,
        num_stages=1,
    )
    return output, lse
