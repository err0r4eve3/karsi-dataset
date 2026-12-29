import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode_kernel(
    q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indptr_ptr, indices_ptr,
    part_o_ptr, part_lse_ptr, out_ptr, out_lse_ptr, sm_scale,
    sqn_b, sqn_h, sqn_d, sqp_b, sqp_h, sqp_d,
    sckv_p, sckv_d, skpe_p, skpe_d,
    num_splits,
    H: tl.constexpr, D_CKV: tl.constexpr, D_KPE: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, SINGLE: tl.constexpr,
):
    b = tl.program_id(0)
    split = tl.program_id(1)

    page_beg = tl.load(indptr_ptr + b)
    page_end = tl.load(indptr_ptr + b + 1)
    L = page_end - page_beg
    num_blocks = tl.cdiv(L, BLOCK_N)
    blocks_per_split = tl.cdiv(num_blocks, num_splits)
    b_start = split * blocks_per_split
    b_end = tl.minimum(num_blocks, b_start + blocks_per_split)
    count = tl.maximum(b_end - b_start, 0)

    offs_h = tl.arange(0, H)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    offs_kp = tl.arange(0, D_KPE)

    m_i = tl.full((H,), -float("inf"), tl.float32)
    l_i = tl.zeros((H,), tl.float32)
    o0 = tl.zeros((H, BLOCK_D), tl.float32)
    o1 = tl.zeros((H, BLOCK_D), tl.float32)
    o2 = tl.zeros((H, BLOCK_D), tl.float32)
    o3 = tl.zeros((H, BLOCK_D), tl.float32)

    scale_log2 = sm_scale * 1.4426950408889634

    for i in range(0, count):
        blk = b_start + i
        tok_off = blk * BLOCK_N + offs_n
        mask_n = tok_off < L
        page_idx = tl.load(indices_ptr + page_beg + tok_off, mask=mask_n, other=0)

        logits = tl.zeros((H, BLOCK_N), tl.float32)
        for dc in range(0, D_CKV, BLOCK_D):
            d_idx = dc + offs_d
            q = tl.load(
                q_nope_ptr + b * sqn_b + offs_h[:, None] * sqn_h + d_idx[None, :] * sqn_d
            )
            k = tl.load(
                ckv_ptr + page_idx[None, :] * sckv_p + d_idx[:, None] * sckv_d,
                mask=mask_n[None, :], other=0.0,
            )
            logits += tl.dot(q, k, out_dtype=tl.float32)

        qp = tl.load(
            q_pe_ptr + b * sqp_b + offs_h[:, None] * sqp_h + offs_kp[None, :] * sqp_d
        )
        kp = tl.load(
            kpe_ptr + page_idx[None, :] * skpe_p + offs_kp[:, None] * skpe_d,
            mask=mask_n[None, :], other=0.0,
        )
        logits += tl.dot(qp, kp, out_dtype=tl.float32)

        logits2 = logits * scale_log2
        logits2 = tl.where(mask_n[None, :], logits2, -float("inf"))
        m_blk = tl.max(logits2, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(logits2 - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        p_bf16 = p.to(tl.bfloat16)

        k0 = tl.load(
            ckv_ptr + page_idx[:, None] * sckv_p + (0 + offs_d)[None, :] * sckv_d,
            mask=mask_n[:, None], other=0.0,
        )
        o0 = o0 * alpha[:, None] + tl.dot(p_bf16, k0, out_dtype=tl.float32)
        k1 = tl.load(
            ckv_ptr + page_idx[:, None] * sckv_p + (BLOCK_D + offs_d)[None, :] * sckv_d,
            mask=mask_n[:, None], other=0.0,
        )
        o1 = o1 * alpha[:, None] + tl.dot(p_bf16, k1, out_dtype=tl.float32)
        k2 = tl.load(
            ckv_ptr + page_idx[:, None] * sckv_p + (2 * BLOCK_D + offs_d)[None, :] * sckv_d,
            mask=mask_n[:, None], other=0.0,
        )
        o2 = o2 * alpha[:, None] + tl.dot(p_bf16, k2, out_dtype=tl.float32)
        k3 = tl.load(
            ckv_ptr + page_idx[:, None] * sckv_p + (3 * BLOCK_D + offs_d)[None, :] * sckv_d,
            mask=mask_n[:, None], other=0.0,
        )
        o3 = o3 * alpha[:, None] + tl.dot(p_bf16, k3, out_dtype=tl.float32)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    lse_val = tl.where(l_i > 0.0, m_i + tl.log2(safe_l), -float("inf"))
    if SINGLE:
        obase = (b * H + offs_h) * D_CKV
        tl.store(out_ptr + obase[:, None] + (0 + offs_d)[None, :], (o0 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(out_ptr + obase[:, None] + (BLOCK_D + offs_d)[None, :], (o1 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(out_ptr + obase[:, None] + (2 * BLOCK_D + offs_d)[None, :], (o2 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(out_ptr + obase[:, None] + (3 * BLOCK_D + offs_d)[None, :], (o3 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(out_lse_ptr + b * H + offs_h, lse_val)
    else:
        pbase = ((b * num_splits + split) * H + offs_h) * D_CKV
        tl.store(part_o_ptr + pbase[:, None] + (0 + offs_d)[None, :], o0 * inv_l[:, None])
        tl.store(part_o_ptr + pbase[:, None] + (BLOCK_D + offs_d)[None, :], o1 * inv_l[:, None])
        tl.store(part_o_ptr + pbase[:, None] + (2 * BLOCK_D + offs_d)[None, :], o2 * inv_l[:, None])
        tl.store(part_o_ptr + pbase[:, None] + (3 * BLOCK_D + offs_d)[None, :], o3 * inv_l[:, None])
        tl.store(part_lse_ptr + (b * num_splits + split) * H + offs_h, lse_val)


@triton.jit
def _mla_reduce_kernel(
    part_o_ptr, part_lse_ptr, out_ptr, lse_ptr,
    num_splits,
    H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    pid_d = tl.program_id(2)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    m = tl.full((), -float("inf"), tl.float32)
    for s in range(0, num_splits):
        lse_s = tl.load(part_lse_ptr + (b * num_splits + s) * H + h)
        m = tl.maximum(m, lse_s)

    denom = tl.zeros((), tl.float32)
    acc = tl.zeros((BLOCK_D,), tl.float32)
    for s in range(0, num_splits):
        lse_s = tl.load(part_lse_ptr + (b * num_splits + s) * H + h)
        w = tl.exp2(lse_s - m)
        denom += w
        o_s = tl.load(part_o_ptr + ((b * num_splits + s) * H + h) * D + offs_d)
        acc += w * o_s

    is_empty = m == -float("inf")
    safe_den = tl.where(denom > 0.0, denom, 1.0)
    res = tl.where(is_empty, 0.0, acc / safe_den)
    tl.store(out_ptr + (b * H + h) * D + offs_d, res.to(tl.bfloat16))

    if pid_d == 0:
        lse_val = tl.where(is_empty, -float("inf"), m + tl.log2(safe_den))
        tl.store(lse_ptr + b * H + h, lse_val)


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
    H = 16
    D_CKV = 512
    D_KPE = 64
    BLOCK_N = 64
    BLOCK_D = 128

    blocks_total = max(1, (num_kv_indices + BLOCK_N - 1) // BLOCK_N)
    avg_blocks = max(1, (num_kv_indices + batch_size * BLOCK_N - 1) // (batch_size * BLOCK_N))
    min_ctas = max(1, (96 + batch_size - 1) // batch_size)
    max_cap = max(1, 256 // batch_size)
    num_splits = max(1, min(max(avg_blocks, min_ctas), max_cap, blocks_total))

    partial_out = torch.empty((batch_size, num_splits, H, D_CKV), dtype=torch.float32, device=device)
    partial_lse = torch.empty((batch_size, num_splits, H), dtype=torch.float32, device=device)
    output = torch.empty((batch_size, H, D_CKV), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, H), dtype=torch.float32, device=device)

    _mla_decode_kernel[(batch_size, num_splits)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices,
        partial_out, partial_lse, output, lse, sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        num_splits,
        H=H, D_CKV=D_CKV, D_KPE=D_KPE, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        SINGLE=(num_splits == 1),
        num_warps=8, num_stages=1,
    )
    if num_splits > 1:
        _mla_reduce_kernel[(batch_size, H, 2)](
            partial_out, partial_lse, output, lse,
            num_splits,
            H=H, D=D_CKV, BLOCK_D=D_CKV // 2,
            num_warps=4,
        )
    return output, lse
