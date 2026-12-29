# Source: FlashInfer Trace (flashinfer-ai/flashinfer-trace, Apache-2.0), solution gpt-5_triton_a41cd4
# by gpt-5-2025-08-07, target ['B200'].
# Single-launch split-KV decode: each program handles one (batch, split) with
# all 16 heads fused via tl.dot; an atomic counter elects the last split of
# each batch to run the combine in the same kernel and reset the counter for
# the next call. Workspace is cached per (device, B). num_stages stays 1:
# deeper pipelining miscompiles the indirect (kv_indices) loads on this stack.
import math
import torch
import triton
import triton.language as tl


@triton.jit
def mla_splitkv_onepass_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_ptr,
    kpe_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    pm_ptr,
    ps_ptr,
    po_ptr,
    counter_ptr,
    output_ptr,
    lse_ptr,
    B,
    H: tl.constexpr,
    DCKV: tl.constexpr,
    DKPE: tl.constexpr,
    NS: tl.constexpr,
    sm_scale,
    stride_qn_b,
    stride_qn_h,
    stride_qn_d,
    stride_qp_b,
    stride_qp_h,
    stride_qp_d,
    stride_ckv_p,
    stride_ckv_d,
    stride_kpe_p,
    stride_kpe_d,
    stride_out_b,
    stride_out_h,
    stride_out_d,
    stride_lse_b,
    stride_lse_h,
    BLOCK_TOK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // NS
    s = pid % NS
    if b >= B:
        return

    page_start = tl.load(kv_indptr_ptr + b).to(tl.int32)
    page_end = tl.load(kv_indptr_ptr + (b + 1)).to(tl.int32)
    L = page_end - page_start
    chunk = (L + NS - 1) // NS
    t0 = s * chunk
    t1 = tl.minimum(t0 + chunk, L)

    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, DCKV)
    offs_kpe = tl.arange(0, DKPE)

    m = tl.full([H], -float("inf"), dtype=tl.float32)
    S = tl.zeros([H], dtype=tl.float32)
    O = tl.zeros([H, DCKV], dtype=tl.float32)

    if t0 < t1:
        # Q transposed for tl.dot: [D, H]
        qnT = tl.load(
            q_nope_ptr + b * stride_qn_b + offs_d[:, None] * stride_qn_d + offs_h[None, :] * stride_qn_h
        )
        qpT = tl.load(
            q_pe_ptr + b * stride_qp_b + offs_kpe[:, None] * stride_qp_d + offs_h[None, :] * stride_qp_h
        )

        for start in range(t0, t1, BLOCK_TOK):
            offs_t = start + tl.arange(0, BLOCK_TOK)
            valid_t = offs_t < t1
            tok = tl.load(kv_indices_ptr + page_start + offs_t, mask=valid_t, other=0).to(tl.int32)

            K = tl.load(
                ckv_ptr + tok[:, None] * stride_ckv_p + offs_d[None, :] * stride_ckv_d,
                mask=valid_t[:, None],
                other=0.0,
            )
            KP = tl.load(
                kpe_ptr + tok[:, None] * stride_kpe_p + offs_kpe[None, :] * stride_kpe_d,
                mask=valid_t[:, None],
                other=0.0,
            )

            l = tl.dot(K, qnT) + tl.dot(KP, qpT)
            l = l * sm_scale
            l = tl.where(valid_t[:, None], l, -float("inf"))

            m_new = tl.maximum(m, tl.max(l, axis=0))
            p = tl.exp(l - m_new[None, :])
            scale = tl.exp(m - m_new)
            S = S * scale + tl.sum(p, axis=0)
            O = O * scale[:, None] + tl.dot(tl.trans(p).to(tl.bfloat16), K)
            m = m_new

    # Store partials: pm/ps [NS, B, H], po [NS, B, H, DCKV]
    pm_base = pm_ptr + (s * B + b) * H
    ps_base = ps_ptr + (s * B + b) * H
    po_base = po_ptr + ((s * B + b) * H + offs_h[:, None]) * DCKV + offs_d[None, :]
    tl.store(pm_base + offs_h, m)
    tl.store(ps_base + offs_h, S)
    tl.store(po_base, O)

    # Last split of this batch combines all partials and resets the counter.
    prev = tl.atomic_add(counter_ptr + b, 1)
    if prev == NS - 1:
        ms = tl.load(pm_ptr + (tl.arange(0, NS)[:, None] * B + b) * H + offs_h[None, :])  # [NS, H]
        m_g = tl.max(ms, axis=0)  # [H]

        S_g = tl.zeros([H], dtype=tl.float32)
        O_g = tl.zeros([H, DCKV], dtype=tl.float32)
        for s2 in range(NS):
            m_s = tl.load(pm_ptr + (s2 * B + b) * H + offs_h)
            w = tl.where(m_s == -float("inf"), 0.0, tl.exp(m_s - m_g))
            S_g += tl.load(ps_ptr + (s2 * B + b) * H + offs_h) * w
            Os = tl.load(po_ptr + ((s2 * B + b) * H + offs_h[:, None]) * DCKV + offs_d[None, :])
            O_g += Os * w[:, None]

        valid = S_g > 0.0
        O_g = tl.where(valid[:, None], O_g / S_g[:, None], 0.0)
        tl.store(
            output_ptr + b * stride_out_b + offs_h[:, None] * stride_out_h + offs_d[None, :] * stride_out_d,
            O_g.to(tl.bfloat16),
        )
        lse_val = (m_g + tl.log(S_g)) / 0.6931471805599453
        lse_val = tl.where(valid, lse_val, -float("inf"))
        tl.store(lse_ptr + b * stride_lse_b + offs_h * stride_lse_h, lse_val)
        # Reset the counter so the next launch sees zero.
        tl.store(counter_ptr + b, 0)


_ws_cache = {}


def _get_ws(device, B, NS, H, DCKV):
    key = (device.index, B)
    ws = _ws_cache.get(key)
    if ws is None:
        pm = torch.empty((NS, B, H), dtype=torch.float32, device=device)
        ps = torch.empty((NS, B, H), dtype=torch.float32, device=device)
        po = torch.empty((NS, B, H, DCKV), dtype=torch.float32, device=device)
        counter = torch.zeros((B,), dtype=torch.int32, device=device)
        ws = (pm, ps, po, counter)
        _ws_cache[key] = ws
    return ws


def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape

    orig_device = q_nope.device
    device = q_nope.device
    if device.type != "cuda":
        device = torch.device("cuda")
        q_nope = q_nope.to(device)
        q_pe = q_pe.to(device)
        ckv_cache = ckv_cache.to(device)
        kpe_cache = kpe_cache.to(device)
        kv_indptr = kv_indptr.to(device)
        kv_indices = kv_indices.to(device)

    output_dev = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse_dev = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    stride_qn_b, stride_qn_h, stride_qn_d = q_nope.stride()
    stride_qp_b, stride_qp_h, stride_qp_d = q_pe.stride()
    stride_ckv_p, _, stride_ckv_d = ckv_cache.stride()
    stride_kpe_p, _, stride_kpe_d = kpe_cache.stride()
    stride_out_b, stride_out_h, stride_out_d = output_dev.stride()
    stride_lse_b, stride_lse_h = lse_dev.stride()

    B = batch_size
    H = 16
    DCKV = 512
    DKPE = 64
    NS = 8  # KV splits
    BLOCK_TOK = 32

    pm_dev, ps_dev, po_dev, counter_dev = _get_ws(device, B, NS, H, DCKV)

    grid = (B * NS,)
    mla_splitkv_onepass_kernel[grid](
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        kv_indptr,
        kv_indices,
        pm_dev,
        ps_dev,
        po_dev,
        counter_dev,
        output_dev,
        lse_dev,
        B,
        H,
        DCKV,
        DKPE,
        NS,
        float(sm_scale),
        stride_qn_b,
        stride_qn_h,
        stride_qn_d,
        stride_qp_b,
        stride_qp_h,
        stride_qp_d,
        stride_ckv_p,
        stride_ckv_d,
        stride_kpe_p,
        stride_kpe_d,
        stride_out_b,
        stride_out_h,
        stride_out_d,
        stride_lse_b,
        stride_lse_h,
        BLOCK_TOK,
        num_warps=4,
        num_stages=1,
    )

    if orig_device.type != "cuda":
        return output_dev.to(orig_device), lse_dev.to(orig_device)
    return output_dev, lse_dev
