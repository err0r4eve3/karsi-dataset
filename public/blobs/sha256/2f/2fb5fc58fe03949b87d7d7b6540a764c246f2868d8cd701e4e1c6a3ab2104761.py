# Source: FlashInfer Trace (flashinfer-ai/flashinfer-trace, Apache-2.0), solution gpt-5_triton_a41cd4
# by gpt-5-2025-08-07, target ['B200']. Adapted for tiled MLA decode.
import math
import torch
import triton
import triton.language as tl


@triton.jit
def mla_paged_decode_h16_ckv512_kpe64_ps1_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_ptr,
    kpe_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    output_ptr,
    lse_ptr,
    B,
    H: tl.constexpr,
    DCKV: tl.constexpr,
    DKPE: tl.constexpr,
    sm_scale,
    stride_qn_b,
    stride_qn_h,
    stride_qn_d,
    stride_qp_b,
    stride_qp_h,
    stride_qp_d,
    stride_ckv_p: tl.constexpr,
    stride_ckv_d,
    stride_kpe_p: tl.constexpr,
    stride_kpe_d,
    stride_out_b,
    stride_out_h,
    stride_out_d,
    stride_lse_b,
    stride_lse_h,
    SPLITS: tl.constexpr,
    BLOCK_TOK: tl.constexpr,
    BLOCK_DCKV: tl.constexpr,
    BLOCK_DKPE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.arange(0, H)
    d = tl.arange(0, DCKV)
    e = tl.arange(0, DKPE)
    first = tl.load(kv_indptr_ptr + b)
    length = tl.load(kv_indptr_ptr + b + 1) - first
    part = tl.program_id(1)
    span = tl.cdiv(length, SPLITS)
    first += part * span
    length = tl.maximum(0, tl.minimum(span, length - part * span))
    row = b * SPLITS + part
    q = tl.load(q_nope_ptr + b * stride_qn_b + h[:, None] * stride_qn_h + d[None, :])
    qp = tl.load(q_pe_ptr + b * stride_qp_b + h[:, None] * stride_qp_h + e[None, :])
    m = tl.full((H,), -float("inf"), tl.float32)
    z = tl.zeros((H,), tl.float32)
    acc = tl.zeros((H, DCKV), tl.float32)
    for start in range(0, length, BLOCK_TOK):
        t = start + tl.arange(0, BLOCK_TOK)
        valid = t < length
        idx = tl.load(kv_indices_ptr + first + t, valid, 0)
        k = tl.load(ckv_ptr + idx[:, None] * stride_ckv_p + d[None, :], valid[:, None], 0.)
        kp = tl.load(kpe_ptr + idx[:, None] * stride_kpe_p + e[None, :], valid[:, None], 0.)
        logits = tl.dot(q, tl.trans(k)) + tl.dot(qp, tl.trans(kp))
        logits = tl.where(valid[None, :], logits * (sm_scale * 1.4426950408889634), -float("inf"))
        new_m = tl.maximum(m, tl.max(logits, 1))
        correction = tl.exp2(m - new_m)
        prob = tl.exp2(logits - new_m[:, None])
        z = z * correction + tl.sum(prob, 1)
        acc = tl.dot(prob.to(tl.bfloat16), k, acc * correction[:, None])
        m = new_m
    result = acc / tl.where(z > 0, z, 1.)[:, None]
    tl.store(output_ptr + row * stride_out_b + h[:, None] * stride_out_h + d[None, :], result)
    tl.store(lse_ptr + row * stride_lse_b + h * stride_lse_h, m + tl.log2(z))


@triton.jit
def merge_parts(tmp, logs, out, lse, SPLITS: tl.constexpr, H: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    batch = pid // H
    rows = (batch * SPLITS + tl.arange(0, SPLITS)) * H + pid % H
    d = tl.arange(0, D)
    x = tl.load(logs + rows)
    m = tl.max(x, 0)
    w = tl.exp2(x - tl.where(m == -float("inf"), 0., m))
    z = tl.sum(w, 0)
    y = tl.load(tmp + rows[:, None] * D + d[None, :])
    val = tl.sum(w[:, None] * y, 0) / tl.where(z > 0, z, 1.)
    tl.store(out + pid * D + d, val.to(tl.bfloat16))
    tl.store(lse + pid, m + tl.log2(z))


def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    # Validate dtypes
    assert q_nope.dtype == torch.bfloat16, "q_nope must be bfloat16"
    assert q_pe.dtype == torch.bfloat16, "q_pe must be bfloat16"
    assert ckv_cache.dtype == torch.bfloat16, "ckv_cache must be bfloat16"
    assert kpe_cache.dtype == torch.bfloat16, "kpe_cache must be bfloat16"
    assert kv_indptr.dtype == torch.int32, "kv_indptr must be int32"
    assert kv_indices.dtype == torch.int32, "kv_indices must be int32"

    # Shapes and constants
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]
    num_kv_indices = kv_indices.shape[0]

    assert num_qo_heads == 16, "num_qo_heads must be 16"
    assert head_dim_ckv == 512, "head_dim_ckv must be 512"
    assert head_dim_kpe == 64, "head_dim_kpe must be 64"
    assert page_size == 1, "page_size must be 1"

    assert len_indptr == batch_size + 1, "len_indptr must equal batch_size + 1"
    # Valid CSR offsets are guaranteed by the caller. Avoid a device sync.

    # Device handling
    orig_device = q_nope.device
    if q_nope.is_cuda:
        device = q_nope.device
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available, but Triton kernel requires a GPU.")
        device = torch.device("cuda")

    # Move tensors to device
    def to_dev(t):
        return t.to(device, non_blocking=True)

    q_nope_dev = to_dev(q_nope.contiguous())
    q_pe_dev = to_dev(q_pe.contiguous())
    # Squeeze page dimension (ps=1)
    ckv_dev = to_dev(ckv_cache.squeeze(1).contiguous())  # [num_pages, 512]
    kpe_dev = to_dev(kpe_cache.squeeze(1).contiguous())  # [num_pages, 64]
    kv_indptr_dev = to_dev(kv_indptr.contiguous())
    kv_indices_dev = to_dev(kv_indices.contiguous())

    # Outputs
    output_dev = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse_dev = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    # Strides (elements)
    stride_qn_b, stride_qn_h, stride_qn_d = q_nope_dev.stride()
    stride_qp_b, stride_qp_h, stride_qp_d = q_pe_dev.stride()
    stride_ckv_p, stride_ckv_d = ckv_dev.stride()
    stride_kpe_p, stride_kpe_d = kpe_dev.stride()
    stride_out_b, stride_out_h, stride_out_d = output_dev.stride()
    stride_lse_b, stride_lse_h = lse_dev.stride()

    # Launch configuration
    B = batch_size
    H = 16
    DCKV = 512
    DKPE = 64
    # Token block and vector block sizes
    # Smaller BLOCK_TOK for better numerical stability and register pressure
    BLOCK_TOK = 16
    BLOCK_DCKV = 128
    BLOCK_DKPE = 64

    splits = 16 if num_kv_indices > B * BLOCK_TOK else 1
    tmp = torch.empty((B * splits, H, DCKV), dtype=torch.float32, device=device) if splits > 1 else output_dev
    logs = torch.empty((B * splits, H), dtype=torch.float32, device=device) if splits > 1 else lse_dev
    grid = (B, splits)

    mla_paged_decode_h16_ckv512_kpe64_ps1_kernel[grid](
        q_nope_dev,
        q_pe_dev,
        ckv_dev,
        kpe_dev,
        kv_indptr_dev,
        kv_indices_dev,
        tmp,
        logs,
        B,
        H,
        DCKV,
        DKPE,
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
        splits,
        BLOCK_TOK,
        BLOCK_DCKV,
        BLOCK_DKPE,
        num_warps=4,
        num_stages=2,
    )

    if splits > 1:
        merge_parts[(B * H,)](tmp, logs, output_dev, lse_dev, splits, H, DCKV)

    # Move outputs back to original device
    output = output_dev.to(orig_device, non_blocking=True)
    lse = lse_dev.to(orig_device, non_blocking=True)
    return output, lse