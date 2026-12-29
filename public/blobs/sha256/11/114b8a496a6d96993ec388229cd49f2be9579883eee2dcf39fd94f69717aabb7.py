import math
import torch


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

    # Clamp invalid (-1) indices once; keep dtype int32 to halve index traffic.
    safe = torch.where(sparse_indices < 0, torch.zeros_like(sparse_indices), sparse_indices)

    # View caches as [num_pages * page_size, D] without copying; both are
    # contiguous so reshape is a zero-cost view.
    Kc_all = ckv_cache.reshape(-1, head_dim_ckv)
    Kp_all = kpe_cache.reshape(-1, head_dim_kpe)

    # bf16 gather: half the bytes of the fp32 path.
    Kc = Kc_all[safe.long()]  # [num_tokens, topk, 512] bf16
    Kp = Kp_all[safe.long()]  # [num_tokens, topk, 64] bf16

    # fp32 math exactly like the reference, but keep K gather in bf16->fp32 only once
    qn = q_nope.to(torch.float32)
    qp = q_pe.to(torch.float32)
    Kc_f = Kc.float()  # in-place-free fp32 upcast of the bf16 gather
    Kp_f = Kp.float()

    logits = torch.einsum("nhd,ntd->nht", qn, Kc_f) + torch.einsum("nhd,ntd->nht", qp, Kp_f)
    logits = logits * sm_scale
    logits = logits.masked_fill((sparse_indices < 0).unsqueeze(1), float("-inf"))

    lse = torch.logsumexp(logits, dim=-1) / math.log(2.0)

    attn = torch.softmax(logits, dim=-1)
    output = torch.einsum("nht,ntd->nhd", attn, Kc_f).to(torch.bfloat16)

    return output, lse
