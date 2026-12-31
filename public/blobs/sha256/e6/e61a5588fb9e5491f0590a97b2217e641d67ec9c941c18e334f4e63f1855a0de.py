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

    Kc_all = ckv_cache.reshape(-1, head_dim_ckv).to(torch.float32)
    Kp_all = kpe_cache.reshape(-1, head_dim_kpe).to(torch.float32)

    invalid_mask = sparse_indices == -1
    safe_indices = sparse_indices.clone()
    safe_indices[invalid_mask] = 0

    Kc = Kc_all[safe_indices.long()]  # [num_tokens, topk, head_dim_ckv]
    Kp = Kp_all[safe_indices.long()]  # [num_tokens, topk, head_dim_kpe]

    qn = q_nope.to(torch.float32)
    qp = q_pe.to(torch.float32)

    logits = qn @ Kc.transpose(-1, -2) + qp @ Kp.transpose(-1, -2)
    logits_scaled = logits * sm_scale
    logits_scaled.masked_fill_(invalid_mask.unsqueeze(1), float("-inf"))

    lse = torch.logsumexp(logits_scaled, dim=-1) / math.log(2.0)

    attn = torch.softmax(logits_scaled, dim=-1)
    output = (attn @ Kc).to(torch.bfloat16)

    return output, lse

# smoke
