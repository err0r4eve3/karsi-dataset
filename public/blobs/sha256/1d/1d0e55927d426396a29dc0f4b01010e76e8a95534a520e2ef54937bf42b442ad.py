import math
import torch
import torch.nn as nn

class Model(nn.Module):
    """Meta Muse-Glimmer style 16:1 GQA sliding-window decode attention
    with weightless QK-RMSNorm, extra_query_scale, and sigmoid attention output gate.
    """
    def __init__(
        self,
        num_heads: int = 32,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        window_size: int = 2048,
        extra_query_scale: float = 1.15,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.window_size = window_size
        self.extra_query_scale = extra_query_scale
        self.rms_eps = rms_eps

    def forward(
        self,
        q: torch.Tensor,              # [B, H_q, D] bf16
        k_cache: torch.Tensor,        # [B, S, H_kv, D] bf16
        v_cache: torch.Tensor,        # [B, S, H_kv, D] bf16
        cache_seqlens: torch.Tensor,  # [B] int32, each in [1, S]
        attn_gate: torch.Tensor,      # [B, H_q * D] bf16
    ) -> torch.Tensor:
        orig_dtype = q.dtype
        bsz, h_q, d = q.shape
        _, max_s, h_kv, _ = k_cache.shape
        groups = h_q // h_kv

        # 1. Weightless RMSNorm on Q and K + extra_query_scale
        qf = q.float()
        qf = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        qf = qf * (self.extra_query_scale / math.sqrt(d))

        kf = k_cache.float()
        kf = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        vf = v_cache.float()

        # 2. Expand GQA KV heads: [B, S, H_kv, D] -> [B, H_q, S, D]
        kf = kf.permute(0, 2, 1, 3).repeat_interleave(groups, dim=1)
        vf = vf.permute(0, 2, 1, 3).repeat_interleave(groups, dim=1)

        # 3. Sliding-window causal mask: valid t in [max(0, L_b - window_size), L_b)
        pos = torch.arange(max_s, device=q.device, dtype=torch.int32).unsqueeze(0)  # [1, S]
        lens = cache_seqlens.unsqueeze(1)  # [B, 1]
        win_start = torch.clamp(lens - self.window_size, min=0)
        valid = (pos >= win_start) & (pos < lens)  # [B, S]

        scores = torch.matmul(qf.unsqueeze(2), kf.transpose(-1, -2)).squeeze(2)  # [B, H_q, S]
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs.unsqueeze(2), vf).squeeze(2)  # [B, H_q, D]

        # 4. Muse sigmoid attention output gate
        gated = ctx.reshape(bsz, h_q * d) * torch.sigmoid(attn_gate.float())
        return gated.to(orig_dtype)
