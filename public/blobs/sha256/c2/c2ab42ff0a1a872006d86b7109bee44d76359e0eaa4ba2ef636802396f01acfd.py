import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    """Flux.1 / MM-DiT style weightless LayerNorm (mean + variance) with per-batch
    AdaLN-Zero (shift, scale, gate) modulation, tanh soft-capping, and gated residual addition.
    """
    def __init__(self, hidden_size: int = 3072, eps: float = 1e-6, softcap: float = 30.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.softcap = softcap

    def forward(
        self,
        x: torch.Tensor,         # [B, N, D] bf16
        residual: torch.Tensor,  # [B, N, D] bf16
        cond: torch.Tensor,      # [B, 3 * D] bf16 -> (shift, scale, gate)
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = F.layer_norm(xf, (self.hidden_size,), weight=None, bias=None, eps=self.eps)
        shift, scale, gate = cond.float().chunk(3, dim=-1)
        y = normed * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        capped = self.softcap * torch.tanh(y / self.softcap)
        out = residual.float() + gate.unsqueeze(1) * capped
        return out.to(orig_dtype)
