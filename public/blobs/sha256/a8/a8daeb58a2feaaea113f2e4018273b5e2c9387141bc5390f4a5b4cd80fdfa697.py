import torch
import torch.nn as nn

class Model(nn.Module):
    """GLM-5.3 Prefill Dense 128x128 Block-Scale FP8 (E4M3FN stored as uint8) x BF16 Linear Projection.

    Computes Y = X @ dequant(W_u8, W_scale)^T in BF16, where:
      - x: bfloat16[T, K]
      - w_u8: uint8[O, K] (IEEE/OCP float8_e4m3fn bit pattern; K is divisible by 128; O may have a 64-row tail e.g. O=2624)
      - w_scale: float32[ceil(O / 128), K // 128] (128x128 block scale_inv)
    """
    def __init__(self, out_features: int, in_features: int) -> None:
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features

    def forward(self, x: torch.Tensor, w_u8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
        o, k = w_u8.shape
        w_f32 = w_u8.view(torch.float8_e4m3fn).float().view(o, k // 128, 128)
        s = w_scale.repeat_interleave(128, dim=0)[:o]
        w_bf16 = (w_f32 * s[:, :, None]).view(o, k).to(torch.bfloat16)
        return torch.mm(x, w_bf16.t())
