from __future__ import annotations

import torch
from torch import Tensor


class DomainNormalizer:
    """Robust, interpretable exposure/per-channel normalization."""

    def __init__(self, eps: float = 1e-6, max_scale: float = 4.0) -> None:
        self.eps, self.max_scale = eps, max_scale

    def estimate(self, source: Tensor, target: Tensor) -> dict[str, Tensor]:
        if source.ndim != 4 or target.ndim != 4 or source.shape[1] != 3 or target.shape[1] != 3:
            raise ValueError("expected BCHW linear RGB")
        reduce = (0, 2, 3)
        src_rgb = source.mean(dim=reduce)
        tgt_rgb = target.mean(dim=reduce)
        scale = (src_rgb / (tgt_rgb + self.eps)).clamp(1 / self.max_scale, self.max_scale)
        return {"per_channel_scale": scale}

    def __call__(self, image: Tensor, parameters: dict[str, Tensor]) -> Tensor:
        scale = parameters["per_channel_scale"]
        while scale.ndim < image.ndim:
            scale = scale.unsqueeze(-1)
        return (image * scale).clamp(0, 1)
