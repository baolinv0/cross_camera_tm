from __future__ import annotations

import torch
from torch import Tensor, nn


def _confidence_like(confidence: Tensor | float | None, image: Tensor) -> Tensor:
    if confidence is None:
        return image.new_ones((image.shape[0], 1, 1, 1))
    value = torch.as_tensor(confidence, dtype=image.dtype, device=image.device)
    if value.ndim == 0:
        value = value.expand(image.shape[0])
    if value.shape[0] != image.shape[0]:
        raise ValueError("Confidence must be scalar or have one value per sample.")
    value = value.reshape(image.shape[0], -1)
    if value.shape[1] != 1:
        raise ValueError("Confidence must contain one scalar per sample.")
    value = value[:, :, None, None]
    return value.clamp(0.0, 1.0)


class TargetCameraAdapter(nn.Module):
    """Zero-initialized, interpretable input-domain normalization.

    It can learn one exposure scale, per-channel scales, and a bounded 1x1
    residual.  The confidence blend guarantees exact identity at confidence 0.
    """

    def __init__(
        self,
        channels: int = 3,
        *,
        max_log_exposure: float = 0.5,
        max_log_channel_scale: float = 0.25,
        max_residual: float = 0.05,
        use_pointwise_residual: bool = True,
    ) -> None:
        super().__init__()
        self.max_log_exposure = float(max_log_exposure)
        self.max_log_channel_scale = float(max_log_channel_scale)
        self.max_residual = float(max_residual)
        self.exposure = nn.Parameter(torch.zeros(()))
        self.channel_scale = nn.Parameter(torch.zeros(channels))
        self.pointwise = nn.Conv2d(channels, channels, 1, bias=True) if use_pointwise_residual else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.exposure.zero_()
            self.channel_scale.zero_()
            if self.pointwise is not None:
                self.pointwise.weight.zero_()
                self.pointwise.bias.zero_()

    def forward(self, image: Tensor, confidence: Tensor | float | None = None) -> Tensor:
        if image.ndim != 4:
            raise ValueError("TargetCameraAdapter expects a BCHW tensor.")
        exposure = self.max_log_exposure * torch.tanh(self.exposure)
        channel = self.max_log_channel_scale * torch.tanh(self.channel_scale)
        adapted = image * torch.exp(exposure + channel[None, :, None, None])
        if self.pointwise is not None:
            adapted = adapted + self.max_residual * torch.tanh(self.pointwise(image))
        weight = _confidence_like(confidence, image)
        return image + weight * (adapted - image)

    def magnitude(self) -> Tensor:
        values = [torch.tanh(self.exposure).abs(), torch.tanh(self.channel_scale).abs().mean()]
        if self.pointwise is not None:
            values.append(torch.tanh(self.pointwise.weight).abs().mean())
            values.append(torch.tanh(self.pointwise.bias).abs().mean())
        return torch.stack(values).mean()
