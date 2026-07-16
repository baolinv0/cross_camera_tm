from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .camera_adapter import TargetCameraAdapter, _confidence_like


def _source_tensor(value: Any) -> Tensor:
    if torch.is_tensor(value):
        return value
    if hasattr(value, "output") and torch.is_tensor(value.output):
        return value.output
    if isinstance(value, dict) and torch.is_tensor(value.get("output")):
        return value["output"]
    raise TypeError("Source tone mapper must return a tensor or an object/mapping with tensor 'output'.")


class TargetTMResidualAdapter(nn.Module):
    """Bounded global plus low-frequency local tone residual.

    No high-frequency texture synthesis path is present. All trainable output
    layers are exactly zero initialized.
    """

    def __init__(self, channels: int = 3, hidden_channels: int = 8, max_residual: float = 0.15) -> None:
        super().__init__()
        self.max_residual = float(max_residual)
        self.global_residual = nn.Parameter(torch.zeros(channels))
        self.local = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, channels, 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.global_residual.zero_()
            for module in self.local:
                if isinstance(module, nn.Conv2d):
                    module.weight.zero_()
                    if module.bias is not None:
                        module.bias.zero_()

    def forward(self, image: Tensor, confidence: Tensor | float | None = None) -> Tensor:
        if image.ndim != 4:
            raise ValueError("TargetTMResidualAdapter expects a BCHW tensor.")
        low_frequency = F.avg_pool2d(image, kernel_size=5, stride=1, padding=2)
        local = self.local(low_frequency)
        global_term = self.global_residual[None, :, None, None]
        residual = self.max_residual * torch.tanh(global_term + local)
        return residual * _confidence_like(confidence, image)

    def magnitude(self) -> Tensor:
        terms = [torch.tanh(self.global_residual).abs().mean()]
        terms.extend(torch.tanh(p).abs().mean() for p in self.local.parameters())
        return torch.stack(terms).mean()


class TargetAdaptedTM(nn.Module):
    """F_source(A_target(X)) + R_target(X), with exact fallback at c=0."""

    def __init__(
        self,
        source_baseline: nn.Module,
        camera_adapter: TargetCameraAdapter | None = None,
        residual_adapter: TargetTMResidualAdapter | None = None,
        *,
        clamp_output: bool = False,
    ) -> None:
        super().__init__()
        self.source_baseline = source_baseline
        self.camera_adapter = camera_adapter or TargetCameraAdapter()
        self.residual_adapter = residual_adapter or TargetTMResidualAdapter()
        self.clamp_output = bool(clamp_output)
        self.freeze_source()

    def freeze_source(self) -> None:
        self.source_baseline.eval()
        for parameter in self.source_baseline.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> "TargetAdaptedTM":
        super().train(mode)
        self.source_baseline.eval()
        return self

    def baseline(self, image: Tensor) -> Tensor:
        return _source_tensor(self.source_baseline(image))

    def forward(
        self,
        image: Tensor,
        confidence: Tensor | float | None = None,
        *,
        return_details: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        adapted_input = self.camera_adapter(image, confidence)
        source_output = _source_tensor(self.source_baseline(adapted_input))
        residual = self.residual_adapter(image, confidence)
        output = source_output + residual
        if self.clamp_output:
            output = output.clamp(0.0, 1.0)
        if return_details:
            return {"output": output, "adapted_input": adapted_input, "source_output": source_output, "residual": residual}
        return output

    def adapter_parameters(self):
        yield from self.camera_adapter.parameters()
        yield from self.residual_adapter.parameters()

    def adapter_magnitude(self) -> Tensor:
        return 0.5 * (self.camera_adapter.magnitude() + self.residual_adapter.magnitude())
