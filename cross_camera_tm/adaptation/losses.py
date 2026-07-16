from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def _sample_mean(value: Tensor) -> Tensor:
    return value.flatten(1).mean(1)


def _weights(reference: Tensor, confidence: Tensor | float | None, mask: Tensor | None = None) -> Tensor:
    batch = reference.shape[0]
    if confidence is None:
        weight = reference.new_ones(batch)
    else:
        weight = torch.as_tensor(confidence, dtype=reference.dtype, device=reference.device).reshape(-1)
        if weight.numel() == 1:
            weight = weight.expand(batch)
        if weight.numel() != batch:
            raise ValueError("Confidence must be scalar or have one value per sample.")
    if mask is not None:
        selected = torch.as_tensor(mask, dtype=reference.dtype, device=reference.device).reshape(-1)
        if selected.numel() != batch:
            raise ValueError("Mask must have one value per sample.")
        weight = weight * selected
    return weight.clamp_min(0.0)


def _weighted_average(values: Tensor, weights: Tensor) -> Tensor:
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def weighted_pseudo_gt_reconstruction(
    prediction: Tensor,
    target: Tensor,
    confidence: Tensor | float | None,
    accepted_mask: Tensor | None = None,
) -> Tensor:
    return _weighted_average(_sample_mean((prediction - target).abs()), _weights(prediction, confidence, accepted_mask))


def preference_ranking_loss(
    prediction: Tensor,
    preferred: Tensor,
    baseline: Tensor,
    confidence: Tensor | float | None = None,
    margin: float = 0.01,
) -> Tensor:
    adapted_distance = _sample_mean((prediction - preferred).abs())
    baseline_distance = _sample_mean((baseline - preferred).abs())
    loss = F.relu(float(margin) + adapted_distance - baseline_distance)
    return _weighted_average(loss, _weights(prediction, confidence))


def source_replay_loss(prediction: Tensor, baseline: Tensor) -> Tensor:
    return F.l1_loss(prediction, baseline)


def target_good_anchor_loss(prediction: Tensor, baseline: Tensor) -> Tensor:
    return F.l1_loss(prediction, baseline)


def residual_magnitude_regularization(residual: Tensor) -> Tensor:
    return residual.abs().mean()


def spatial_smoothness(residual: Tensor) -> Tensor:
    dx = residual[..., :, 1:] - residual[..., :, :-1]
    dy = residual[..., 1:, :] - residual[..., :-1, :]
    return dx.abs().mean() + dy.abs().mean()


def highlight_protection(prediction: Tensor, baseline: Tensor, threshold: float = 0.9) -> Tensor:
    mask = (baseline.max(dim=1, keepdim=True).values >= threshold).to(prediction.dtype)
    return ((prediction - baseline).abs() * mask).sum() / (mask.sum() * prediction.shape[1]).clamp_min(1.0)


def chroma_consistency(prediction: Tensor, reference: Tensor, eps: float = 1e-6) -> Tensor:
    pred_chroma = prediction / prediction.sum(dim=1, keepdim=True).clamp_min(eps)
    ref_chroma = reference / reference.sum(dim=1, keepdim=True).clamp_min(eps)
    return (pred_chroma - ref_chroma).abs().mean()


class ConfidenceWeightedLoss(torch.nn.Module):
    def forward(self, prediction: Tensor, target: Tensor, confidence: Tensor, accepted_mask: Tensor | None = None) -> Tensor:
        return weighted_pseudo_gt_reconstruction(prediction, target, confidence, accepted_mask)


# Descriptive aliases kept as part of the public training contract.
confidence_weighted_l1 = weighted_pseudo_gt_reconstruction
weighted_reconstruction_loss = weighted_pseudo_gt_reconstruction
