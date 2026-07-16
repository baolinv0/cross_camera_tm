from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor

from .losses import (
    chroma_consistency,
    highlight_protection,
    preference_ranking_loss,
    residual_magnitude_regularization,
    source_replay_loss,
    spatial_smoothness,
    target_good_anchor_loss,
    weighted_pseudo_gt_reconstruction,
)
from .tm_residual_adapter import TargetAdaptedTM


DEFAULT_LOSS_WEIGHTS = {
    "pixel": 1.0,
    "preference": 0.25,
    "source_replay": 1.0,
    "target_good_anchor": 1.0,
    "residual_magnitude": 0.02,
    "spatial_smoothness": 0.02,
    "highlight_protection": 0.2,
    "chroma_consistency": 0.1,
}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class TargetAdapterTrainer:
    def __init__(
        self,
        model: TargetAdaptedTM,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        learning_rate: float = 1e-3,
        loss_weights: Mapping[str, float] | None = None,
        source_checkpoint_sha256: str | None = None,
        baseline_identity: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.model.freeze_source()
        self.optimizer = optimizer or torch.optim.Adam(list(model.adapter_parameters()), lr=learning_rate)
        self.loss_weights = {**DEFAULT_LOSS_WEIGHTS, **dict(loss_weights or {})}
        self.source_checkpoint_sha256 = source_checkpoint_sha256
        self.baseline_identity = dict(baseline_identity or {})
        self.step = 0
        self.best_metric: float | None = None
        self.best_state: dict[str, Any] | None = None

    @staticmethod
    def _tensor(batch: Mapping[str, Any], *names: str) -> Tensor | None:
        for name in names:
            value = batch.get(name)
            if torch.is_tensor(value):
                return value
        return None

    def _validate_supervision(self, batch: Mapping[str, Any]) -> None:
        if "overall_iqa" in batch and not any(k in batch for k in ("supervision_type", "accepted_pixel", "accepted_mask")):
            raise ValueError("An overall IQA score cannot authorize pixel supervision.")
        if self._tensor(batch, "target", "pixel_target") is not None and not any(
            k in batch for k in ("supervision_type", "accepted_pixel", "accepted_mask")
        ):
            raise ValueError("Pixel targets require explicit certification metadata.")

    def compute_losses(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        self._validate_supervision(batch)
        image = self._tensor(batch, "input", "image")
        if image is None:
            raise ValueError("Training batch is missing input/image tensor.")
        confidence = batch.get("confidence_weight", batch.get("confidence", 1.0))
        details = self.model(image, confidence, return_details=True)
        prediction, residual = details["output"], details["residual"]
        with torch.no_grad():
            baseline = self.model.baseline(image)
        zero = prediction.sum() * 0.0
        losses: dict[str, Tensor] = {}

        target = self._tensor(batch, "target", "pixel_target")
        accepted = batch.get("accepted_pixel", batch.get("accepted_mask"))
        supervision = batch.get("supervision_type")
        if accepted is None and supervision is not None:
            if isinstance(supervision, str):
                accepted = image.new_full((image.shape[0],), float(supervision == "pixel"))
            else:
                accepted = image.new_tensor([float(item == "pixel") for item in supervision])
        losses["pixel"] = (
            weighted_pseudo_gt_reconstruction(prediction, target, confidence, accepted)
            if target is not None and accepted is not None
            else zero
        )

        preferred = self._tensor(batch, "preferred", "preference_target")
        losses["preference"] = (
            preference_ranking_loss(prediction, preferred, baseline, confidence) if preferred is not None else zero
        )

        replay_mask = batch.get("is_source_replay")
        good_mask = batch.get("is_target_good_anchor")
        if replay_mask is not None:
            weights = torch.as_tensor(replay_mask, device=image.device, dtype=image.dtype).reshape(-1)
            losses["source_replay"] = (torch.flatten((prediction - baseline).abs(), 1).mean(1) * weights).sum() / weights.sum().clamp_min(1.0)
        else:
            losses["source_replay"] = zero
        if good_mask is not None:
            weights = torch.as_tensor(good_mask, device=image.device, dtype=image.dtype).reshape(-1)
            losses["target_good_anchor"] = (torch.flatten((prediction - baseline).abs(), 1).mean(1) * weights).sum() / weights.sum().clamp_min(1.0)
        else:
            losses["target_good_anchor"] = zero
        losses["residual_magnitude"] = residual_magnitude_regularization(residual)
        losses["spatial_smoothness"] = spatial_smoothness(residual)
        losses["highlight_protection"] = highlight_protection(prediction, baseline)
        losses["chroma_consistency"] = chroma_consistency(prediction, baseline)
        losses["total"] = sum(self.loss_weights[name] * value for name, value in losses.items())
        return losses

    def train_step(self, batch: Mapping[str, Any]) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        losses = self.compute_losses(batch)
        losses["total"].backward()
        self.optimizer.step()
        self.model.freeze_source()
        self.step += 1
        return {name: float(value.detach()) for name, value in losses.items()}

    def checkpoint_payload(self, extra_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return {
            "format_version": 1,
            "camera_adapter": self.model.camera_adapter.state_dict(),
            "tm_residual_adapter": self.model.residual_adapter.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self.step,
            "best_metric": self.best_metric,
            "source_checkpoint_sha256": self.source_checkpoint_sha256,
            "baseline_identity": self.baseline_identity,
            "loss_weights": self.loss_weights,
            "metadata": dict(extra_metadata or {}),
        }

    def save_checkpoint(self, path: str | Path, *, extra_metadata: Mapping[str, Any] | None = None) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint_payload(extra_metadata), destination)
        return destination

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        expected_source_sha256: str | None = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        expected = expected_source_sha256 or self.source_checkpoint_sha256
        actual = payload.get("source_checkpoint_sha256")
        if expected is not None and actual != expected:
            raise ValueError(f"Source checkpoint mismatch: expected {expected}, found {actual}.")
        self.model.camera_adapter.load_state_dict(payload["camera_adapter"], strict=strict)
        self.model.residual_adapter.load_state_dict(payload["tm_residual_adapter"], strict=strict)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.step = int(payload.get("step", 0))
        self.best_metric = payload.get("best_metric")
        self.model.freeze_source()
        return payload

    def remember_best(self, metric: float, *, lower_is_better: bool = True) -> bool:
        improved = self.best_metric is None or (metric < self.best_metric if lower_is_better else metric > self.best_metric)
        if improved:
            self.best_metric = float(metric)
            self.best_state = copy.deepcopy(self.checkpoint_payload())
        return improved

    def rollback_best(self) -> None:
        if self.best_state is None:
            raise RuntimeError("No best checkpoint has been recorded.")
        payload = copy.deepcopy(self.best_state)
        self.model.camera_adapter.load_state_dict(payload["camera_adapter"])
        self.model.residual_adapter.load_state_dict(payload["tm_residual_adapter"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.step = int(payload["step"])
        self.best_metric = payload["best_metric"]
        self.model.freeze_source()

    rollback = rollback_best


AdapterTrainer = TargetAdapterTrainer
