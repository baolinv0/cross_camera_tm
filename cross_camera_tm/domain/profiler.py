from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor

from ..types import DomainProfile, json_safe


def luminance(x: Tensor) -> Tensor:
    x = x.float()
    return 0.2126 * x[..., 0:1, :, :] + 0.7152 * x[..., 1:2, :, :] + 0.0722 * x[..., 2:3, :, :]


class TargetDomainProfiler:
    def __init__(self, histogram_bins: int = 64, shadow_threshold: float = .05,
                 highlight_threshold: float = .95) -> None:
        self.histogram_bins = histogram_bins
        self.shadow_threshold = shadow_threshold
        self.highlight_threshold = highlight_threshold

    @staticmethod
    def _collect(images: Iterable[Tensor] | Tensor) -> Tensor:
        if isinstance(images, Tensor):
            return images if images.ndim == 4 else images.unsqueeze(0)
        values = [x if x.ndim == 4 else x.unsqueeze(0) for x in images]
        if not values:
            raise ValueError("domain profiler received no images")
        return torch.cat(values, dim=0)

    def profile(self, images: Iterable[Tensor] | Tensor, camera_id: str,
                semantic_masks: dict[str, Tensor] | None = None) -> DomainProfile:
        x = self._collect(images).float().clamp(0, 1)
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("expected BCHW linear RGB")
        y = luminance(x).flatten()
        q = torch.quantile(y, torch.tensor([.01, .05, .5, .95, .99], device=y.device))
        log_y = torch.log2(y + 1e-6).clamp(-16, 0)
        hist = torch.histc(log_y.cpu(), bins=self.histogram_bins, min=-16, max=0)
        hist = hist / hist.sum().clamp_min(1)
        rgb_sum = x.sum(1, keepdim=True).clamp_min(1e-6)
        chroma = x / rgb_sum
        sat = (x.max(1).values - x.min(1).values) / x.max(1).values.clamp_min(1e-6)
        local_mean = F.avg_pool2d(luminance(x), 5, stride=1, padding=2)
        local_contrast = (luminance(x) - local_mean).abs().mean()
        semantic: dict[str, object] = {}
        for name, mask in (semantic_masks or {}).items():
            m = mask.to(x.device).bool()
            if m.ndim == 3:
                m = m.unsqueeze(1)
            values = luminance(x)[m]
            semantic[name] = {"present": bool(values.numel()), "mean_luminance": float(values.mean()) if values.numel() else None}
        return DomainProfile(
            camera_id=camera_id, num_samples=x.shape[0],
            luminance_stats={"log_histogram": hist.tolist(), "histogram_range": [-16, 0],
                             **dict(zip(("p1", "p5", "p50", "p95", "p99"), q.tolist())),
                             "local_contrast": float(local_contrast)},
            chromaticity_stats={"mean": chroma.mean((0, 2, 3)).tolist(),
                                "std": chroma.std((0, 2, 3)).tolist(),
                                "saturation_ratio": float((sat > .98).float().mean())},
            highlight_stats={"ratio": float((y >= self.highlight_threshold).float().mean())},
            shadow_stats={"ratio": float((y <= self.shadow_threshold).float().mean())},
            semantic_stats=semantic, feature_distance=None, shift_types=[], severity="reference",
            metadata={"linear_rgb_assumption": "BLC/WB/CCM complete", "histogram_bins": self.histogram_bins},
        )

    def compare(self, source: DomainProfile, target: DomainProfile) -> dict:
        sh = torch.tensor(source.luminance_stats["log_histogram"])
        th = torch.tensor(target.luminance_stats["log_histogram"])
        hist_distance = float(torch.sqrt(torch.mean((sh - th) ** 2)))
        exposure_ratio = target.luminance_stats["p50"] / max(source.luminance_stats["p50"], 1e-6)
        chroma_distance = float(torch.dist(torch.tensor(source.chromaticity_stats["mean"]),
                                          torch.tensor(target.chromaticity_stats["mean"])))
        shifts: list[str] = []
        if exposure_ratio < .8 or exposure_ratio > 1.25: shifts.append("exposure_scale_shift")
        if chroma_distance > .04: shifts.append("chromaticity_shift")
        if abs(target.highlight_stats["ratio"] - source.highlight_stats["ratio"]) > .03: shifts.append("highlight_headroom_shift")
        if abs(target.shadow_stats["ratio"] - source.shadow_stats["ratio"]) > .05: shifts.append("shadow_distribution_shift")
        if source.semantic_stats.keys() != target.semantic_stats.keys(): shifts.append("semantic_distribution_shift")
        if not shifts and hist_distance > .02: shifts.append("unknown_shift")
        score = min(1., hist_distance * 10 + abs(torch.log2(torch.tensor(exposure_ratio)).item()) * .25 + chroma_distance * 2)
        severity = "severe" if score >= .6 else "moderate" if score >= .25 else "mild"
        target.feature_distance, target.shift_types, target.severity = score, shifts, severity
        return {"source_camera_id": source.camera_id, "target_camera_id": target.camera_id,
                "feature_distance": score, "histogram_distance": hist_distance,
                "exposure_ratio": exposure_ratio, "chromaticity_distance": chroma_distance,
                "shift_types": shifts, "severity": severity}

    def run(self, source_images: Iterable[Tensor] | Tensor, target_images: Iterable[Tensor] | Tensor,
            source_camera_id: str, target_camera_id: str, output_dir: str | Path) -> tuple[DomainProfile, DomainProfile, dict]:
        source = self.profile(source_images, source_camera_id)
        target = self.profile(target_images, target_camera_id)
        report = self.compare(source, target)
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        for name, value in (("domain_profile_source.json", source), ("domain_profile_target.json", target),
                            ("domain_shift_report.json", report)):
            (out / name).write_text(json.dumps(json_safe(value), indent=2), encoding="utf-8")
        return source, target, report

    profile_dataset = profile
