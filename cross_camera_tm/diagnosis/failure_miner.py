from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ..types import FailureCase
from .taxonomy import is_phase1_eligible, normalize_issue


def _luma(x: Tensor) -> Tensor:
    return .2126 * x[:, :1] + .7152 * x[:, 1:2] + .0722 * x[:, 2:3]


def _mask(mask: Tensor | None, reference: Tensor) -> Tensor | None:
    if mask is None:
        return None
    if mask.ndim == 2: mask = mask[None, None]
    elif mask.ndim == 3: mask = mask[:, None] if mask.shape[0] == reference.shape[0] else mask[None]
    if mask.shape[-2:] != reference.shape[-2:]:
        mask = F.interpolate(mask.float(), reference.shape[-2:], mode="nearest")
    if mask.shape[0] == 1 and reference.shape[0] > 1: mask = mask.expand(reference.shape[0], -1, -1, -1)
    return mask.to(reference.device).float().clamp(0, 1)


class TMFailureMiner:
    """Objective/structured-IQA diagnosis. Overall IQA never becomes supervision."""

    def __init__(self, global_target: tuple[float, float] = (.28, .55),
                 face_target: tuple[float, float] = (.30, .65),
                 highlight_threshold: float = .985, clipping_limit: float = .02,
                 shadow_limit: float = .15) -> None:
        self.global_target, self.face_target = global_target, face_target
        self.highlight_threshold, self.clipping_limit, self.shadow_limit = highlight_threshold, clipping_limit, shadow_limit

    def mine(self, image: Tensor, *, case_id: str, camera_id: str, input_path: str = "",
             baseline_path: str = "", face_mask: Tensor | None = None,
             structured_iqa: Mapping[str, Any] | None = None,
             domain_severity: str = "unknown") -> list[FailureCase]:
        x = image.unsqueeze(0) if image.ndim == 3 else image
        if x.ndim != 4 or x.shape[1] != 3: raise ValueError("expected BCHW RGB")
        x = x.float().clamp(0, 1); y = _luma(x)
        face = _mask(face_mask, y)
        clipping = float((y >= self.highlight_threshold).float().mean())
        shadows = float((y <= .02).float().mean())
        hard: list[str] = []
        if clipping > self.clipping_limit: hard.append("large_area_clipping")
        if shadows > self.shadow_limit: hard.append("large_area_shadow_crushing")
        global_mid = float(torch.quantile(y.flatten(), .5))
        face_mid = float((y * face).sum() / face.sum().clamp_min(1)) if face is not None and face.sum() else None
        highlight_safe = clipping <= self.clipping_limit
        reports: list[tuple[str, float, float, dict]] = []
        if face_mid is not None and face_mid < self.face_target[0]:
            severity = min(1., (self.face_target[0] - face_mid) / self.face_target[0])
            reports.append(("face_underexposure", severity, min(.99, .7 + .29 * float(face.sum() > 8)), {"face": True}))
        if global_mid < self.global_target[0]:
            severity = min(1., (self.global_target[0] - global_mid) / self.global_target[0])
            reports.append(("global_underexposure", severity, .9, {"global": True}))
        # Structured VLM output can refine location/severity, never authorize training by itself.
        if structured_iqa and structured_iqa.get("issue_type"):
            issue = normalize_issue(str(structured_iqa["issue_type"]))
            sev = float(structured_iqa.get("severity", 0.))
            confidence = float(structured_iqa.get("confidence", 0.))
            regions = dict(structured_iqa.get("affected_regions", {}))
            if issue in {"global_underexposure", "face_underexposure"} and confidence >= .5:
                reports.append((issue, max(0., min(1., sev)), max(0., min(1., confidence)), regions))
        output: list[FailureCase] = []
        seen: set[str] = set()
        dr = float(torch.quantile(y.flatten(), .95) - torch.quantile(y.flatten(), .05))
        for issue, severity, confidence, regions in sorted(reports, key=lambda z: (z[0], -z[2])):
            if issue in seen: continue
            seen.add(issue)
            eligible = is_phase1_eligible(issue, highlight_safe, hard)
            output.append(FailureCase(
                case_id=f"{case_id}:{issue}", camera_id=camera_id, input_path=input_path,
                baseline_path=baseline_path, issue_type=issue, affected_regions=regions,
                severity=severity, confidence=confidence, hard_defects=list(hard),
                highlight_safe=highlight_safe, likely_module="tone_mapping" if eligible else "diagnostic_only",
                recommended_teacher_level=1 if eligible else 0,
                diagnostics={"global_luminance": global_mid, "face_luminance": face_mid,
                             "clipping_ratio": clipping, "shadow_ratio": shadows,
                             "face_present": face is not None and bool(face.sum()),
                             "scene_brightness_bin": "dark" if global_mid < .2 else "normal" if global_mid < .55 else "bright",
                             "dynamic_range_bin": "low" if dr < .25 else "medium" if dr < .6 else "high",
                             "domain_severity": domain_severity, "phase1_eligible": eligible,
                             "structured_iqa": dict(structured_iqa or {})},
            ))
        return output

    diagnose = mine


FailureMiner = TMFailureMiner
