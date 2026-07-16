"""Stable, JSON-friendly contracts shared by all cross-camera TM stages."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


SHIFT_TYPES = {
    "exposure_scale_shift", "chromaticity_shift", "highlight_headroom_shift",
    "shadow_distribution_shift", "semantic_distribution_shift", "unknown_shift",
}
SUPERVISION_TYPES = {"pixel", "parameter", "preference", "diagnostic_only", "reject"}


def json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, Tensor):
        value = value.detach().cpu()
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


class JSONContract:
    def to_dict(self) -> dict[str, Any]:
        return json_safe(self)


@dataclass
class DomainProfile(JSONContract):
    camera_id: str
    num_samples: int
    luminance_stats: dict
    chromaticity_stats: dict
    highlight_stats: dict
    shadow_stats: dict
    semantic_stats: dict
    feature_distance: float | None
    shift_types: list[str]
    severity: str
    metadata: dict

    def __post_init__(self) -> None:
        unknown = set(self.shift_types) - SHIFT_TYPES
        if unknown:
            raise ValueError(f"unsupported shift types: {sorted(unknown)}")
        if self.num_samples < 0:
            raise ValueError("num_samples must be non-negative")


@dataclass
class FailureCase(JSONContract):
    case_id: str
    camera_id: str
    input_path: str
    baseline_path: str
    issue_type: str
    affected_regions: dict
    severity: float
    confidence: float
    hard_defects: list[str]
    highlight_safe: bool
    likely_module: str
    recommended_teacher_level: int
    diagnostics: dict

    def __post_init__(self) -> None:
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0, 1]")
        if not 0 <= self.severity <= 1:
            raise ValueError("severity must be in [0, 1]")


@dataclass
class TeacherCandidate(JSONContract):
    candidate_id: str
    teacher_level: int
    image: Tensor
    parameters: dict
    provenance: dict
    issue_metrics: dict
    safety_metrics: dict

    def __post_init__(self) -> None:
        if self.teacher_level not in (1, 2, 3):
            raise ValueError("teacher_level must be 1, 2, or 3")
        if not isinstance(self.image, Tensor) or self.image.ndim not in (3, 4):
            raise ValueError("image must be a CHW or BCHW torch Tensor")


@dataclass
class CertificationResult(JSONContract):
    accepted: bool
    supervision_type: str
    confidence_weight: float
    issue_improvement_score: float
    fidelity_score: float
    support_score: float
    feasibility_score: float
    domain_score: float
    learnability_score: float
    rejection_reasons: list[str]

    def __post_init__(self) -> None:
        if self.supervision_type not in SUPERVISION_TYPES:
            raise ValueError(f"unsupported supervision_type: {self.supervision_type}")
        if not 0 <= self.confidence_weight <= 1:
            raise ValueError("confidence_weight must be in [0, 1]")
        if self.accepted and self.supervision_type == "reject":
            raise ValueError("accepted result cannot use reject supervision")


@dataclass
class ProjectedTarget(JSONContract):
    image: Tensor
    gain_map: Tensor
    tone_curve: Tensor | None
    projection_error: float
    feasibility_score: float
    metadata: dict


@dataclass
class TrainingSample(JSONContract):
    case_id: str
    camera_id: str
    input_path: str
    baseline_path: str
    target_path: str | None
    teacher_level: int
    failure_slice: str
    supervision_type: str
    confidence_weight: float
    is_source_replay: bool
    is_target_good_anchor: bool
    is_ood: bool
    provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.supervision_type not in SUPERVISION_TYPES:
            raise ValueError(f"unsupported supervision_type: {self.supervision_type}")
        if not 0 <= self.confidence_weight <= 1:
            raise ValueError("confidence_weight must be in [0, 1]")
