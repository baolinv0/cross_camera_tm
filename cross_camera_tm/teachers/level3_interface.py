from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Protocol
from torch import Tensor
from ..types import TeacherCandidate


@dataclass
class AdaptivePromptSpec:
    issue_type: str
    desired_change: str
    forbidden_changes: list[str] = field(default_factory=list)
    semantic_context: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProtectedRegionSpec:
    name: str
    mask: Tensor
    protection_strength: float = 1.
    constraints: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationTrace:
    model_id: str
    prompt: AdaptivePromptSpec
    seed: int
    inputs: dict[str, Any]
    outputs: dict[str, Any]


class Level3GenerativeTeacher(Protocol):
    def generate(self, baseline_image, failure_report, level2_anchor,
                 protected_regions, constraints) -> list[TeacherCandidate]: ...
