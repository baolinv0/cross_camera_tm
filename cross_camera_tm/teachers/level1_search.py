from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch import Tensor

from ..types import FailureCase, TeacherCandidate


def _luma(x: Tensor) -> Tensor:
    return .2126*x[:, :1] + .7152*x[:, 1:2] + .0722*x[:, 2:3]


class DeterministicControllableTM:
    """Synthetic fallback controllable TM used by dry-runs/canaries only."""
    def __call__(self, image: Tensor, alpha: float) -> Tensor:
        x = image.unsqueeze(0) if image.ndim == 3 else image
        y = _luma(x)
        midtone_weight = (1 - ((y - .45) / .55).abs()).clamp(0, 1) * (1 - y).pow(2)
        delta = .22 * float(alpha) * midtone_weight
        target_y = (y + delta).clamp(0, 1)
        out = (x * target_y / y.clamp_min(1e-5)).clamp(0, 1)
        return out.squeeze(0) if image.ndim == 3 else out


class Level1CandidateGenerator:
    teacher_level = 1
    DEFAULT_ALPHAS = (-1., -.5, 0., .25, .5, .75, 1.)

    def __init__(self, controllable_tm: Callable[[Tensor, float], Tensor] | None = None,
                 alphas: Iterable[float] | None = None) -> None:
        self.tm = controllable_tm or DeterministicControllableTM()
        self.alphas = tuple(float(x) for x in (alphas or self.DEFAULT_ALPHAS))
        if not self.alphas: raise ValueError("at least one alpha is required")

    def generate(self, baseline_image: Tensor, failure_case: FailureCase, **kwargs) -> list[TeacherCandidate]:
        base = baseline_image.unsqueeze(0) if baseline_image.ndim == 3 else baseline_image
        y0 = _luma(base)
        candidates = []
        for alpha in self.alphas:
            image = self.tm(baseline_image, alpha)
            x = image.unsqueeze(0) if image.ndim == 3 else image
            y = _luma(x)
            candidates.append(TeacherCandidate(
                candidate_id=f"{failure_case.case_id}:L1:a{alpha:+.2f}", teacher_level=1, image=image,
                parameters={"alpha": alpha},
                provenance={"teacher": "level1_controllable_tm", "case_id": failure_case.case_id,
                            "fallback_implementation": isinstance(self.tm, DeterministicControllableTM)},
                issue_metrics={"luminance_change": float(y.mean()-y0.mean()),
                               "baseline_change": float((x-base).abs().mean())},
                safety_metrics={"clipping_ratio": float((y >= .985).float().mean()),
                                "shadow_ratio": float((y <= .02).float().mean()),
                                "chroma_change": float(((x/x.sum(1,keepdim=True).clamp_min(1e-5))-
                                                        (base/base.sum(1,keepdim=True).clamp_min(1e-5))).abs().mean())},
            ))
        return candidates

    @staticmethod
    def select(candidates: list[TeacherCandidate]) -> TeacherCandidate:
        if not candidates: raise ValueError("no L1 candidates")
        def score(c: TeacherCandidate) -> float:
            return (c.issue_metrics.get("luminance_change", 0.)
                    - 4*c.safety_metrics.get("clipping_ratio", 0.)
                    - c.safety_metrics.get("chroma_change", 0.)
                    - .2*c.issue_metrics.get("baseline_change", 0.))
        return max(candidates, key=score)
