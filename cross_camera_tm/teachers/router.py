from __future__ import annotations

from typing import Any
from ..types import CertificationResult, FailureCase, TeacherCandidate


class LowestSufficientTeacherRouter:
    """Calls the next teacher only when every lower-level candidate fails certification."""
    def __init__(self, generators: dict[int, Any] | list[Any], certifier: Any) -> None:
        self.generators = ({g.teacher_level: g for g in generators} if isinstance(generators, list) else dict(generators))
        self.certifier = certifier

    def route(self, baseline_image, failure_case: FailureCase, levels=(1, 2), **kwargs):
        trace = []
        for level in sorted(set(levels)):
            generator = self.generators.get(level)
            if generator is None: continue
            candidates = generator.generate(baseline_image, failure_case, **kwargs)
            accepted = []
            for candidate in candidates:
                result = self.certifier.certify(baseline_image, candidate, failure_case, **kwargs)
                trace.append({"level": level, "candidate": candidate, "certification": result})
                if result.accepted: accepted.append((candidate, result))
            if accepted:
                candidate, result = max(accepted, key=lambda pair: (pair[1].supervision_type == "pixel", pair[1].confidence_weight))
                return candidate, result, trace
        return None, None, trace

    __call__ = route
