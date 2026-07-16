from __future__ import annotations

import dataclasses
from typing import Any, Mapping


@dataclasses.dataclass(frozen=True)
class AcceptanceCriteria:
    min_failure_severity_improvement: float = 0.05
    max_target_good_ssim_drop: float = 0.01
    max_source_ssim_drop: float = 0.005
    max_hard_defect_rate_increase: float = 0.0
    max_compound_hard_defect_rate_increase: float = 0.0
    max_adapter_magnitude: float = 0.25


@dataclasses.dataclass(frozen=True)
class AcceptanceDecision:
    accepted: bool
    checks: dict[str, bool]
    reasons: list[str]


def _metric(group: Mapping[str, Any], branch: str, name: str) -> float:
    value = group.get(branch, {}).get(name)
    if value is None:
        raise ValueError(f"Evaluation report is missing {branch}.{name}.")
    return float(value)


def evaluate_acceptance(
    report: Mapping[str, Any],
    *,
    adapter_magnitude: float,
    criteria: AcceptanceCriteria | None = None,
) -> AcceptanceDecision:
    cfg = criteria or AcceptanceCriteria()
    groups = report.get("groups", report)
    for required in ("target_failure", "target_good", "source_regression", "target_ood"):
        if required not in groups:
            raise ValueError(f"Acceptance requires independent group '{required}'.")

    failure = groups["target_failure"]
    improvement = _metric(failure, "baseline", "failure_severity") - _metric(failure, "routed", "failure_severity")
    good_drop = 1.0 - _metric(groups["target_good"], "active_adapter_counterfactual", "ssim_preservation")
    source_drop = 1.0 - _metric(groups["source_regression"], "active_adapter_counterfactual", "ssim_preservation")
    defect_increases = []
    compound_increases = []
    for group in groups.values():
        if not isinstance(group, Mapping) or "baseline" not in group:
            continue
        defect_increases.append(_metric(group, "routed", "hard_defect_rate") - _metric(group, "baseline", "hard_defect_rate"))
        compound_increases.append(
            _metric(group, "routed", "compound_hard_defect_rate") - _metric(group, "baseline", "compound_hard_defect_rate")
        )
    checks = {
        "target_failure_improved": improvement >= cfg.min_failure_severity_improvement,
        "target_good_no_regression": good_drop <= cfg.max_target_good_ssim_drop,
        "source_no_regression": source_drop <= cfg.max_source_ssim_drop,
        "hard_defects_not_increased": max(defect_increases, default=0.0) <= cfg.max_hard_defect_rate_increase,
        "compound_hard_defects_not_increased": max(compound_increases, default=0.0) <= cfg.max_compound_hard_defect_rate_increase,
        "adapter_bounded": float(adapter_magnitude) <= cfg.max_adapter_magnitude,
    }
    reasons = [name for name, passed in checks.items() if not passed]
    return AcceptanceDecision(accepted=all(checks.values()), checks=checks, reasons=reasons)
