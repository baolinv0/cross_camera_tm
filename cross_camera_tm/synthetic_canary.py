"""Deterministic software canary; it is not real-camera performance evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from .adaptation import TargetAdaptedTM, TargetAdapterTrainer
from .certification import PseudoGTCertifier, TMSpaceProjector
from .diagnosis import TMFailureMiner
from .evaluation.metrics import compute_image_metrics
from .teachers import Level1CandidateGenerator, Level2ReferenceTM, LowestSufficientTeacherRouter
from .types import TeacherCandidate


class _FrozenIdentitySource(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image * self.scale


def build_identity_source() -> nn.Module:
    """Factory for synthetic tests; production configs must not use it."""
    return _FrozenIdentitySource()


def build_controllable_tm():
    """Factory for synthetic tests; production configs must provide the project TM."""
    from .teachers.level1_search import DeterministicControllableTM
    return DeterministicControllableTM()


class _CountedLevel2(Level2ReferenceTM):
    def __init__(self) -> None:
        super().__init__(parameter_bank=[{"curve_strength": .6, "shadow": .05, "midtone": .12, "local_contrast": 0.}])
        self.calls = 0

    def generate(self, *args, **kwargs):
        self.calls += 1
        return super().generate(*args, **kwargs)


def _midtone_scene(value: float, size: int = 24) -> torch.Tensor:
    horizontal = torch.linspace(.85, 1.15, size)[None, None, None, :]
    image = (torch.full((1, 3, size, size), value) * horizontal).clamp(0, 1)
    image[:, :, :3, :3] = .80
    return image


def run_canary(*, seed: int = 42, training_steps: int = 20) -> dict:
    torch.manual_seed(seed)
    target_input = _midtone_scene(.18)
    source_reference = _midtone_scene(.40)
    cases = TMFailureMiner(global_target=(.28, .55)).mine(target_input, case_id="synthetic-dark", camera_id="iphone")
    eligible = [case for case in cases if case.issue_type == "global_underexposure" and case.diagnostics["phase1_eligible"]]
    if len(eligible) != 1:
        raise RuntimeError(f"canary expected one eligible global-underexposure case, got {len(eligible)}")
    failure = eligible[0]

    certifier = PseudoGTCertifier(min_improvement=.01, min_fidelity=.45, min_feasibility=.45)
    level1 = Level1CandidateGenerator(alphas=(.25, .5, .75, 1.0))
    level2 = _CountedLevel2()
    selected, certification, trace = LowestSufficientTeacherRouter([level1, level2], certifier).route(target_input, failure)
    if selected is None or certification is None:
        raise RuntimeError("canary produced no certified teacher")
    projection = TMSpaceProjector(pixel_error_threshold=.08, preference_error_threshold=.18).project(target_input, selected.image)
    unsafe = TeacherCandidate("unsafe", 1, torch.ones_like(target_input), {}, {}, {}, {})
    unsafe_result = certifier.certify(target_input, unsafe, failure)

    source = build_identity_source()
    model = TargetAdaptedTM(source)
    trainer = TargetAdapterTrainer(
        model, learning_rate=.02, source_checkpoint_sha256="synthetic-only",
        loss_weights={"source_replay": 5.0},
    )
    gradient_flags = {"camera_adapter": False, "tm_residual_adapter": False, "source_baseline": False}
    for _ in range(training_steps):
        trainer.train_step({
            "input": torch.cat((target_input, source_reference)),
            "target": torch.cat((projection.image, source_reference)),
            "supervision_type": ["pixel", "pixel"],
            "confidence_weight": [certification.confidence_weight, 1.0],
            "is_source_replay": [0.0, 1.0],
        })
        gradient_flags["camera_adapter"] |= any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.camera_adapter.parameters())
        gradient_flags["tm_residual_adapter"] |= any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.residual_adapter.parameters())
        gradient_flags["source_baseline"] |= any(p.grad is not None for p in model.source_baseline.parameters())

    with torch.no_grad():
        before = model.baseline(target_input); after = model(target_input, 1.0)
        source_fallback = model(source_reference, 0.0); source_baseline = model.baseline(source_reference)
        good = _midtone_scene(.42); good_fallback = model(good, 0.0); good_baseline = model.baseline(good)
        active_source = model(source_reference, 1.0)
        before_metrics = compute_image_metrics(before); after_metrics = compute_image_metrics(after, reference=before)

    return {
        "evidence_scope": "synthetic_software_canary_only", "seed": seed, "training_steps": training_steps,
        "input": {"source_p50": float(torch.quantile(source_reference, .5)), "target_p50": float(torch.quantile(target_input, .5))},
        "failure_mining": {"issue_type": failure.issue_type, "severity": failure.severity,
                           "highlight_safe": failure.highlight_safe, "hard_defects": failure.hard_defects},
        "teacher": {"selected_level": selected.teacher_level, "selected_candidate": selected.candidate_id,
                    "level1_candidates_certified": len(trace), "level2_calls": level2.calls},
        "certification": {"accepted": certification.accepted, "confidence_weight": certification.confidence_weight,
                          "unsafe_candidate_rejected": not unsafe_result.accepted,
                          "unsafe_rejection_reasons": unsafe_result.rejection_reasons,
                          "projection_error": projection.projection_error, "projection_route": projection.metadata["routing"]},
        "evaluation": {"failure_severity_before": before_metrics.failure_severity,
                       "failure_severity_after": after_metrics.failure_severity,
                       "failure_severity_improvement": before_metrics.failure_severity - after_metrics.failure_severity,
                       "clipping_ratio_after": after_metrics.clipping_ratio,
                       "ssim_preservation": after_metrics.ssim_preservation,
                       "source_fallback_error": float((source_fallback - source_baseline).abs().max()),
                       "target_good_fallback_error": float((good_fallback - good_baseline).abs().max()),
                       "active_source_drift": float((active_source - source_baseline).abs().mean()),
                       "adapter_magnitude": float(model.adapter_magnitude())},
        "gradients": gradient_flags,
        "not_verified": ["real S24 checkpoint", "real iPhone linear RGB", "real IQA/VLM", "Level 3"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/synthetic_canary_report.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--training-steps", type=int, default=20)
    args = parser.parse_args(argv)
    report = run_canary(seed=args.seed, training_steps=args.training_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
