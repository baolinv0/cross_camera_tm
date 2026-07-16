import tempfile
import unittest
from pathlib import Path

import torch

from cross_camera_tm.certification import PseudoGTCertifier, TMSpaceProjector
from cross_camera_tm.diagnosis import FailureSliceMiner, TMFailureMiner
from cross_camera_tm.domain import TargetDomainProfiler
from cross_camera_tm.teachers import (
    Level1CandidateGenerator,
    Level2ReferenceTM,
    LowestSufficientTeacherRouter,
)
from cross_camera_tm.teachers.level2_reference import MultiExposureFusion, SyntheticExposureGenerator
from cross_camera_tm.types import CertificationResult, DomainProfile, FailureCase, TeacherCandidate, TrainingSample


def failure(issue="global_underexposure", face=False):
    return FailureCase(
        case_id="scene-1:" + issue, camera_id="iphone", input_path="input.pt", baseline_path="base.pt",
        issue_type=issue, affected_regions={"face": face}, severity=.5, confidence=.9,
        hard_defects=[], highlight_safe=True, likely_module="tone_mapping", recommended_teacher_level=1,
        diagnostics={"face_present": face, "scene_brightness_bin": "dark", "dynamic_range_bin": "medium",
                     "domain_severity": "moderate", "phase1_eligible": True, "scene_group_id": "scene-1"},
    )


class ContractAndDiagnosisTests(unittest.TestCase):
    def test_contract_rejects_unknown_supervision(self):
        with self.assertRaises(ValueError):
            TrainingSample("x", "iphone", "i", "b", None, 1, "f", "overall_iqa", .5, False, False, False)

    def test_domain_profiler_detects_exposure_shift_and_writes_contracts(self):
        source = torch.full((3, 3, 16, 16), .4)
        target = source * .4
        with tempfile.TemporaryDirectory() as tmp:
            _, profile, report = TargetDomainProfiler().run(source, target, "s24", "iphone", tmp)
            self.assertIn("exposure_scale_shift", profile.shift_types)
            self.assertLess(report["exposure_ratio"], .8)
            for name in ("domain_profile_source.json", "domain_profile_target.json", "domain_shift_report.json"):
                self.assertTrue((Path(tmp) / name).is_file())

    def test_miner_identifies_face_and_global_underexposure_with_safe_highlights(self):
        image = torch.full((1, 3, 16, 16), .18)
        image[:, :, :2] = .8
        mask = torch.zeros((1, 1, 16, 16)); mask[:, :, 5:11, 5:11] = 1
        cases = TMFailureMiner().mine(image, case_id="s", camera_id="iphone", face_mask=mask)
        issues = {case.issue_type for case in cases}
        self.assertEqual(issues, {"global_underexposure", "face_underexposure"})
        self.assertTrue(all(case.highlight_safe and not case.hard_defects for case in cases))

    def test_clipping_blocks_phase1_eligibility(self):
        image = torch.full((1, 3, 16, 16), .15); image[:, :, :4] = 1
        cases = TMFailureMiner().mine(image, case_id="s", camera_id="iphone")
        self.assertTrue(cases)
        self.assertTrue(all(not case.diagnostics["phase1_eligible"] for case in cases))

    def test_slice_grouping_uses_all_frozen_keys(self):
        groups = FailureSliceMiner().group([failure(), failure()])
        self.assertEqual(groups[0]["count"], 2)
        for key in FailureSliceMiner.FIELDS:
            self.assertIn(key, groups[0])


class TeacherCertificationProjectionTests(unittest.TestCase):
    def test_l1_generates_configured_alpha_bank(self):
        candidates = Level1CandidateGenerator(alphas=(-.5, 0, .5)).generate(torch.full((1, 3, 12, 12), .18), failure())
        self.assertEqual([candidate.parameters["alpha"] for candidate in candidates], [-.5, 0., .5])
        self.assertGreater(Level1CandidateGenerator.select(candidates).parameters["alpha"], 0)

    def test_l2_exposures_and_fusion_weights(self):
        image = torch.rand((2, 3, 12, 12)) * .6
        exposures = SyntheticExposureGenerator((-1, 0, 1))(image)
        _, weights = MultiExposureFusion()(exposures)
        self.assertEqual(exposures.shape, (2, 3, 3, 12, 12))
        self.assertTrue(torch.allclose(weights.sum(1), torch.ones_like(weights[:, 0]), atol=1e-5))

    def test_l2_emits_monotone_curve_and_two_variants(self):
        bank = [{"curve_strength": .6, "shadow": .05, "midtone": .12, "local_contrast": .1}]
        candidates = Level2ReferenceTM(parameter_bank=bank).generate(torch.full((1, 3, 16, 16), .2), failure())
        self.assertEqual({item.parameters["variant"] for item in candidates}, {"tone_only", "tone_plus_local_contrast"})
        for item in candidates:
            curve = item.parameters["tone_curve"]
            self.assertTrue(torch.all(curve[1:] >= curve[:-1]))
            self.assertLess(item.safety_metrics["fusion_weight_error"], 1e-5)

    def test_lowest_sufficient_router_does_not_call_l2_after_l1_accepts(self):
        calls = {1: 0, 2: 0}
        image = torch.full((1, 3, 8, 8), .2)

        class Generator:
            def __init__(self, level): self.teacher_level = level
            def generate(self, baseline, case, **kwargs):
                calls[self.teacher_level] += 1
                return [TeacherCandidate(str(self.teacher_level), self.teacher_level, (baseline + .08).clamp(0, 1), {}, {}, {}, {})]

        class Certifier:
            def certify(self, *args, **kwargs):
                return CertificationResult(True, "pixel", .9, 1, 1, 1, 1, 1, 1, [])

        selected, _, _ = LowestSufficientTeacherRouter([Generator(1), Generator(2)], Certifier()).route(image, failure())
        self.assertEqual(selected.teacher_level, 1)
        self.assertEqual(calls, {1: 1, 2: 0})

    def test_hard_gate_rejects_new_clipping(self):
        baseline = torch.full((1, 3, 12, 12), .2)
        unsafe = TeacherCandidate("unsafe", 1, torch.ones_like(baseline), {}, {}, {}, {})
        result = PseudoGTCertifier().certify(baseline, unsafe, failure())
        self.assertFalse(result.accepted)
        self.assertIn("new_large_area_clipping", result.rejection_reasons)

    def test_projection_bounds_monotonicity_and_routing(self):
        baseline = torch.linspace(.03, .9, 16).view(1, 1, 1, 16).expand(1, 3, 16, 16)
        candidate = (baseline * 1.4).clamp(0, 1)
        projector = TMSpaceProjector(min_gain=.8, max_gain=1.5, pixel_error_threshold=.03, preference_error_threshold=.12)
        target = projector.project(baseline, candidate)
        self.assertGreaterEqual(float(target.gain_map.min()), .8 - 1e-6)
        self.assertLessEqual(float(target.gain_map.max()), 1.5 + 1e-6)
        self.assertTrue(torch.all(target.tone_curve[1:] >= target.tone_curve[:-1]))
        self.assertIn(target.metadata["routing"], {"pixel", "preference"})
        self.assertEqual(projector.route(.2), "reject")


if __name__ == "__main__":
    unittest.main()
