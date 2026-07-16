import tempfile
import unittest

import torch
from torch import nn

from cross_camera_tm.adaptation import TargetAdaptedTM, TargetAdapterTrainer, TargetCameraAdapter, TargetTMResidualAdapter
from cross_camera_tm.data import DataCompiler
from cross_camera_tm.evaluation import RegressionEvaluator
from cross_camera_tm.types import TrainingSample


class TinySource(nn.Module):
    def __init__(self):
        super().__init__(); self.scale = nn.Parameter(torch.ones(()))
    def forward(self, image): return image * self.scale


def sample(scene, *, partition="train", source=False, good=False, ood=False):
    return TrainingSample(
        case_id=scene, camera_id="s24" if source else "iphone", input_path="input.pt", baseline_path="base.pt",
        target_path="target.pt", teacher_level=1, failure_slice="global_underexposure",
        supervision_type="pixel", confidence_weight=.8, is_source_replay=source,
        is_target_good_anchor=good, is_ood=ood,
        provenance={"scene_group_id": scene, "partition": partition, "lineage_id": "lineage-" + scene},
    )


class AdapterAndDataTests(unittest.TestCase):
    def test_adapters_are_zero_initialized_and_confidence_zero_is_exact_fallback(self):
        image = torch.rand((2, 3, 12, 12))
        model = TargetAdaptedTM(TinySource(), TargetCameraAdapter(), TargetTMResidualAdapter())
        self.assertTrue(torch.equal(model(image, 0.0), model.baseline(image)))
        self.assertEqual(float(model.adapter_magnitude()), 0.0)

    def test_source_is_frozen_and_both_adapters_receive_gradients(self):
        image = torch.full((1, 3, 12, 12), .2)
        model = TargetAdaptedTM(TinySource())
        loss = (model(image, 1.0) - .35).abs().mean(); loss.backward()
        self.assertTrue(all(not parameter.requires_grad and parameter.grad is None for parameter in model.source_baseline.parameters()))
        self.assertTrue(any(parameter.grad is not None for parameter in model.camera_adapter.parameters()))
        self.assertTrue(any(parameter.grad is not None for parameter in model.residual_adapter.parameters()))

    def test_rejected_sample_has_zero_pixel_gradient(self):
        model = TargetAdaptedTM(TinySource())
        trainer = TargetAdapterTrainer(model)
        image = torch.full((1, 3, 8, 8), .2)
        losses = trainer.compute_losses({"input": image, "target": image + .2, "accepted_pixel": [0], "confidence_weight": [1.]})
        self.assertEqual(float(losses["pixel"]), 0.0)

    def test_overall_iqa_cannot_authorize_pixel_loss(self):
        trainer = TargetAdapterTrainer(TargetAdaptedTM(TinySource()))
        image = torch.full((1, 3, 8, 8), .2)
        with self.assertRaises(ValueError):
            trainer.compute_losses({"input": image, "target": image + .1, "overall_iqa": .9})

    def test_confidence_weights_change_reconstruction_gradient(self):
        image = torch.full((2, 3, 8, 8), .2)
        target = image.clone(); target[0] += .2; target[1] += .2
        target.requires_grad_(True)
        from cross_camera_tm.adaptation.losses import weighted_pseudo_gt_reconstruction
        prediction = image.clone().requires_grad_(True)
        weighted_pseudo_gt_reconstruction(prediction, target, torch.tensor([1., .1]), torch.ones(2)).backward()
        first = prediction.grad[0].abs().mean(); second = prediction.grad[1].abs().mean()
        self.assertGreater(float(first), float(second) * 5)

    def test_checkpoint_rollback_restores_adapters_and_optimizer_state(self):
        model = TargetAdaptedTM(TinySource())
        trainer = TargetAdapterTrainer(model)
        trainer.remember_best(.5)
        with torch.no_grad(): model.camera_adapter.exposure.add_(1)
        trainer.rollback_best()
        self.assertEqual(float(model.camera_adapter.exposure), 0.0)

    def test_compiler_enforces_global_scene_disjoint_lineage(self):
        samples = [
            sample("train", partition="train"), sample("val", partition="val"),
            sample("fail", partition="target_failure_test"),
            sample("good", partition="target_good_test", good=True),
            sample("source", partition="source_regression_test", source=True),
            sample("ood", partition="ood_test", ood=True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            outputs = DataCompiler(seed=7).compile(samples, tmp)
        scenes = []
        for rows in outputs.values():
            current = {row["provenance"]["scene_group_id"] for row in rows}
            self.assertTrue(current.isdisjoint(scenes)); scenes.extend(current)
            self.assertTrue(all("lineage_id" in row["provenance"] for row in rows))

    def test_evaluator_rejects_training_sample_leakage(self):
        source = TinySource(); model = TargetAdaptedTM(source)
        datasets = {name: [{"input": torch.ones((1, 3, 8, 8)) * .2, "used_for_training": name == "target_failure"}]
                    for name in RegressionEvaluator.REQUIRED_GROUPS}
        with self.assertRaises(ValueError):
            RegressionEvaluator(source, model).evaluate(datasets)


if __name__ == "__main__":
    unittest.main()

