import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class CrossCameraDeliveryTests(unittest.TestCase):
    def test_required_configs_are_valid_json_and_production_safe(self):
        names = [
            "source_s24.json",
            "target_iphone.json",
            "failure_mining.json",
            "teacher_generation.json",
            "train_iphone_adapter.json",
            "evaluate_adapter.json",
        ]
        for name in names:
            payload = json.loads((ROOT / "configs" / name).read_text())
            self.assertEqual(payload["schema_version"], 1)
            self.assertIn("mode", payload)
        for name in ("teacher_generation.json", "train_iphone_adapter.json", "evaluate_adapter.json"):
            payload = json.loads((ROOT / "configs" / name).read_text())
            self.assertFalse(payload["allow_synthetic_fallback"])
            self.assertTrue(payload["source"]["require_checkpoint"])

    def test_docs_state_unverified_real_camera_evidence(self):
        design = (ROOT / "docs" / "cross_camera_tm_design.md").read_text()
        protocol = (ROOT / "docs" / "cross_camera_tm_experiment_protocol.md").read_text()
        self.assertIn("Lowest Sufficient Teacher", design)
        self.assertIn("诊断", design)
        self.assertIn("真实 S24", protocol)
        self.assertIn("未验证", protocol)
        self.assertIn("scene_group_id", protocol)


if __name__ == "__main__":
    unittest.main()
