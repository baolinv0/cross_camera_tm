import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from cross_camera_tm.cli import build_targets, evaluate_adapter, mine_failures, profile_domain, train_adapter


ROOT = Path(__file__).resolve().parents[1]


class CrossCameraCLISurfaceTests(unittest.TestCase):
    def test_all_cli_modules_expose_deterministic_dry_run(self):
        modules = {
            "profile_domain": (profile_domain.main, ["--source-config", "configs/source_s24.json", "--target-config", "configs/target_iphone.json"]),
            "mine_failures": (mine_failures.main, ["--config", "configs/failure_mining.json"]),
            "build_targets": (build_targets.main, ["--config", "configs/teacher_generation.json", "--levels", "1", "2"]),
            "train_adapter": (train_adapter.main, ["--config", "configs/train_iphone_adapter.json"]),
            "evaluate_adapter": (evaluate_adapter.main, ["--config", "configs/evaluate_adapter.json", "--checkpoint", "missing.pt"]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, (main, args) in modules.items():
                output = Path(tmp) / name
                result = main([*args, "--output", str(output), "--dry-run", "--seed", "19"])
                self.assertEqual(result, 0, msg=name)
                log = json.loads((output / "run_log.json").read_text())
                self.assertEqual(log["seed"], 19)
                self.assertTrue(log["dry_run"])
                self.assertEqual(log["status"], "dry_run")

    def test_non_dry_run_reports_missing_input_instead_of_skipping(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "missing.json"
            output = Path(tmp) / "out"
            stderr = StringIO()
            with redirect_stderr(stderr):
                result = mine_failures.main(["--config", str(config), "--output", str(output)])
            self.assertNotEqual(result, 0)
            self.assertIn("missing", stderr.getvalue().lower())


if __name__ == "__main__":
    unittest.main()
