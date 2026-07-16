import unittest

from cross_camera_tm.synthetic_canary import run_canary


class SyntheticCanaryTests(unittest.TestCase):
    def test_end_to_end_dark_midtone_canary_improves_without_source_regression(self):
        report = run_canary(seed=17, training_steps=20)
        self.assertEqual(report["failure_mining"]["issue_type"], "global_underexposure")
        self.assertTrue(report["failure_mining"]["highlight_safe"])
        self.assertEqual(report["teacher"]["selected_level"], 1)
        self.assertEqual(report["teacher"]["level2_calls"], 0)
        self.assertTrue(report["certification"]["unsafe_candidate_rejected"])
        self.assertGreater(report["evaluation"]["failure_severity_improvement"], 0)
        self.assertEqual(report["evaluation"]["source_fallback_error"], 0.0)
        self.assertTrue(report["gradients"]["camera_adapter"])
        self.assertTrue(report["gradients"]["tm_residual_adapter"])
        self.assertFalse(report["gradients"]["source_baseline"])


if __name__ == "__main__":
    unittest.main()
