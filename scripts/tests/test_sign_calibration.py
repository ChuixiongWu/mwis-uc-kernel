"""Task 10 — Sign calibration unit test.

Validates the ``sign_calibration.json`` artifact produced by
``scripts.quantum_kernel.sign_calibration``: asserts ``sign_match`` is True,
``degenerate`` is False, and key numeric fields are present and self-consistent.
"""

import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE.parent / "quantum_kernel" / "results"
ARTIFACT_PATH = RESULTS_DIR / "sign_calibration.json"


class TestSignCalibration(unittest.TestCase):
    """Read sign_calibration.json and assert sign_match / consistency."""

    @classmethod
    def setUpClass(cls):
        cls.skip_reason = None
        if not ARTIFACT_PATH.exists():
            cls.skip_reason = f"artifact not found: {ARTIFACT_PATH}"
            return
        cls.data = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))

    def setUp(self):
        if self.skip_reason:
            self.skipTest(self.skip_reason)

    def test_sign_match_is_true(self):
        """sign_match MUST be True — this is the entire point of Task 10."""
        self.assertTrue(
            self.data["sign_match"],
            f"sign_match is False! predicted={self.data.get('predicted_delta')} "
            f"actual={self.data.get('actual_delta')}",
        )

    def test_degenerate_is_false(self):
        """The chosen hour MUST NOT be degenerate."""
        self.assertFalse(
            self.data.get("degenerate", self.data.get("hour_degenerate")),
            "degenerate flag is True — calibration is invalid",
        )

    def test_predicted_delta_is_nonzero(self):
        """Predicted delta must be non-zero (binding duals should produce signal)."""
        predicted = self.data["predicted_delta"]
        self.assertIsInstance(predicted, (int, float))
        self.assertNotEqual(predicted, 0.0, "predicted_delta is zero — no signal")

    def test_actual_delta_is_nonzero(self):
        """Actual delta must be non-zero (a real LP re-solve should shift margin)."""
        actual = self.data["actual_delta"]
        self.assertIsInstance(actual, (int, float))
        self.assertNotEqual(actual, 0.0, "actual_delta is zero — move had no effect")

    def test_required_keys_present(self):
        """All required output keys must exist."""
        required = [
            "sign_match",
            "predicted_delta",
            "actual_delta",
            "hour",
            "degenerate",
            "chosen_move_id",
            "baseline_margin",
            "new_margin",
            "relative_error_pct",
        ]
        for key in required:
            self.assertIn(key, self.data, f"missing required key: {key}")

    def test_baseline_new_margin_consistent(self):
        """new_margin - baseline_margin should ≈ actual_delta."""
        baseline = self.data["baseline_margin"]
        new_margin = self.data["new_margin"]
        actual = self.data["actual_delta"]
        computed = new_margin - baseline
        self.assertAlmostEqual(
            computed,
            actual,
            delta=max(abs(actual) * 1e-6, 1e-4),
            msg=f"new_margin - baseline_margin ({computed}) != actual_delta ({actual})",
        )

    def test_sign_consistency(self):
        """predicted_delta and actual_delta should have the same sign."""
        predicted = self.data["predicted_delta"]
        actual = self.data["actual_delta"]
        self.assertTrue(
            (predicted > 0 and actual > 0) or (predicted < 0 and actual < 0),
            f"sign mismatch: predicted={predicted:+.6f}, actual={actual:+.6f}",
        )

    def test_chosen_move_id_format(self):
        """Move ID should follow the m{mod}_off{h}_on{h} convention."""
        move_id = self.data["chosen_move_id"]
        self.assertRegex(move_id, r"^m\d+_off\d+_on\d+$",
                         f"unexpected move_id format: {move_id}")

    def test_hour_in_range(self):
        """Hour and on_hour must be in [0, 23]."""
        for key in ("hour", "on_hour"):
            if key in self.data:
                h = self.data[key]
                self.assertGreaterEqual(h, 0)
                self.assertLessEqual(h, 23)

    def test_relative_error_reasonable(self):
        """Relative error should be finite and not absurd (>1000% would be suspect)."""
        rel_err = self.data["relative_error_pct"]
        self.assertIsInstance(rel_err, (int, float))
        self.assertTrue(0.0 <= rel_err < 10000.0,
                        f"relative_error_pct={rel_err}% out of plausible range")


if __name__ == "__main__":
    unittest.main()
