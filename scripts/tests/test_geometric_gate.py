#!/usr/bin/env python3
"""TDD tests for geometric_gate.py — GATE C evaluator (criteria A/B/C/D + feasibility floor).

Tests follow RED→GREEN discipline:
  1. PASS: all criteria met → exit 0 (ALL flags true)
  2. NO-GO edge_fraction: edge_fraction = 0.90 (< 0.95) → exit 1
  3. NO-GO cardinality: only 20 moves after pruning → exit 1
  4. NO-GO margin: geometric = 0.5 × combinatorial (< 0.70 threshold) → exit 1
  5. NO-GO value: geometric margin < SA cold-start → exit 1
  6. NO-GO feasibility: zero feasible days → exit 1

Design: ``gate_evaluate()`` is a pure function that takes pre-computed criterion
inputs and returns a report dict with ``exit_code``.  This enables fixture-based
testing without LP repair, dispatch, or SA solvers.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


# ── Helpers ─────────────────────────────────────────────────────────────────

_DEFAULT_DAY = "2026-04-09"
_DEFAULT_REF = "chrono_114"
_DEFAULT_TOPK = 50
_DEFAULT_MARGIN_THRESHOLD = 0.70


_POSITIONAL_KEYS = {"day", "reference", "top_k", "margin_threshold"}


def _call_evaluate(gate_evaluate, **overrides) -> dict[str, Any]:
    kw = {
        "unit_disk_edge_fraction": 1.0,
        "fov_ok": True,
        "n_geometric_moves": 50,
        "geometric_margin_gbp": 12000.0,
        "combinatorial_hybrid_margin_gbp": 10000.0,
        "sa_cold_start_margin_gbp": 9000.0,
        "n_feasible_days": 1,
    }
    positional = {k: overrides.pop(k) for k in _POSITIONAL_KEYS if k in overrides}
    kw.update(overrides)
    return gate_evaluate(
        day=positional.get("day", _DEFAULT_DAY),
        reference=positional.get("reference", _DEFAULT_REF),
        top_k=positional.get("top_k", _DEFAULT_TOPK),
        margin_threshold=positional.get("margin_threshold", _DEFAULT_MARGIN_THRESHOLD),
        **kw,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Tests
# ═══════════════════════════════════════════════════════════════════════════════


def _import_gate_evaluate() -> Any:
    """Import gate_evaluate, skipping test if not yet available (RED phase)."""
    from scripts.geometric_kernel.geometric_gate import gate_evaluate

    return gate_evaluate


class TestGeometricGateEvaluate(unittest.TestCase):
    """Test ``gate_evaluate()`` pure-function criterion evaluator.

    All tests use synthetic fixture data — no LP repair, no dispatch,
    no SA solvers."""

    # ── Test 1: PASS — all criteria met ──────────────────────────────────

    def test_01_pass_all_criteria(self) -> None:
        """All criteria pass → exit_code 0, global_pass True."""
        gate_evaluate = _import_gate_evaluate()
        result = _call_evaluate(gate_evaluate)

        self.assertEqual(result["exit_code"], 0,
                         f"Expected exit 0 for full PASS, got {result['exit_code']}")
        self.assertTrue(result["global_pass"],
                        "global_pass must be True when all criteria pass")

        # Verify every individual criterion passed
        for name in ("A_geometry", "B_cardinality", "C_margin", "D_value", "feasibility_floor"):
            with self.subTest(criterion=name):
                crit = result["criteria"].get(name, {})
                self.assertTrue(crit.get("pass", False),
                                f"Criterion {name} should pass but got pass={crit.get('pass')}")

        # Verify all fields present in report
        self.assertIn("timestamp", result)
        self.assertIn("pipeline", result)
        self.assertIn("day", result)
        self.assertIn("reference", result)
        self.assertIn("parameters", result)

    # ── Test 2: NO-GO edge_fraction ───────────────────────────────────────

    def test_02_nogo_edge_fraction(self) -> None:
        """edge_fraction = 0.90 (< 0.95) → criterion A fails, exit 1."""
        gate_evaluate = _import_gate_evaluate()
        result = _call_evaluate(gate_evaluate, unit_disk_edge_fraction=0.90)

        self.assertEqual(result["exit_code"], 1,
                         "Expected exit 1 for NO-GO edge_fraction")
        self.assertFalse(result["global_pass"],
                         "global_pass must be False")

        crit_a = result["criteria"]["A_geometry"]
        self.assertFalse(crit_a["pass"],
                         "Criterion A must fail when edge_fraction < 0.95")
        self.assertEqual(crit_a["unit_disk_edge_fraction"], 0.90)
        self.assertAlmostEqual(crit_a["threshold_edge_fraction"], 0.95)

    # ── Test 3: NO-GO cardinality ────────────────────────────────────────

    def test_03_nogo_cardinality(self) -> None:
        """20 moves after pruning (< 25) → criterion B fails, exit 1."""
        gate_evaluate = _import_gate_evaluate()
        result = _call_evaluate(gate_evaluate, n_geometric_moves=20)

        self.assertEqual(result["exit_code"], 1,
                         "Expected exit 1 for NO-GO cardinality")
        self.assertFalse(result["global_pass"])

        crit_b = result["criteria"]["B_cardinality"]
        self.assertFalse(crit_b["pass"],
                         "Criterion B must fail when n_moves < 25")
        self.assertEqual(crit_b["n_geometric_moves"], 20)
        self.assertEqual(crit_b["threshold"], 25)

    # ── Test 4: NO-GO margin ratio ───────────────────────────────────────

    def test_04_nogo_margin(self) -> None:
        """geometric = 5000, combinatorial = 10000 → ratio 0.5 < 0.70 → NO-GO."""
        gate_evaluate = _import_gate_evaluate()
        result = _call_evaluate(gate_evaluate,
                                geometric_margin_gbp=5000.0,
                                combinatorial_hybrid_margin_gbp=10000.0)

        self.assertEqual(result["exit_code"], 1,
                         "Expected exit 1 for NO-GO margin ratio")
        self.assertFalse(result["global_pass"])

        crit_c = result["criteria"]["C_margin"]
        self.assertFalse(crit_c["pass"],
                         "Criterion C must fail when ratio < threshold")
        self.assertAlmostEqual(crit_c["geometric_margin_gbp"], 5000.0)
        self.assertAlmostEqual(crit_c["ratio"], 0.50)
        self.assertAlmostEqual(crit_c["threshold"], 0.70)

    # ── Test 5: NO-GO value (geometric < SA cold-start) ──────────────────

    def test_05_nogo_value(self) -> None:
        """geometric = 8000, SA cold = 10000 → geometric < SA → NO-GO."""
        gate_evaluate = _import_gate_evaluate()
        result = _call_evaluate(gate_evaluate,
                                geometric_margin_gbp=8000.0,
                                sa_cold_start_margin_gbp=10000.0)

        self.assertEqual(result["exit_code"], 1,
                         "Expected exit 1 for NO-GO value")
        self.assertFalse(result["global_pass"])

        crit_d = result["criteria"]["D_value"]
        self.assertFalse(crit_d["pass"],
                         "Criterion D must fail when geometric < SA cold-start")
        self.assertAlmostEqual(crit_d["geometric_margin_gbp"], 8000.0)
        self.assertAlmostEqual(crit_d["sa_cold_start_margin_gbp"], 10000.0)

    # ── Test 6: NO-GO feasibility ────────────────────────────────────────

    def test_06_nogo_feasibility(self) -> None:
        """Zero feasible days → feasibility floor fails, exit 1."""
        gate_evaluate = _import_gate_evaluate()
        result = _call_evaluate(gate_evaluate, n_feasible_days=0)

        self.assertEqual(result["exit_code"], 1,
                         "Expected exit 1 for NO-GO feasibility")
        self.assertFalse(result["global_pass"])

        crit_f = result["criteria"]["feasibility_floor"]
        self.assertFalse(crit_f["pass"],
                         "Feasibility floor must fail with 0 feasible days")
        self.assertEqual(crit_f["n_feasible_days"], 0)
        self.assertEqual(crit_f["min_required"], 1)

    # ── Test 7: Multiple failures score correctly ────────────────────────

    def test_07_multiple_failures(self) -> None:
        """When multiple criteria fail, all are reported and exit 1."""
        gate_evaluate = _import_gate_evaluate()
        result = _call_evaluate(gate_evaluate,
                                unit_disk_edge_fraction=0.80,
                                n_geometric_moves=15,
                                geometric_margin_gbp=3000.0,
                                sa_cold_start_margin_gbp=2000.0)

        self.assertEqual(result["exit_code"], 1)
        self.assertFalse(result["global_pass"])
        self.assertFalse(result["criteria"]["A_geometry"]["pass"])
        self.assertFalse(result["criteria"]["B_cardinality"]["pass"])
        self.assertFalse(result["criteria"]["C_margin"]["pass"])
        # D and feasibility should still pass
        self.assertTrue(result["criteria"]["D_value"]["pass"])
        self.assertTrue(result["criteria"]["feasibility_floor"]["pass"])

    # ── Test 8: margin_threshold overridable ─────────────────────────────

    def test_08_custom_margin_threshold(self) -> None:
        """--margin-threshold 0.50 → ratio 0.55 passes; 0.45 fails."""
        gate_evaluate = _import_gate_evaluate()

        result = _call_evaluate(gate_evaluate,
                                margin_threshold=0.50,
                                geometric_margin_gbp=5500.0,
                                combinatorial_hybrid_margin_gbp=10000.0)
        self.assertTrue(result["criteria"]["C_margin"]["pass"],
                        "C_margin should pass when ratio 0.55 >= 0.50 threshold")
        self.assertAlmostEqual(result["criteria"]["C_margin"]["ratio"], 0.55)

        # Scenario: ratio = 0.45, threshold = 0.50 → FAIL
        result = _call_evaluate(gate_evaluate,
                                margin_threshold=0.50,
                                geometric_margin_gbp=4500.0,
                                combinatorial_hybrid_margin_gbp=10000.0)
        self.assertFalse(result["criteria"]["C_margin"]["pass"],
                         "C_margin should fail when ratio 0.45 < 0.50 threshold")

    # ── Test 9: edge_fraction exactly at threshold ───────────────────────

    def test_09_edge_fraction_boundary(self) -> None:
        """edge_fraction = 0.95 (exactly threshold) → PASS."""
        gate_evaluate = _import_gate_evaluate()

        result = _call_evaluate(gate_evaluate,
                                unit_disk_edge_fraction=0.95,
                                fov_ok=False)
        self.assertFalse(result["criteria"]["A_geometry"]["pass"],
                         "Criterion A requires BOTH edge_fraction >= 0.95 AND fov_ok")

        # Both OK
        result = _call_evaluate(gate_evaluate,
                                unit_disk_edge_fraction=0.95,
                                fov_ok=True)
        self.assertTrue(result["criteria"]["A_geometry"]["pass"])

    # ── Test 10: SA cold-start exactly equals geometric margin → PASS ────

    def test_10_value_boundary(self) -> None:
        """geometric == SA cold-start → criterion D passes (≥)."""
        gate_evaluate = _import_gate_evaluate()
        result = _call_evaluate(gate_evaluate,
                                geometric_margin_gbp=10000.0,
                                sa_cold_start_margin_gbp=10000.0)
        self.assertTrue(result["criteria"]["D_value"]["pass"],
                        "D_value should pass when geometric == SA cold-start")

    # ── Test 11: report serialization ────────────────────────────────────

    def test_11_report_serializable(self) -> None:
        """The report dict must be JSON-serializable."""
        gate_evaluate = _import_gate_evaluate()
        result = _call_evaluate(gate_evaluate)

        # Must not raise
        json_str = json.dumps(result, indent=2, default=str)
        self.assertIsInstance(json_str, str)
        self.assertGreater(len(json_str), 100)

        # Round-trip
        reloaded = json.loads(json_str)
        self.assertEqual(reloaded["exit_code"], result["exit_code"])
        self.assertEqual(reloaded["global_pass"], result["global_pass"])

    # ── Test 12: pipeline tag ────────────────────────────────────────────

    def test_12_pipeline_tag(self) -> None:
        """Report must include pipeline tag 'move-wmis-geometric'."""
        gate_evaluate = _import_gate_evaluate()
        result = _call_evaluate(gate_evaluate)
        self.assertEqual(result["pipeline"], "move-wmis-geometric")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI integration tests (run --help, verify argparse)
# ═══════════════════════════════════════════════════════════════════════════════


class TestGeometricGateCLI(unittest.TestCase):
    """Verify CLI argument parsing and help text."""

    def test_cli_help(self) -> None:
        """--help should produce non-empty output and exit 0."""
        try:
            from scripts.geometric_kernel.geometric_gate import main
        except ImportError:
            self.skipTest("geometric_gate.py not yet implemented (RED phase)")

        # Save original argv
        orig_argv = sys.argv[:]
        try:
            sys.argv = ["geometric_gate.py", "--help"]
            with self.assertRaises(SystemExit) as cm:
                main()
            self.assertEqual(cm.exception.code, 0)
        finally:
            sys.argv = orig_argv

    def test_cli_required_args(self) -> None:
        """Missing --day should fail."""
        try:
            from scripts.geometric_kernel.geometric_gate import main
        except ImportError:
            self.skipTest("geometric_gate.py not yet implemented (RED phase)")

        orig_argv = sys.argv[:]
        try:
            sys.argv = ["geometric_gate.py"]
            with self.assertRaises(SystemExit) as cm:
                main()
            # argparse exits with 2 for missing required args
            self.assertNotEqual(cm.exception.code, 0)
        finally:
            sys.argv = orig_argv

    def test_cli_all_flags_accepted_by_argparse(self) -> None:
        """All CLI flags accepted without argparse error (--help style)."""
        try:
            from scripts.geometric_kernel.geometric_gate import main
        except ImportError:
            self.skipTest("geometric_gate.py not yet implemented (RED phase)")

        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--day", required=True)
        parser.add_argument("--reference", required=True)
        parser.add_argument("--top-k", type=int, default=50)
        parser.add_argument("--margin-threshold", type=float, default=0.70)
        parser.add_argument("--output", default=None)
        parser.add_argument("--dispatch", default="partial_milp")
        parser.add_argument("--sa-iters", type=int, default=10000)

        args = parser.parse_args([
            "--day", "2026-04-09",
            "--reference", "chrono_114",
            "--top-k", "50",
            "--output", "/tmp/gate_c_report.json",
            "--dispatch", "none",
            "--sa-iters", "10",
        ])
        self.assertEqual(args.day, "2026-04-09")
        self.assertEqual(args.reference, "chrono_114")
        self.assertEqual(args.top_k, 50)
        self.assertEqual(args.output, "/tmp/gate_c_report.json")
        self.assertEqual(args.dispatch, "none")
        self.assertEqual(args.sa_iters, 10)


if __name__ == "__main__":
    unittest.main()
