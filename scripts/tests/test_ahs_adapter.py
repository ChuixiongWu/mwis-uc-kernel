"""
Unit tests for ahs_adapter.py preflight functions.

Covers: estimate_task_cost, _check_gates, _check_budget, ahs_preflight, dry_run_metadata.
Verifies the budget gatekeeper logic — no AWS/network calls.
"""

import unittest

from scripts.quantum_kernel.ahs_adapter import (
    AHS_KERNEL_GATES,
    REQUIRED_GATES,
    PRIOR_SPEND_USD,
    DEFAULT_BUDGET_CAP_USD,
    ahs_preflight,
    dry_run_metadata,
    estimate_task_cost,
    _check_budget,
    _check_gates,
)


# ── helper constants ────────────────────────────────────────────────────────
CAP = DEFAULT_BUDGET_CAP_USD       # 300.0
PRIOR = PRIOR_SPEND_USD            # 78.80
FULL_GATES = {"G0": True, "G1": True, "G2": True, "G3": True, "G4": True}
FULL_AK_GATES = {"AK0": True, "AK1": True}
MINIMAL_SPEC = {"n_mod": 4, "t_window": 4}


class TestEstimateTaskCost(unittest.TestCase):
    """Cost formula: $0.30/task + $0.01/shot × n_shots."""

    def test_estimate_task_cost_default(self):
        """1 task, 100 shots → $1.30."""
        cost = estimate_task_cost(n_tasks=1, n_shots=100)
        self.assertAlmostEqual(cost, 1.30, places=2)

    def test_estimate_task_cost_200_shots(self):
        """1 task, 200 shots → $2.30."""
        cost = estimate_task_cost(n_tasks=1, n_shots=200)
        self.assertAlmostEqual(cost, 2.30, places=2)

    def test_estimate_task_cost_multi_task(self):
        """3 tasks, 50 shots → 3×0.30 + 3×50×0.01 = $2.40."""
        cost = estimate_task_cost(n_tasks=3, n_shots=50)
        self.assertAlmostEqual(cost, 2.40, places=2)


class TestCheckGates(unittest.TestCase):
    """Gate evidence validation for both default (G0-G4) and AHS-KERNEL paths."""

    # ── default REQUIRED_GATES ──────────────────────────────────────────

    def test_check_gates_all_pass(self):
        """All G0-G4=True → (True, all 'pass', 'all gates pass')."""
        ok, status, reason = _check_gates(FULL_GATES)
        self.assertTrue(ok)
        for g in REQUIRED_GATES:
            self.assertEqual(status[g], "pass")
        self.assertEqual(reason, "all gates pass")

    def test_check_gates_missing(self):
        """None evidence → (False, all 'missing', 'no evidence provided')."""
        ok, status, reason = _check_gates(None)
        self.assertFalse(ok)
        for g in REQUIRED_GATES:
            self.assertEqual(status[g], "missing")
        self.assertIn("no evidence", reason)

    def test_check_gates_empty_dict(self):
        """Empty dict → all gates missing."""
        ok, status, reason = _check_gates({})
        self.assertFalse(ok)
        for g in REQUIRED_GATES:
            self.assertEqual(status[g], "missing")
        self.assertIn("missing", reason)

    def test_check_gates_some_fail(self):
        """G2=False, others pass → (False, G2='fail', 'failed G2')."""
        evidence = dict(FULL_GATES)
        evidence["G2"] = False
        ok, status, reason = _check_gates(evidence)
        self.assertFalse(ok)
        self.assertEqual(status["G0"], "pass")
        self.assertEqual(status["G1"], "pass")
        self.assertEqual(status["G2"], "fail")
        self.assertEqual(status["G3"], "pass")
        self.assertEqual(status["G4"], "pass")
        self.assertIn("failed G2", reason)

    def test_check_gates_some_fail_multiple(self):
        """G1=False and G3=False → both reported as failed."""
        evidence = dict(FULL_GATES)
        evidence["G1"] = False
        evidence["G3"] = False
        ok, status, reason = _check_gates(evidence)
        self.assertFalse(ok)
        self.assertEqual(status["G1"], "fail")
        self.assertEqual(status["G3"], "fail")
        self.assertIn("failed G1", reason)
        self.assertIn("G3", reason)

    def test_check_gates_partial_missing(self):
        """G4 is missing (not in dict), others pass."""
        evidence = {"G0": True, "G1": True, "G2": True, "G3": True}
        ok, status, reason = _check_gates(evidence)
        self.assertFalse(ok)
        self.assertEqual(status["G4"], "missing")
        self.assertIn("missing G4", reason)

    # ── AHS_KERNEL_GATES path ───────────────────────────────────────────

    def test_check_gates_ahs_kernel_pass(self):
        """AK0+AK1=True with required_gates=AHS_KERNEL_GATES → passes."""
        ok, status, reason = _check_gates(FULL_AK_GATES, required_gates=AHS_KERNEL_GATES)
        self.assertTrue(ok)
        self.assertEqual(status["AK0"], "pass")
        self.assertEqual(status["AK1"], "pass")
        self.assertEqual(reason, "all gates pass")

    def test_check_gates_ahs_kernel_missing_one(self):
        """AK1 missing → fail."""
        ok, status, reason = _check_gates(
            {"AK0": True}, required_gates=AHS_KERNEL_GATES
        )
        self.assertFalse(ok)
        self.assertEqual(status["AK0"], "pass")
        self.assertEqual(status["AK1"], "missing")
        self.assertIn("missing AK1", reason)


class TestCheckBudget(unittest.TestCase):
    """Budget cap enforcement: remaining = cap - prior_spend."""

    def test_check_budget_ok(self):
        """$1.30 cost, $300 cap, $78.80 spent → within budget, $221.20 remaining."""
        within, remaining, reason = _check_budget(1.30, budget_cap_usd=300.0, prior_spend_usd=78.80)
        self.assertTrue(within)
        self.assertAlmostEqual(remaining, 221.20, places=2)
        self.assertIn("within budget", reason)

    def test_check_budget_tight_margin(self):
        """$290 spent, $300 cap, $11 cost → $10 remaining, cost > remaining → False."""
        within, remaining, reason = _check_budget(11.0, budget_cap_usd=300.0, prior_spend_usd=290.0)
        self.assertFalse(within)
        self.assertAlmostEqual(remaining, 10.0, places=2)
        self.assertIn("exceeds remaining", reason)

    def test_check_budget_exceeded(self):
        """$250 cost vs $221.20 remaining → False."""
        within, remaining, reason = _check_budget(250.0, budget_cap_usd=CAP, prior_spend_usd=PRIOR)
        self.assertFalse(within)
        self.assertAlmostEqual(remaining, CAP - PRIOR, places=2)
        self.assertIn("exceeds remaining", reason)

    def test_check_budget_exhausted(self):
        """$300 spent, $300 cap, $1 cost → budget exhausted (no remaining)."""
        within, remaining, reason = _check_budget(1.0, budget_cap_usd=300.0, prior_spend_usd=300.0)
        self.assertFalse(within)
        self.assertEqual(remaining, 0.0)
        self.assertIn("budget exhausted", reason)

    def test_check_budget_over_spent(self):
        """$310 spent of $300 cap → budget exhausted."""
        within, remaining, reason = _check_budget(1.0, budget_cap_usd=300.0, prior_spend_usd=310.0)
        self.assertFalse(within)
        self.assertEqual(remaining, 0.0)
        self.assertIn("budget exhausted", reason)

    def test_check_budget_exact_cost_equals_remaining(self):
        """$221.20 cost exactly matches $221.20 remaining → within budget (cost is NOT > remaining)."""
        cap = 300.0
        prior = 78.80
        cost = cap - prior  # exactly 221.20
        within, remaining, reason = _check_budget(cost, budget_cap_usd=cap, prior_spend_usd=prior)
        self.assertTrue(within)
        self.assertAlmostEqual(remaining, cap - prior, places=2)
        self.assertIn("within budget", reason)


class TestAhsPreflight(unittest.TestCase):
    """End-to-end preflight decision: gates + budget → hardware_allowed."""

    # ── blocked paths ──────────────────────────────────────────────────
    def test_ahs_preflight_blocked_no_evidence(self):
        """No gate_evidence → hardware_allowed=False."""
        result = ahs_preflight(MINIMAL_SPEC)
        self.assertFalse(result["hardware_allowed"])
        self.assertIn("no evidence", result["reason"])

    def test_ahs_preflight_blocked_budget_exceeded(self):
        """All gates pass but cost > remaining → hardware_allowed=False."""
        result = ahs_preflight(
            MINIMAL_SPEC,
            gate_evidence=FULL_GATES,
            budget_cap_usd=80.0,   # remaining = 80 - 78.80 = 1.20
            n_shots=100,           # cost = 1.30 > 1.20
        )
        self.assertFalse(result["hardware_allowed"])
        self.assertIn("exceeds remaining", result["reason"])

    # ── allowed paths ──────────────────────────────────────────────────
    def test_ahs_preflight_allowed(self):
        """All gates pass + budget ok → hardware_allowed=True."""
        result = ahs_preflight(MINIMAL_SPEC, gate_evidence=FULL_GATES)
        self.assertTrue(result["hardware_allowed"])
        self.assertIn("approved", result["reason"])
        self.assertAlmostEqual(result["estimated_cost_usd"], 1.30, places=2)
        self.assertAlmostEqual(result["budget_remaining_usd"], CAP - PRIOR, places=2)
        self.assertEqual(result["gate_path"], "default")

    # ── AHS kernel gate_path ───────────────────────────────────────────
    def test_ahs_preflight_ahs_kernel_path_allowed(self):
        """gate_path='ahs_kernel', AK0+AK1=True → hardware_allowed=True."""
        result = ahs_preflight(
            MINIMAL_SPEC,
            gate_evidence=FULL_AK_GATES,
            gate_path="ahs_kernel",
        )
        self.assertTrue(result["hardware_allowed"])
        self.assertIn("approved", result["reason"])
        self.assertEqual(result["gate_path"], "ahs_kernel")
        # Verify gates_status uses AK0/AK1 keys, not G0-G4
        self.assertIn("AK0", result["gates_status"])
        self.assertIn("AK1", result["gates_status"])
        self.assertNotIn("G0", result["gates_status"])

    def test_ahs_preflight_ahs_kernel_path_blocked(self):
        """gate_path='ahs_kernel', AK0=True but AK1 missing → hardware_allowed=False."""
        result = ahs_preflight(
            MINIMAL_SPEC,
            gate_evidence={"AK0": True},
            gate_path="ahs_kernel",
        )
        self.assertFalse(result["hardware_allowed"])
        self.assertIn("missing AK1", result["reason"])

    # ── result structure ───────────────────────────────────────────────
    def test_ahs_preflight_result_keys(self):
        """Return dict has all expected keys."""
        expected_keys = {
            "hardware_allowed", "reason", "estimated_cost_usd",
            "budget_cap_usd", "budget_remaining_usd", "gates_status",
            "n_shots", "prior_spend_usd", "gate_path", "timestamp",
        }
        result = ahs_preflight(MINIMAL_SPEC, gate_evidence=FULL_GATES)
        self.assertEqual(set(result.keys()), expected_keys)

    def test_ahs_preflight_custom_params(self):
        """n_shots=200, different budget params propagate correctly."""
        result = ahs_preflight(
            MINIMAL_SPEC,
            gate_evidence=FULL_GATES,
            budget_cap_usd=200.0,
            n_shots=200,
            prior_spend_usd=50.0,
        )
        self.assertTrue(result["hardware_allowed"])
        self.assertAlmostEqual(result["estimated_cost_usd"], 2.30, places=2)
        self.assertEqual(result["budget_cap_usd"], 200.0)
        self.assertEqual(result["prior_spend_usd"], 50.0)
        self.assertEqual(result["n_shots"], 200)
        self.assertAlmostEqual(result["budget_remaining_usd"], 150.0, places=2)


class TestDryRunMetadata(unittest.TestCase):
    """Informational dry-run metadata — no credentials required."""

    def test_dry_run_metadata_structure(self):
        """Return dict has expected keys."""
        expected_keys = {
            "device", "n_atoms", "n_shots", "estimated_cost_usd",
            "schedule_params", "expected_valid_rate",
            "hardware_feasible_note", "requires_aws_credentials",
            "dry_run", "timestamp",
        }
        result = dry_run_metadata(MINIMAL_SPEC)
        self.assertEqual(set(result.keys()), expected_keys)
        self.assertTrue(result["requires_aws_credentials"])
        self.assertTrue(result["dry_run"])

    def test_dry_run_metadata_n_mod_t_window(self):
        """Atom count from n_mod * t_window."""
        result = dry_run_metadata({"n_mod": 6, "t_window": 5})
        self.assertEqual(result["n_atoms"], 30)

    def test_dry_run_metadata_nodes(self):
        """Atom count from len(nodes)."""
        spec = {"nodes": [{"x": 0, "y": 0}] * 15}
        result = dry_run_metadata(spec)
        self.assertEqual(result["n_atoms"], 15)

    def test_dry_run_metadata_no_atoms(self):
        """Neither nodes nor n_mod/t_window → n_atoms=0, valid_rate=0."""
        result = dry_run_metadata({})
        self.assertEqual(result["n_atoms"], 0)
        self.assertEqual(result["expected_valid_rate"], 0.0)

    def test_dry_run_metadata_valid_rate_decay(self):
        """Valid rate = 0.98^n_atoms."""
        result = dry_run_metadata({"n_mod": 1, "t_window": 1})
        self.assertAlmostEqual(result["expected_valid_rate"], 0.98, places=4)

        result40 = dry_run_metadata({"n_mod": 40, "t_window": 1})
        self.assertAlmostEqual(result40["expected_valid_rate"], 0.98 ** 40, places=4)

    def test_dry_run_metadata_schedule_params(self):
        """Custom schedule params propagate."""
        result = dry_run_metadata(
            MINIMAL_SPEC,
            n_shots=200,
            evolution_time_us=5.0,
            omega_max=1e7,
            det_start=-8e7,
            det_end=8e7,
            delta_local_peak=-7e7,
        )
        self.assertEqual(result["n_shots"], 200)
        sp = result["schedule_params"]
        self.assertEqual(sp["evolution_time_us"], 5.0)
        self.assertEqual(sp["omega_max_rad_s"], 1e7)
        self.assertEqual(sp["det_start_rad_s"], -8e7)
        self.assertEqual(sp["det_end_rad_s"], 8e7)
        self.assertEqual(sp["delta_local_peak_rad_s"], -7e7)

    def test_dry_run_metadata_cost(self):
        """Estimated cost matches estimate_task_cost."""
        result = dry_run_metadata(MINIMAL_SPEC, n_shots=100)
        self.assertAlmostEqual(result["estimated_cost_usd"], 1.30, places=2)

        result200 = dry_run_metadata(MINIMAL_SPEC, n_shots=200)
        self.assertAlmostEqual(result200["estimated_cost_usd"], 2.30, places=2)


if __name__ == "__main__":
    unittest.main()
