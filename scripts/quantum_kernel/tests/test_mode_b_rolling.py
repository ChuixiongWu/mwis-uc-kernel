#!/usr/bin/env python3
"""Tests for Mode B rolling horizon module (mode_b_rolling.py).

Covers:
  - Unit: H₂ balance formula, _compute_daily_h2, _extract_dispatch_sample, budgets
  - Integration: 2-day state propagation, infeasible day handling, 30-day terminal doc
  - Integration tests mock lp_repair for fast execution
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

# ── Path bootstrapping ──────────────────────────────────────────────────────
THIS_DIR = Path(__file__).resolve().parent
KERNEL_DIR = THIS_DIR.parent
OUR_WORK = KERNEL_DIR.parent
ROOT = OUR_WORK.parent

for _p in (KERNEL_DIR, OUR_WORK, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PACKAGE = ROOT / "q100_green_h2_commitment_v1"
SRC = PACKAGE / "src"
for _p in (ROOT, OUR_WORK, SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ── Module under test ───────────────────────────────────────────────────────
from scripts.quantum_kernel.mode_b_rolling import (  # noqa: E402
    _compute_daily_h2,
    _extract_dispatch_sample,
    _build_day_budgets,
    run_mode_b,
)
from quantum_energy.rolling_utils import load_pi  # noqa: E402

# ── Real pi for shape matching ──────────────────────────────────────────────
_REAL_PI = load_pi("q192")
_N_SCENARIOS = len(_REAL_PI)


# ══════════════════════════════════════════════════════════════════════════════
# Synthetic LP-result builder
# ══════════════════════════════════════════════════════════════════════════════

def _make_lp_result(
    *,
    produced: float = 5000.0,
    sold: float = 4500.0,
    terminal_tank: float = 3000.0,
    terminal_battery: float = 10.0,
    margin: float = 5000.0,
    n_scenarios: int = _N_SCENARIOS,
) -> dict:
    """Build a synthetic lp_repair result matching the real dispatch shape.

    Dispatch arrays use *n_scenarios* columns to match the real pi vector
    from ``load_pi("q192")``, avoiding shape-mismatch errors in
    ``terminal_from_repair``.
    """
    return {
        "status": "optimal",
        "summary": {
            "h2_produced_kg_expected": produced,
            "h2_sold_total_kg_expected": sold,
            "h2_consumed_by_fc_kg_expected": 0.0,
        },
        "dispatch": {
            "m_h2_t_s": np.full((24, n_scenarios), float(terminal_tank)),
            "e_bess_t_s": np.full((24, n_scenarios), float(terminal_battery)),
        },
        "objective_repaired": {
            "dispatch_gross_margin_gbp": margin,
        },
    }


def _make_balanced_lp(
    *,
    initial_tank: float,
    produced: float,
    sold: float,
    battery: float = 10.0,
    margin: float = 5000.0,
) -> dict:
    """Build a self-consistent LP result: terminal = initial + produced − sold."""
    terminal = initial_tank + produced - sold
    return _make_lp_result(
        produced=produced,
        sold=sold,
        terminal_tank=terminal,
        terminal_battery=battery,
        margin=margin,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Unit Tests
# ══════════════════════════════════════════════════════════════════════════════


class TestH2BalanceHelpers(unittest.TestCase):
    """Unit tests for H₂ balance computation helpers."""

    def test_compute_daily_h2_basic(self):
        """_compute_daily_h2 extracts all fields from a self-consistent LP result."""
        initial_tank = 2500.0
        lp = _make_balanced_lp(
            initial_tank=initial_tank, produced=5200.0, sold=4500.0,
            battery=8.5, margin=6200.0,
        )
        info = _compute_daily_h2(lp, _REAL_PI, initial_tank)

        self.assertEqual(info["produced_kg"], 5200.0)
        self.assertEqual(info["sold_kg"], 4500.0)
        # terminal = 2500 + 5200 − 4500 = 3200
        self.assertAlmostEqual(info["terminal_tank_kg"], 3200.0, places=4)
        self.assertAlmostEqual(info["terminal_battery_mwh"], 8.5, places=4)
        self.assertEqual(info["dispatch_margin_gbp"], 6200.0)
        self.assertEqual(info["delivery_deficit_kg"], 0.0)
        self.assertAlmostEqual(info["local_h2_residual_kg"], 0.0, places=8)
        self.assertTrue(info["local_h2_ok"])

    def test_compute_daily_h2_deficit(self):
        """_compute_daily_h2 flags delivery deficit when sold < target."""
        initial_tank = 2500.0
        lp = _make_balanced_lp(initial_tank=initial_tank, produced=3000.0, sold=3500.0)
        info = _compute_daily_h2(lp, _REAL_PI, initial_tank)
        self.assertAlmostEqual(info["delivery_deficit_kg"], 1000.0, places=4)
        self.assertAlmostEqual(info["local_h2_residual_kg"], 0.0, places=8)

    def test_compute_daily_h2_conservation(self):
        """_compute_daily_h2 local residual flags mass imbalance."""
        initial_tank = 2500.0
        # Deliberately unbalanced: 2500 + 4000 − 3000 − 3000 = 500
        lp = _make_lp_result(produced=4000.0, sold=3000.0, terminal_tank=3000.0)
        info = _compute_daily_h2(lp, _REAL_PI, initial_tank)
        self.assertAlmostEqual(info["local_h2_residual_kg"], 500.0, places=4)
        self.assertFalse(info["local_h2_ok"])

    def test_compute_daily_h2_no_dispatch_data(self):
        """_compute_daily_h2 falls back when dispatch data is missing."""
        lp = {
            "status": "optimal",
            "summary": {
                "h2_produced_kg_expected": 5000.0,
                "h2_sold_total_kg_expected": 4500.0,
            },
            "objective_repaired": {"dispatch_gross_margin_gbp": 6000.0},
        }
        info = _compute_daily_h2(lp, _REAL_PI, 2500.0)
        self.assertEqual(info["terminal_tank_kg"], 2500.0)
        self.assertTrue(np.isnan(info["terminal_battery_mwh"]))

    def test_h2_balance_formula_cumulative(self):
        """Cumulative H₂ balance: Σprod − Σsold + initial − final ≤ 1e-4."""
        residual = 15000.0 - 13500.0 + 2500.0 - 4000.0
        self.assertAlmostEqual(residual, 0.0, places=8)
        self.assertLessEqual(abs(residual), 1e-4)


class TestDispatchSampleExtraction(unittest.TestCase):
    """Unit tests for _extract_dispatch_sample."""

    def test_extract_with_dispatch_sample(self):
        ref = {"u_EL_0_0": 1}
        dispatched = {"u_EL_0_0": 0, "u_EL_1_5": 1}
        result = _extract_dispatch_sample({"dispatch": {"sample": dispatched}}, ref)
        self.assertIs(result, dispatched)

    def test_extract_fallback_to_ref(self):
        ref = {"u_EL_0_0": 1}
        self.assertIs(_extract_dispatch_sample({"dispatch": None}, ref), ref)
        self.assertIs(_extract_dispatch_sample({}, ref), ref)


class TestBudgetBuilder(unittest.TestCase):
    def test_budgets_structure(self):
        budgets = _build_day_budgets([50.0] * 24, 2500.0, 4500.0, 5000.0)
        for k in ("prices", "contract_kg", "tank_initial_kg",
                  "tank_floor_kg", "tank_ceiling_kg"):
            self.assertIn(k, budgets)
        self.assertEqual(budgets["tank_initial_kg"], 2500.0)
        self.assertEqual(budgets["tank_floor_kg"], 0.0)
        self.assertEqual(budgets["tank_ceiling_kg"], 5000.0)


# ══════════════════════════════════════════════════════════════════════════════
# Integration Tests (mocked lp_repair)
# ══════════════════════════════════════════════════════════════════════════════


class TestRunModeBIntegration(unittest.TestCase):
    """Integration tests for run_mode_b — lp_repair is mocked for speed."""

    # Pre-built self-consistent mock results
    LP_DAY1 = _make_balanced_lp(
        initial_tank=2500.0, produced=5200.0, sold=4500.0,
        battery=8.0, margin=6000.0,
    )  # terminal = 2500+5200−4500 = 3200

    LP_DAY2 = _make_balanced_lp(
        initial_tank=3200.0, produced=5100.0, sold=4500.0,
        battery=7.0, margin=5800.0,
    )  # terminal = 3200+5100−4500 = 3800

    def test_two_day_state_propagation(self):
        """2 days: state propagates correctly, H₂ balance holds."""
        with patch(
            "scripts.quantum_kernel.mode_b_rolling.lp_repair",
            side_effect=[self.LP_DAY1, self.LP_DAY2],
        ):
            result = run_mode_b(
                ["2026-04-01", "2026-04-02"],
                ref="chrono_80", scoring="unified", dispatch="none",
                top_k=3, sa_iters=50, tsp_enabled=False, verbose=False,
            )

        self.assertEqual(result["total_days"], 2)
        self.assertEqual(len(result["feasible_days"]), 2,
                         f"Flagged: {result['flagged_days']}")
        self.assertEqual(len(result["flagged_days"]), 0)
        self.assertEqual(result["dispatch_rate_pct"], 100.0)

        d1, d2 = result["per_day_results"]
        self.assertAlmostEqual(d1["terminal_tank_kg"], 3200.0, places=1)
        self.assertAlmostEqual(d1["produced_kg"], 5200.0, places=1)
        self.assertAlmostEqual(d2["terminal_tank_kg"], 3800.0, places=1)
        self.assertAlmostEqual(d2["produced_kg"], 5100.0, places=1)

        # H₂ balance: Σprod=10300, Σsold=9000, initial=2500, terminal=3800 → 0
        self.assertEqual(result["h2_balance_status"], "ok")
        self.assertAlmostEqual(result["h2_balance_residual"], 0.0, places=6)
        self.assertLessEqual(abs(result["h2_balance_residual"]), 1e-4)
        self.assertAlmostEqual(result["cumulative_produced_kg"], 10300.0, places=1)
        self.assertAlmostEqual(result["cumulative_sold_kg"], 9000.0, places=1)
        self.assertAlmostEqual(result["final_dayN_tank_kg"], 3800.0, places=1)

    def test_infeasible_day_handling(self):
        """Day 2 lp_repair raises → flagged; day 1 counts; no crash."""
        day1_lp = _make_balanced_lp(
            initial_tank=2500.0, produced=5000.0, sold=4500.0,
            battery=9.0, margin=5500.0,
        )  # terminal = 3000

        with patch(
            "scripts.quantum_kernel.mode_b_rolling.lp_repair",
            side_effect=[day1_lp, RuntimeError("Simulated LP infeasibility on day 2")],
        ):
            result = run_mode_b(
                ["2026-04-01", "2026-04-02"],
                ref="chrono_80", scoring="unified", dispatch="none",
                top_k=3, sa_iters=50, tsp_enabled=False, verbose=False,
            )

        self.assertEqual(result["total_days"], 2)
        self.assertEqual(len(result["feasible_days"]), 1,
                         f"Feasible days: {result['feasible_days']}")
        self.assertIn(1, result["feasible_days"])
        self.assertEqual(len(result["flagged_days"]), 1)
        self.assertEqual(result["flagged_days"][0]["day"], 2)
        self.assertIn("Simulated LP infeasibility",
                      result["flagged_days"][0]["error"])
        self.assertEqual(len(result["per_day_results"]), 1)

        # H₂ balance from day 1 only: Σprod=5000, Σsold=4500, init=2500, term=3000 → 0
        self.assertEqual(result["h2_balance_status"], "ok")
        self.assertAlmostEqual(result["h2_balance_residual"], 0.0, places=6)
        self.assertAlmostEqual(result["cumulative_produced_kg"], 5000.0, places=1)

    def test_empty_days_returns_clean(self):
        """Empty days list → valid zeros dict."""
        result = run_mode_b([], verbose=False)
        self.assertEqual(result["total_days"], 0)
        self.assertEqual(result["feasible_days"], [])
        self.assertEqual(result["flagged_days"], [])
        self.assertEqual(result["cumulative_margin_gbp"], 0.0)
        self.assertEqual(result["h2_balance_residual"], 0.0)
        self.assertEqual(result["h2_balance_status"], "ok")

    def test_single_day_with_mock(self):
        """Single day with mock LP → correct metrics, H₂ balance, deficit."""
        lp = _make_balanced_lp(
            initial_tank=2500.0, produced=4800.0, sold=4200.0,
            battery=8.2, margin=5200.0,
        )  # terminal = 2500+4800−4200 = 3100

        with patch(
            "scripts.quantum_kernel.mode_b_rolling.lp_repair",
            return_value=lp,
        ):
            result = run_mode_b(
                ["2026-04-01"],
                ref="chrono_80", scoring="unified", dispatch="none",
                top_k=3, sa_iters=50, tsp_enabled=False, verbose=False,
            )

        self.assertEqual(result["total_days"], 1)
        self.assertEqual(len(result["feasible_days"]), 1)

        d = result["per_day_results"][0]
        self.assertAlmostEqual(d["produced_kg"], 4800.0, places=1)
        self.assertAlmostEqual(d["sold_kg"], 4200.0, places=1)
        self.assertAlmostEqual(d["terminal_tank_kg"], 3100.0, places=1)
        self.assertAlmostEqual(d["dispatch_margin_gbp"], 5200.0, places=1)
        self.assertAlmostEqual(d["delivery_deficit_kg"], 300.0, places=1)

        self.assertEqual(result["h2_balance_status"], "ok")
        self.assertAlmostEqual(result["h2_balance_residual"], 0.0, places=6)

    def test_result_has_all_documented_keys(self):
        """Return dict has all keys listed in the function docstring."""
        with patch(
            "scripts.quantum_kernel.mode_b_rolling.lp_repair",
            return_value=self.LP_DAY1,
        ):
            result = run_mode_b(
                ["2026-04-01"],
                ref="chrono_80", scoring="unified", dispatch="none",
                top_k=3, sa_iters=50, tsp_enabled=False, verbose=False,
            )

        required = (
            "feasible_days", "flagged_days", "per_day_results",
            "cumulative_margin_gbp", "h2_balance_residual", "h2_balance_status",
            "cumulative_produced_kg", "cumulative_sold_kg",
            "initial_day1_tank_kg", "final_dayN_tank_kg",
            "dispatch_rate_pct", "total_days",
            "terminal_state_day30", "runtime_total_s",
        )
        for key in required:
            self.assertIn(key, result, f"Missing key '{key}'")

    def test_terminal_state_day30_documented(self):
        """30-day run → terminal_state_day30 populated with 'no cyclic constraint'."""
        mock_30 = [
            _make_balanced_lp(
                initial_tank=2500.0 + i * 50.0,
                produced=5000.0, sold=4500.0,
                battery=10.0 - i * 0.1, margin=5000.0,
            )
            for i in range(30)
        ]

        with patch(
            "scripts.quantum_kernel.mode_b_rolling.lp_repair",
            side_effect=mock_30,
        ):
            result = run_mode_b(
                [f"2026-04-{d:02d}" for d in range(1, 31)],
                ref="chrono_80", scoring="unified", dispatch="none",
                top_k=3, sa_iters=50, tsp_enabled=False, verbose=False,
            )

        self.assertEqual(result["total_days"], 30)
        self.assertEqual(len(result["feasible_days"]), 30,
                         f"Flagged days: {result['flagged_days']}")

        self.assertIsNotNone(result["terminal_state_day30"])
        ts = result["terminal_state_day30"]
        self.assertIn("tank_kg", ts)
        self.assertIn("battery_mwh", ts)
        self.assertIn("note", ts)
        self.assertIn("no cyclic constraint", ts["note"])
        self.assertIn("free", ts["note"])

    def test_terminal_state_none_for_short_run(self):
        """terminal_state_day30 is None when < 30 days."""
        with patch(
            "scripts.quantum_kernel.mode_b_rolling.lp_repair",
            return_value=self.LP_DAY1,
        ):
            result = run_mode_b(
                ["2026-04-01", "2026-04-02"],
                ref="chrono_80", scoring="unified", dispatch="none",
                top_k=3, sa_iters=50, tsp_enabled=False, verbose=False,
            )
        self.assertIsNone(result["terminal_state_day30"])


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    unittest.main()
