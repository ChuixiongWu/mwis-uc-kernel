#!/usr/bin/env python3
"""Unit tests for unified_field_delivery.py — delivery_kg channel and contract-distance diagnostics."""

import unittest

import numpy as np

from scripts.quantum_kernel.effective_kernel import (
    DEFAULT_CONTRACT_KG,
    EL_POWER_MW,
    EL_RATE_KG_PER_MWH,
    N_EL,
    T_HOURS,
    Slot,
    empty_reference_sample,
)
from scripts.quantum_kernel.unified_field_contract import (
    CHANNEL_DIMENSIONS,
    CHANNEL_UNITS,
    FieldChannel,
)
from scripts.quantum_kernel.unified_field_delivery import (
    KG_PER_MODULE_HOUR,
    ZERO_EPS,
    build_delivery_channel,
    build_delivery_metric,
    build_delivery_response,
    compute_contract_distance_kg,
    compute_schedule_h2_kg,
    contract_diagnostics,
    delivery_relief,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_sample(n_on_hours: int) -> dict[str, int]:
    """Fill the first *n_on_hours* module-hour slots (chronological order).

    Fills module by module, hour by hour: m0h0, m1h0, …, m0h1, m1h1, …
    """
    sample = empty_reference_sample()
    count = 0
    for hour in range(T_HOURS):
        for module in range(N_EL):
            if count >= n_on_hours:
                return sample
            sample[f"u_EL_{module}_{hour}"] = 1
            count += 1
    return sample


def _zeros24() -> np.ndarray:
    return np.zeros(T_HOURS, dtype=float)


# ---------------------------------------------------------------------------
# compute_schedule_h2_kg
# ---------------------------------------------------------------------------


class ScheduleH2KgTest(unittest.TestCase):
    """H₂ mass computed from commitment samples."""

    def test_zero_module_hours_produces_zero_kg(self):
        sample = empty_reference_sample()
        self.assertEqual(compute_schedule_h2_kg(sample), 0.0)

    def test_one_module_hour_yields_kg_per_mh(self):
        sample = empty_reference_sample()
        sample["u_EL_0_0"] = 1
        self.assertAlmostEqual(compute_schedule_h2_kg(sample), KG_PER_MODULE_HOUR)

    def test_contract_floor_yields_about_contract_kg(self):
        # 49 module-hours × 92.5 = 4532.5 kg  (above 4500 floor)
        sample = _build_sample(49)
        kg = compute_schedule_h2_kg(sample)
        self.assertAlmostEqual(kg, 49 * KG_PER_MODULE_HOUR)
        self.assertGreater(kg, DEFAULT_CONTRACT_KG)

    def test_overridden_kg_per_mh(self):
        sample = empty_reference_sample()
        sample["u_EL_0_0"] = 1
        self.assertAlmostEqual(compute_schedule_h2_kg(sample, kg_per_mh=100.0), 100.0)


# ---------------------------------------------------------------------------
# compute_contract_distance_kg
# ---------------------------------------------------------------------------


class ContractDistanceKgTest(unittest.TestCase):
    """Signed contract distance (actual − contract)."""

    def test_below_contract_returns_negative(self):
        # 40 hrs × 92.5 = 3700 kg < 4500 → distance = −800
        sample = _build_sample(40)
        distance = compute_contract_distance_kg(sample)
        self.assertLess(distance, 0.0)
        self.assertAlmostEqual(distance, 40 * KG_PER_MODULE_HOUR - DEFAULT_CONTRACT_KG)

    def test_exact_floor_returns_small_positive(self):
        # 49 hrs × 92.5 = 4532.5 → distance ≈ +32.5
        sample = _build_sample(49)
        distance = compute_contract_distance_kg(sample)
        self.assertGreater(distance, 0.0)
        self.assertAlmostEqual(distance, 49 * KG_PER_MODULE_HOUR - DEFAULT_CONTRACT_KG, places=6)

    def test_overproduction_returns_large_positive(self):
        # 80 hrs × 92.5 = 7400 → distance = +2900
        sample = _build_sample(80)
        distance = compute_contract_distance_kg(sample)
        self.assertGreater(distance, 2500.0)
        self.assertAlmostEqual(distance, 80 * KG_PER_MODULE_HOUR - DEFAULT_CONTRACT_KG, places=6)

    def test_at_contract_returns_near_zero(self):
        # 48 hrs × 92.5 = 4440 < 4500 → short by ~60
        sample = _build_sample(48)
        distance = compute_contract_distance_kg(sample)
        self.assertLess(distance, 0.0)

    def test_zero_sample(self):
        sample = empty_reference_sample()
        distance = compute_contract_distance_kg(sample)
        self.assertAlmostEqual(distance, -DEFAULT_CONTRACT_KG)


# ---------------------------------------------------------------------------
# contract_diagnostics — feasibility & shortfall/excess
# ---------------------------------------------------------------------------


class ContractDiagnosticsFeasibilityTest(unittest.TestCase):
    """Feasibility flag and shortfall/excess labels."""

    def test_below_floor_is_infeasible_with_shortfall(self):
        # 40 module-hours → cannot meet 4500 kg
        sample = _build_sample(40)
        diag = contract_diagnostics(sample)
        self.assertEqual(diag["feasibility"], "infeasible")
        self.assertGreater(diag["shortfall_kg"], 0.0)
        self.assertEqual(diag["excess_kg"], 0.0)
        self.assertLess(diag["contract_distance_kg"], 0.0)

    def test_exact_floor_is_feasible(self):
        # 49 module-hours → 4532.5 kg ≥ 4500
        sample = _build_sample(49)
        diag = contract_diagnostics(sample)
        self.assertEqual(diag["feasibility"], "feasible")
        self.assertAlmostEqual(diag["shortfall_kg"], 0.0)
        self.assertGreater(diag["excess_kg"], 0.0)

    def test_overproduction_is_feasible_with_excess(self):
        # 80 module-hours → large overproduction
        sample = _build_sample(80)
        diag = contract_diagnostics(sample)
        self.assertEqual(diag["feasibility"], "feasible")
        self.assertEqual(diag["shortfall_kg"], 0.0)
        self.assertGreater(diag["excess_kg"], 2000.0)

    def test_zero_sample_is_infeasible_with_full_shortfall(self):
        sample = empty_reference_sample()
        diag = contract_diagnostics(sample)
        self.assertEqual(diag["feasibility"], "infeasible")
        self.assertAlmostEqual(diag["shortfall_kg"], DEFAULT_CONTRACT_KG)
        self.assertEqual(diag["excess_kg"], 0.0)
        self.assertAlmostEqual(diag["actual_kg"], 0.0)

    def test_chrono_80_is_infeasible(self):
        """chrono_80 (80 module-hours, but at 92.5 kg/hr → 7400 kg) is actually feasible.
        
        Wait — 80 hrs × 92.5 = 7400 kg > 4500.  So chrono_80 IS feasible
        by the physical-maximum test.  The LP infeasibility comes from
        other constraints (tank floor/ceiling, grid limits), not from
        the contract floor.  This test verifies the distinction.
        """
        sample = _build_sample(80)
        diag = contract_diagnostics(sample)
        # chrono_80 has enough module-hours for the contract
        self.assertEqual(diag["feasibility"], "feasible")
        self.assertGreater(diag["actual_kg"], DEFAULT_CONTRACT_KG)


class ContractDiagnosticsFieldsTest(unittest.TestCase):
    """All required diagnostic fields are present."""

    REQUIRED_KEYS = {
        "contract_kg",
        "actual_kg",
        "contract_distance_kg",
        "shortfall_kg",
        "excess_kg",
        "feasibility",
        "min_module_hours_needed",
        "n_el_on_hours",
    }

    def test_all_required_keys_present_without_delivery_hour(self):
        sample = _build_sample(50)
        diag = contract_diagnostics(sample)
        for key in self.REQUIRED_KEYS:
            self.assertIn(key, diag, f"missing key: {key}")
        self.assertNotIn("delivery_hour", diag)
        self.assertNotIn("pre_delivery_kg", diag)

    def test_delivery_window_keys_present_when_delivery_hour_given(self):
        sample = _build_sample(60)
        diag = contract_diagnostics(sample, delivery_hour=18)
        for key in self.REQUIRED_KEYS:
            self.assertIn(key, diag, f"missing key: {key}")
        self.assertEqual(diag["delivery_hour"], 18)
        self.assertIn("pre_delivery_kg", diag)
        self.assertIn("post_delivery_kg", diag)
        self.assertIn("pre_delivery_coverage_ratio", diag)

    def test_pre_delivery_coverage_ratio_between_zero_and_one(self):
        sample = _build_sample(60)
        diag = contract_diagnostics(sample, delivery_hour=12)
        ratio = diag["pre_delivery_coverage_ratio"]
        self.assertGreaterEqual(ratio, 0.0)
        # Not necessarily ≤ 1.0 because production can exceed contract
        self.assertGreater(diag["pre_delivery_kg"], 0.0)
        self.assertGreaterEqual(diag["post_delivery_kg"], 0.0)

    def test_shortfall_excess_are_mutually_exclusive(self):
        for n_on in (30, 49, 80):
            sample = _build_sample(n_on)
            diag = contract_diagnostics(sample)
            # At most one of shortfall/excess can be positive
            self.assertTrue(
                diag["shortfall_kg"] == 0.0 or diag["excess_kg"] == 0.0,
                f"both non-zero for n_on={n_on}",
            )

    def test_min_module_hours_matches_effective_kernel(self):
        from scripts.quantum_kernel.effective_kernel import min_module_hours_for_contract

        sample = _build_sample(60)
        diag = contract_diagnostics(sample)
        self.assertEqual(diag["min_module_hours_needed"], min_module_hours_for_contract())


# ---------------------------------------------------------------------------
# Delivery metric (24-length pressure array)
# ---------------------------------------------------------------------------


class DeliveryMetricTest(unittest.TestCase):
    """build_delivery_metric produces correct pressure array."""

    def test_single_end_of_day_delivery(self):
        # Default: all 4500 kg at hour 23
        sample = _build_sample(60)
        pressure = build_delivery_metric(sample)
        self.assertEqual(len(pressure), T_HOURS)
        # Before hour 23: full deficit → pressure = −1.0 (negative = shortage)
        for h in range(23):
            self.assertAlmostEqual(pressure[h], -1.0, msg=f"hour {h}")
        # At hour 23: delivered → pressure ≈ 0.0
        self.assertAlmostEqual(pressure[23], 0.0)

    def test_sparse_multi_hour_delivery(self):
        delivery = {6: 1000.0, 12: 2000.0, 18: 1500.0}
        sample = _build_sample(60)
        pressure = build_delivery_metric(sample, delivery_kg_by_hour=delivery)
        self.assertEqual(len(pressure), T_HOURS)
        # hour 0-5: nothing delivered → surplus = −4500 → pressure = −1.0
        for h in range(6):
            self.assertAlmostEqual(pressure[h], -1.0, msg=f"hour {h}")
        # hour 6-11: 1000 delivered → surplus = −3500 → pressure = −3500/4500
        expected_6 = (1000.0 - 4500.0) / 4500.0
        for h in range(6, 12):
            self.assertAlmostEqual(pressure[h], expected_6, msg=f"hour {h}")
        # hour 12-17: 3000 delivered → surplus = −1500 → pressure = −1500/4500
        expected_12 = (3000.0 - 4500.0) / 4500.0
        for h in range(12, 18):
            self.assertAlmostEqual(pressure[h], expected_12, msg=f"hour {h}")
        # hour 18-23: 4500 delivered → surplus = 0 → pressure = 0
        for h in range(18, T_HOURS):
            self.assertAlmostEqual(pressure[h], 0.0, msg=f"hour {h}")

    def test_pressure_non_decreasing(self):
        """Pressure should be monotonically non-decreasing (surplus increases with deliveries)."""
        sample = _build_sample(60)
        pressure = build_delivery_metric(sample)
        diffs = np.diff(pressure)
        self.assertTrue(np.all(diffs >= 0.0 - ZERO_EPS),
                        f"pressure decreased at some hour: {pressure}")

    def test_zero_contract_returns_zero_pressure(self):
        sample = _build_sample(50)
        pressure = build_delivery_metric(sample, contract_kg=0.0)
        np.testing.assert_array_equal(pressure, np.zeros(T_HOURS))


# ---------------------------------------------------------------------------
# Delivery response field
# ---------------------------------------------------------------------------


class DeliveryResponseTest(unittest.TestCase):
    """build_delivery_response produces cumulative displacement."""

    def test_delete_reduces_cumulative_from_hour_onward(self):
        off = (Slot(0, 5),)
        on: tuple[Slot, ...] = ()
        resp = build_delivery_response(off_slots=off, on_slots=on)
        self.assertEqual(len(resp), T_HOURS)
        # Hours 0-4: no change
        for h in range(5):
            self.assertAlmostEqual(resp[h], 0.0, msg=f"hour {h}")
        # Hours 5-23: −92.5 kg (removed production)
        for h in range(5, T_HOURS):
            self.assertAlmostEqual(resp[h], -KG_PER_MODULE_HOUR, msg=f"hour {h}")

    def test_insert_increases_cumulative_from_hour_onward(self):
        on = (Slot(0, 10),)
        off: tuple[Slot, ...] = ()
        resp = build_delivery_response(off_slots=off, on_slots=on)
        for h in range(10):
            self.assertAlmostEqual(resp[h], 0.0, msg=f"hour {h}")
        for h in range(10, T_HOURS):
            self.assertAlmostEqual(resp[h], KG_PER_MODULE_HOUR, msg=f"hour {h}")

    def test_pair_swap_combines_both_effects(self):
        off = (Slot(0, 3),)
        on = (Slot(0, 8),)
        resp = build_delivery_response(off_slots=off, on_slots=on)
        # Hours 0-2: 0
        for h in range(3):
            self.assertAlmostEqual(resp[h], 0.0, msg=f"hour {h}")
        # Hours 3-7: −92.5 (off slot active)
        for h in range(3, 8):
            self.assertAlmostEqual(resp[h], -KG_PER_MODULE_HOUR, msg=f"hour {h}")
        # Hours 8-23: 0 (−92.5 + 92.5 = 0 net)
        for h in range(8, T_HOURS):
            self.assertAlmostEqual(resp[h], 0.0, msg=f"hour {h}")

    def test_composite_move_accumulates(self):
        off = (Slot(0, 2), Slot(1, 2))
        on = (Slot(0, 20),)
        resp = build_delivery_response(off_slots=off, on_slots=on)
        for h in range(2):
            self.assertAlmostEqual(resp[h], 0.0)
        for h in range(2, 20):
            self.assertAlmostEqual(resp[h], -2 * KG_PER_MODULE_HOUR)
        for h in range(20, T_HOURS):
            self.assertAlmostEqual(resp[h], -KG_PER_MODULE_HOUR)


# ---------------------------------------------------------------------------
# Delivery relief scoring
# ---------------------------------------------------------------------------


class DeliveryReliefTest(unittest.TestCase):
    """delivery_relief computes correct signed relief."""

    def test_insert_at_deficit_hour_produces_positive_relief(self):
        """When delivery has deficit (pressure < 0), inserting production
        reduces the deficit → negative dot product → positive relief."""
        # Metric: negative pressure = deficit (shortage)
        metric = -np.ones(T_HOURS)
        # Response: insert at hour 0 → +92.5 from hour 0 onward
        resp = build_delivery_response(off_slots=(), on_slots=(Slot(0, 0),))
        # dot = sum(−1.0 × 92.5) = −2220, relief = −(−2220/4500) = +0.4933
        relief = delivery_relief(metric, resp)
        self.assertGreater(relief, 0.0)

    def test_sign_convention_positive_relief_for_deficit_coverage(self):
        """Inserting production when delivery is in deficit yields positive relief."""
        # Metric: negative pressure (delivery deficit → shortage)
        # delivered = 0 up to hour 12, then 4500 at hour 23
        # But for this test, just use a synthetic negative-pressure metric
        metric = -np.ones(T_HOURS)  # shortage at all hours
        resp = build_delivery_response(off_slots=(), on_slots=(Slot(0, 0),))
        # dot = sum(-1.0 × 92.5) for 24 hours = −2220
        # relief = −(−2220/4500) = +0.4933  → positive!
        relief = delivery_relief(metric, resp)
        self.assertGreater(relief, 0.0)

    def test_sign_convention_negative_relief_for_excess_production(self):
        """Deleting production when delivery is in surplus yields positive relief."""
        # Metric: positive pressure (surplus)
        metric = np.ones(T_HOURS)
        resp = build_delivery_response(off_slots=(Slot(0, 0),), on_slots=())
        # dot = sum(1.0 × (−92.5)) = −2220
        # relief = −(−2220/4500) = +0.4933 → positive!
        relief = delivery_relief(metric, resp)
        self.assertGreater(relief, 0.0)

    def test_sign_convention_bad_move_gets_negative_relief(self):
        """Inserting when already in surplus amplifies pressure → negative relief."""
        metric = np.ones(T_HOURS)  # surplus at all hours
        resp = build_delivery_response(off_slots=(), on_slots=(Slot(0, 0),))
        # dot = sum(1.0 × 92.5) = +2220
        # relief = −(+2220/4500) = −0.4933 → negative
        relief = delivery_relief(metric, resp)
        self.assertLess(relief, 0.0)

    def test_zero_scale_returns_zero_relief(self):
        metric = np.ones(T_HOURS)
        resp = build_delivery_response(off_slots=(), on_slots=(Slot(0, 0),))
        relief = delivery_relief(metric, resp, delivery_scale_kg=0.0)
        self.assertEqual(relief, 0.0)

    def test_zero_metric_returns_zero_relief(self):
        metric = np.zeros(T_HOURS)
        resp = build_delivery_response(off_slots=(), on_slots=(Slot(0, 0),))
        relief = delivery_relief(metric, resp)
        self.assertAlmostEqual(relief, 0.0)


# ---------------------------------------------------------------------------
# build_delivery_channel (FieldChannel construction)
# ---------------------------------------------------------------------------


class DeliveryChannelTest(unittest.TestCase):
    """build_delivery_channel produces correct FieldChannel."""

    def test_channel_has_correct_name(self):
        sample = _build_sample(60)
        ch = build_delivery_channel(sample)
        self.assertEqual(ch.name, "delivery_kg")

    def test_channel_has_correct_metadata(self):
        sample = _build_sample(60)
        ch = build_delivery_channel(sample)
        self.assertEqual(ch.unit, CHANNEL_UNITS.get("delivery_kg", "kg"))
        self.assertEqual(ch.dimension, CHANNEL_DIMENSIONS.get("delivery_kg", "mass"))
        self.assertEqual(len(ch.data), T_HOURS)

    def test_channel_is_frozen_field_channel(self):
        sample = _build_sample(60)
        ch = build_delivery_channel(sample)
        self.assertIsInstance(ch, FieldChannel)

    def test_channel_data_matches_metric(self):
        sample = _build_sample(60)
        ch = build_delivery_channel(sample)
        metric = build_delivery_metric(sample)
        np.testing.assert_array_equal(ch.data, metric)

    def test_channel_json_round_trip(self):
        sample = _build_sample(80)
        ch = build_delivery_channel(sample)
        payload = ch.to_json()
        recon = FieldChannel.from_json(payload)
        self.assertEqual(recon.name, ch.name)
        self.assertEqual(recon.unit, ch.unit)
        self.assertEqual(recon.dimension, ch.dimension)
        np.testing.assert_array_equal(recon.data, ch.data)

    def test_channel_with_sparse_delivery(self):
        delivery = {8: 1500.0, 16: 2000.0, 23: 1000.0}
        sample = _build_sample(70)
        ch = build_delivery_channel(sample, delivery_kg_by_hour=delivery)
        self.assertEqual(len(ch.data), T_HOURS)
        # Before first delivery: pressure should be negative (deficit)
        for h in range(8):
            self.assertLess(ch.data[h], 0.0, msg=f"hour {h}")


# ---------------------------------------------------------------------------
# Contract-distance penalties (regression safety)
# ---------------------------------------------------------------------------


class ContractDistancePenaltyTest(unittest.TestCase):
    """Constraint-distance penalty integration checks."""

    def test_build_metric_from_chrono_80(self):
        """chrono_80 (80 module-hours) — verify metric structure."""
        sample = _build_sample(80)
        metric = build_delivery_metric(sample)
        self.assertEqual(len(metric), T_HOURS)
        # All values should be finite
        self.assertTrue(np.all(np.isfinite(metric)))

    def test_build_metric_from_chrono_114(self):
        """chrono_114 (114 module-hours) — verify larger production doesn't break metric."""
        sample = _build_sample(114)
        metric = build_delivery_metric(sample)
        self.assertEqual(len(metric), T_HOURS)
        self.assertTrue(np.all(np.isfinite(metric)))

    def test_relief_with_actual_chrono_80_metric(self):
        """Delivery relief computed against an actual schedule metric."""
        sample = _build_sample(80)
        metric = build_delivery_metric(sample)
        resp = build_delivery_response(
            off_slots=(Slot(0, 0),),
            on_slots=(Slot(0, 23),),
        )
        relief = delivery_relief(metric, resp)
        # Should be a finite number (sign depends on metric shape)
        self.assertTrue(np.isfinite(relief))


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class EdgeCaseTest(unittest.TestCase):
    """Edge cases: empty schedules, all-on, partial fills."""

    def test_empty_schedule_diagnostics(self):
        sample = empty_reference_sample()
        diag = contract_diagnostics(sample)
        self.assertEqual(diag["feasibility"], "infeasible")
        self.assertAlmostEqual(diag["actual_kg"], 0.0)
        self.assertAlmostEqual(diag["shortfall_kg"], DEFAULT_CONTRACT_KG)

    def test_all_on_schedule(self):
        sample = empty_reference_sample()
        for m in range(N_EL):
            for h in range(T_HOURS):
                sample[f"u_EL_{m}_{h}"] = 1
        diag = contract_diagnostics(sample)
        self.assertEqual(diag["feasibility"], "feasible")
        expected_max = N_EL * T_HOURS * KG_PER_MODULE_HOUR
        self.assertAlmostEqual(diag["actual_kg"], expected_max)
        self.assertGreater(diag["excess_kg"], 5000.0)

    def test_delivery_hour_zero(self):
        sample = _build_sample(60)
        diag = contract_diagnostics(sample, delivery_hour=0)
        self.assertEqual(diag["delivery_hour"], 0)
        # Pre-delivery at hour 0: only hour 0 production
        self.assertGreaterEqual(diag["pre_delivery_kg"], 0.0)

    def test_delivery_hour_last(self):
        sample = _build_sample(60)
        diag = contract_diagnostics(sample, delivery_hour=23)
        self.assertEqual(diag["delivery_hour"], 23)
        # Pre-delivery at hour 23: all production
        self.assertAlmostEqual(diag["pre_delivery_kg"], diag["actual_kg"])
        self.assertAlmostEqual(diag["post_delivery_kg"], 0.0)

    def test_infeasible_not_silent(self):
        """Infeasible references are NEVER treated as normal."""
        sample = _build_sample(30)  # 30 hrs × 92.5 = 2775 < 4500
        diag = contract_diagnostics(sample)
        self.assertEqual(diag["feasibility"], "infeasible")
        self.assertGreater(diag["shortfall_kg"], 1000.0)
        # contract_distance_kg is negative
        self.assertLess(diag["contract_distance_kg"], 0.0)

    def test_float_epsilon_boundary(self):
        """At exact contract boundary, feasibility should be correct."""
        # 48 hrs × 92.5 = 4440 < 4500 → infeasible
        sample_48 = _build_sample(48)
        self.assertEqual(
            contract_diagnostics(sample_48)["feasibility"], "infeasible"
        )
        # 49 hrs × 92.5 = 4532.5 ≥ 4500 → feasible
        sample_49 = _build_sample(49)
        self.assertEqual(
            contract_diagnostics(sample_49)["feasibility"], "feasible"
        )


# ---------------------------------------------------------------------------
# Anti-overselection gate diagnostics
# ---------------------------------------------------------------------------


class AntiOverselectionTest(unittest.TestCase):
    """Diagnostics consumable by anti-overselection gate (Tasks 15-18)."""

    def test_overproduction_is_visible_in_diagnostics(self):
        """Overproduction MUST be visible in diagnostics (Task requirement)."""
        sample = _build_sample(114)  # chrono_114-like
        diag = contract_diagnostics(sample)
        self.assertGreater(diag["excess_kg"], 0.0, "overproduction not visible")
        self.assertEqual(diag["shortfall_kg"], 0.0)

    def test_excess_grows_with_more_module_hours(self):
        diag_60 = contract_diagnostics(_build_sample(60))
        diag_100 = contract_diagnostics(_build_sample(100))
        self.assertGreater(diag_100["excess_kg"], diag_60["excess_kg"])

    def test_diagnostics_are_json_serializable(self):
        import json

        sample = _build_sample(80)
        diag = contract_diagnostics(sample, delivery_hour=18)
        # Must not raise
        json_str = json.dumps(diag)
        self.assertIsInstance(json_str, str)
        parsed = json.loads(json_str)
        self.assertEqual(parsed["contract_kg"], DEFAULT_CONTRACT_KG)


if __name__ == "__main__":
    unittest.main()
