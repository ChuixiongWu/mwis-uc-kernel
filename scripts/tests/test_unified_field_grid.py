#!/usr/bin/env python3
"""Unit tests for the unified-field grid channel — headroom-based pressure
metric, fallback diagnostics, FieldChannel output, and sign convention.

Covers:
  - ``_compute_grid_pressure`` — capacity-provided and capacity-missing paths
  - ``build_bottleneck_metric`` — diagnostic integration
  - ``ResourceMetric.grid_diagnostics`` — contents and correctness
  - Sign convention: high-load hours produce greater pressure than low-load
  - ``FieldChannel`` output in ``demo_payload`` / ``_grid_field_channel``
"""

import json
import unittest

import numpy as np

from scripts.quantum_kernel.effective_kernel import (
    EL_POWER_MW,
    EL_RATE_KG_PER_MWH,
    DEFAULT_CONTRACT_KG,
    T_HOURS,
    build_cheapest_fill_reference,
    build_chronological_fill_reference,
)
from scripts.quantum_kernel.resource_response import (
    ResourceMetric,
    _compute_grid_pressure,
    _grid_field_channel,
    _metric_summary,
    build_bottleneck_metric,
    demo_payload,
)
from scripts.quantum_kernel.unified_field_contract import (
    CHANNEL_UNITS,
    CHANNEL_DIMENSIONS,
    DEFAULT_SIGN_CONVENTION,
    FieldChannel,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sample_on_hours(on_hours: list[int]) -> np.ndarray:
    """Return on_by_hour array (24,) with a count per hour index.

    Each entry in *on_hours* adds one module at that hour.
    Duplicate indices accumulate (e.g. ``[0, 0, 0]`` → 3 at hour 0).
    """
    arr = np.zeros(T_HOURS, dtype=float)
    for h in on_hours:
        arr[h] += 1.0
    return arr


# ---------------------------------------------------------------------------
# _compute_grid_pressure — capacity-provided path
# ---------------------------------------------------------------------------

class GridPressureCapacityProvidedTest(unittest.TestCase):
    """Tests for the capacity-provided (headroom-based) path."""

    def test_headroom_computed_correctly(self):
        """headroom = capacity − load, pressure = load / capacity."""
        # 3 modules ON at hours 0,1,2 → load = 15 MW at those hours
        on = _sample_on_hours([0, 0, 0, 1, 1, 1, 2, 2, 2])
        pressure, diag = _compute_grid_pressure(on, capacity_mw=100.0)

        self.assertEqual(len(pressure), 24)
        self.assertAlmostEqual(pressure[0], 15.0 / 100.0)
        self.assertAlmostEqual(pressure[3], 0.0)

        headroom = diag["headroom_mw"]
        self.assertIsNotNone(headroom)
        self.assertAlmostEqual(headroom[0], 100.0 - 15.0)
        self.assertAlmostEqual(headroom[3], 100.0)

    def test_headroom_decreases_with_more_modules(self):
        """More ON modules → lower headroom → higher pressure."""
        one_on = _sample_on_hours([0])  # 1 module, 5 MW load
        six_on = _sample_on_hours([0, 0, 0, 0, 0, 0])  # 6 modules, 30 MW load

        _, diag1 = _compute_grid_pressure(one_on, capacity_mw=100.0)
        _, diag6 = _compute_grid_pressure(six_on, capacity_mw=100.0)

        self.assertGreater(diag1["headroom_mw"][0], diag6["headroom_mw"][0])

    def test_capacity_source_preserved(self):
        """capacity_source kwarg is stored verbatim in diagnostics."""
        on = _sample_on_hours([0])
        _, diag = _compute_grid_pressure(
            on, capacity_mw=50.0, capacity_source="lp_repair_grid_cap"
        )
        self.assertEqual(diag["capacity_source"], "lp_repair_grid_cap")
        self.assertEqual(diag["capacity_mw"], 50.0)

    def test_default_capacity_source_is_parameter(self):
        """Default capacity_source is 'parameter'."""
        _, diag = _compute_grid_pressure(_sample_on_hours([0]), capacity_mw=50.0)
        self.assertEqual(diag["capacity_source"], "parameter")

    def test_fallback_mode_false_when_capacity_available(self):
        """fallback_mode and capacity_missing are False."""
        _, diag = _compute_grid_pressure(_sample_on_hours([0]), capacity_mw=50.0)
        self.assertFalse(diag["fallback_mode"])
        self.assertFalse(diag["capacity_missing"])

    def test_headroom_min_max_are_finite(self):
        """headroom_min_mw and headroom_max_mw are present and finite."""
        on = _sample_on_hours([0, 5, 10, 15, 20])
        _, diag = _compute_grid_pressure(on, capacity_mw=100.0)
        self.assertIsNotNone(diag["headroom_min_mw"])
        self.assertIsNotNone(diag["headroom_max_mw"])
        self.assertTrue(np.isfinite(diag["headroom_min_mw"]))
        self.assertTrue(np.isfinite(diag["headroom_max_mw"]))


# ---------------------------------------------------------------------------
# _compute_grid_pressure — capacity-missing (fallback) path
# ---------------------------------------------------------------------------

class GridPressureCapacityMissingTest(unittest.TestCase):
    """Tests for the capacity-missing (mean-centered fallback) path."""

    def test_fallback_mode_true_when_capacity_none(self):
        """fallback_mode=True, capacity_missing=True when capacity is None."""
        on = _sample_on_hours([0, 1])
        _, diag = _compute_grid_pressure(on, capacity_mw=None)
        self.assertTrue(diag["fallback_mode"])
        self.assertTrue(diag["capacity_missing"])
        self.assertIsNone(diag["capacity_mw"])
        self.assertIsNone(diag["headroom_mw"])
        self.assertEqual(diag["capacity_source"], "none")

    def test_fallback_mode_true_when_capacity_zero(self):
        """capacity_mw=0 also triggers fallback."""
        on = _sample_on_hours([0])
        _, diag = _compute_grid_pressure(on, capacity_mw=0.0)
        self.assertTrue(diag["fallback_mode"])
        self.assertTrue(diag["capacity_missing"])

    def test_fallback_mode_true_when_capacity_negative(self):
        """capacity_mw < 0 triggers fallback."""
        on = _sample_on_hours([0])
        _, diag = _compute_grid_pressure(on, capacity_mw=-1.0)
        self.assertTrue(diag["fallback_mode"])

    def test_fallback_pressure_is_mean_centered(self):
        """Fallback pressure = (load − mean(load)) / P_EL."""
        # 1 module ON at hours 0,1,2 → load = 5 MW per hour
        on = _sample_on_hours([0, 1, 2])
        pressure, diag = _compute_grid_pressure(on, capacity_mw=None)

        # mean load = 3 × 5 / 24 = 0.625 MW per hour average
        # At hour 0: (5 − 0.625) / 5 = 0.875
        self.assertAlmostEqual(pressure[3], -0.625 / EL_POWER_MW)
        self.assertAlmostEqual(pressure[0], (5.0 - 0.625) / EL_POWER_MW)
        self.assertEqual(diag["fallback_method"], "mean_centered")
        self.assertEqual(diag["fallback_normalization_mw"], float(EL_POWER_MW))

    def test_fallback_diagnostics_have_fallback_note(self):
        """Fallback diagnostics include explanatory note."""
        _, diag = _compute_grid_pressure(_sample_on_hours([0]), capacity_mw=None)
        self.assertIn("fallback_note", diag)
        self.assertIn("mean", diag["fallback_note"].lower())


# ---------------------------------------------------------------------------
# Sign convention
# ---------------------------------------------------------------------------

class GridSignConventionTest(unittest.TestCase):
    """High-load hours must produce greater pressure than low-load hours."""

    def test_capacity_mode_high_load_greater_pressure(self):
        """Load=30 MW → pressure > Load=5 MW when capacity=100 MW."""
        high_load = _sample_on_hours([0, 0, 0, 0, 0, 0])  # 6 modules = 30 MW
        low_load = _sample_on_hours([0])                    # 1 module  =  5 MW
        p_high, _ = _compute_grid_pressure(high_load, capacity_mw=100.0)
        p_low, _  = _compute_grid_pressure(low_load,  capacity_mw=100.0)
        self.assertGreater(p_high[0], p_low[0])

    def test_capacity_mode_off_hours_zero_pressure(self):
        """Hours with no EL load have zero pressure in capacity mode."""
        on = _sample_on_hours([0])
        pressure, _ = _compute_grid_pressure(on, capacity_mw=100.0)
        self.assertAlmostEqual(pressure[1], 0.0)
        self.assertAlmostEqual(pressure[23], 0.0)

    def test_fallback_mode_high_load_greater_pressure(self):
        """In fallback mode, above-mean load has positive pressure,
        below-mean has negative."""
        three_on = _sample_on_hours([0, 1, 2])
        pressure, _ = _compute_grid_pressure(three_on, capacity_mw=None)
        # Hours 0,1,2 have load 5 MW each — above grand mean (15/24=0.625 MW)
        self.assertGreater(pressure[0], 0.0)
        self.assertGreater(pressure[1], 0.0)
        # Hours 3-23 have load 0 MW — below mean
        self.assertLess(pressure[3], 0.0)

    def test_fallback_off_hours_negative(self):
        """In fallback mode, off-hours have negative pressure (below mean)."""
        on = _sample_on_hours([0, 1, 2, 3, 4, 5])  # all 6 modules for 6 hours
        pressure, _ = _compute_grid_pressure(on, capacity_mw=None)
        # Hour 23 has 0 load — below mean → negative pressure
        self.assertLess(pressure[23], 0.0)

    def test_capacity_mode_pressure_never_negative(self):
        """In capacity mode, pressure = load / capacity ≥ 0."""
        on = _sample_on_hours([0, 1])
        pressure, _ = _compute_grid_pressure(on, capacity_mw=100.0)
        self.assertTrue(np.all(pressure >= -1e-12))
        self.assertGreaterEqual(np.min(pressure), -1e-12)


# ---------------------------------------------------------------------------
# build_bottleneck_metric integration
# ---------------------------------------------------------------------------

class BuildBottleneckMetricGridTest(unittest.TestCase):
    """Grid diagnostics attached by build_bottleneck_metric."""

    def test_metric_has_grid_diagnostics_with_capacity(self):
        """When capacity is provided, grid_diagnostics is not None."""
        sample = {
            f"u_EL_{m}_{h}": 0 for m in range(6) for h in range(T_HOURS)
        }
        sample["u_EL_0_0"] = 1
        metric = build_bottleneck_metric(sample, grid_capacity_mw=100.0)
        self.assertIsNotNone(metric.grid_diagnostics)
        self.assertFalse(metric.grid_diagnostics["fallback_mode"])
        self.assertEqual(metric.grid_diagnostics["capacity_mw"], 100.0)

    def test_metric_has_grid_diagnostics_without_capacity(self):
        """When capacity is absent, grid_diagnostics shows fallback."""
        sample = {f"u_EL_{m}_{h}": 0 for m in range(6) for h in range(T_HOURS)}
        metric = build_bottleneck_metric(sample, grid_capacity_mw=None)
        self.assertIsNotNone(metric.grid_diagnostics)
        self.assertTrue(metric.grid_diagnostics["fallback_mode"])
        self.assertTrue(metric.grid_diagnostics["capacity_missing"])

    def test_capacity_source_defaults_to_parameter(self):
        """Default grid_capacity_source is 'parameter'."""
        sample = {f"u_EL_{m}_{h}": 0 for m in range(6) for h in range(T_HOURS)}
        metric = build_bottleneck_metric(sample, grid_capacity_mw=50.0)
        self.assertEqual(metric.grid_diagnostics["capacity_source"], "parameter")

    def test_capacity_source_explicit(self):
        """Explicit capacity_source is stored."""
        sample = {f"u_EL_{m}_{h}": 0 for m in range(6) for h in range(T_HOURS)}
        metric = build_bottleneck_metric(
            sample, grid_capacity_mw=50.0, grid_capacity_source="wind_capacity_mw"
        )
        self.assertEqual(
            metric.grid_diagnostics["capacity_source"], "wind_capacity_mw"
        )

    def test_chrono_reference_uses_fallback_by_default(self):
        """Default build_bottleneck_metric (no capacity) uses fallback."""
        sample = build_chronological_fill_reference(target_on_hours=12)
        metric = build_bottleneck_metric(sample)
        self.assertTrue(metric.grid_diagnostics["fallback_mode"])

    def test_cheapest_reference_with_capacity(self):
        """Cheapest-fill reference with explicit capacity."""
        prices = [float(h + 1) for h in range(T_HOURS)]
        sample = build_cheapest_fill_reference(prices, target_on_hours=12)
        metric = build_bottleneck_metric(sample, grid_capacity_mw=30.0)
        self.assertFalse(metric.grid_diagnostics["fallback_mode"])
        self.assertEqual(metric.grid_diagnostics["capacity_mw"], 30.0)

    def test_metric_headroom_matches_manual(self):
        """headroom_mw in diagnostics matches manual computation."""
        sample = {f"u_EL_{m}_{h}": 0 for m in range(6) for h in range(T_HOURS)}
        sample["u_EL_0_0"] = 1
        sample["u_EL_1_0"] = 1  # 10 MW at hour 0
        metric = build_bottleneck_metric(sample, grid_capacity_mw=100.0)
        headroom = metric.grid_diagnostics["headroom_mw"]
        self.assertAlmostEqual(headroom[0], 100.0 - 10.0)
        self.assertAlmostEqual(headroom[1], 100.0)

    def test_full_module_load_at_capacity(self):
        """All 6 modules ON at hour 0 → 30 MW, pressure = 30/capacity."""
        sample = {f"u_EL_{m}_{h}": 0 for m in range(6) for h in range(T_HOURS)}
        for m in range(6):
            sample[f"u_EL_{m}_0"] = 1
        metric = build_bottleneck_metric(sample, grid_capacity_mw=30.0)
        self.assertAlmostEqual(metric.grid_mw[0], 1.0)
        headroom = metric.grid_diagnostics["headroom_mw"]
        self.assertAlmostEqual(headroom[0], 0.0)


# ---------------------------------------------------------------------------
# _grid_field_channel
# ---------------------------------------------------------------------------

class GridFieldChannelTest(unittest.TestCase):
    """Grid channel output as FieldChannel-compatible dict."""

    def test_output_has_name_grid_mw(self):
        metric = ResourceMetric(
            tank_kg=np.zeros(T_HOURS),
            grid_mw=np.arange(T_HOURS, dtype=float),
        )
        ch = _grid_field_channel(metric)
        self.assertEqual(ch["name"], "grid_mw")

    def test_output_unit_is_mw(self):
        metric = ResourceMetric(
            tank_kg=np.zeros(T_HOURS), grid_mw=np.zeros(T_HOURS)
        )
        ch = _grid_field_channel(metric)
        self.assertEqual(ch["unit"], "MW")

    def test_output_dimension_is_power(self):
        metric = ResourceMetric(
            tank_kg=np.zeros(T_HOURS), grid_mw=np.zeros(T_HOURS)
        )
        ch = _grid_field_channel(metric)
        self.assertEqual(ch["dimension"], "power")

    def test_output_sign_convention_matches_contract(self):
        metric = ResourceMetric(
            tank_kg=np.zeros(T_HOURS), grid_mw=np.zeros(T_HOURS)
        )
        ch = _grid_field_channel(metric)
        self.assertEqual(ch["sign_convention"], DEFAULT_SIGN_CONVENTION)

    def test_output_data_is_24_list(self):
        metric = ResourceMetric(
            tank_kg=np.zeros(T_HOURS),
            grid_mw=np.arange(T_HOURS, dtype=float),
        )
        ch = _grid_field_channel(metric)
        self.assertEqual(len(ch["data"]), T_HOURS)
        self.assertAlmostEqual(ch["data"][0], 0.0)
        self.assertAlmostEqual(ch["data"][23], 23.0)

    def test_can_construct_field_channel_from_output(self):
        """The dict output can feed FieldChannel constructor."""
        metric = ResourceMetric(
            tank_kg=np.zeros(T_HOURS),
            grid_mw=np.arange(T_HOURS, dtype=float),
        )
        ch_dict = _grid_field_channel(metric)
        ch = FieldChannel(
            name=ch_dict["name"],
            unit=ch_dict["unit"],
            dimension=ch_dict["dimension"],
            data=np.array(ch_dict["data"], dtype=float),
            sign_convention=ch_dict["sign_convention"],
        )
        self.assertEqual(ch.name, "grid_mw")
        self.assertEqual(ch.unit, "MW")
        self.assertEqual(len(ch.data), T_HOURS)


# ---------------------------------------------------------------------------
# _metric_summary
# ---------------------------------------------------------------------------

class MetricSummaryGridTest(unittest.TestCase):
    """Grid diagnostics flow into metric_summary."""

    def test_summary_includes_grid_diagnostics_when_present(self):
        on = _sample_on_hours([0])
        pressure, diag = _compute_grid_pressure(on, capacity_mw=100.0)
        metric = ResourceMetric(
            tank_kg=np.zeros(T_HOURS),
            grid_mw=pressure,
            grid_diagnostics=diag,
        )
        summary = _metric_summary(metric)
        self.assertIn("grid_diagnostics", summary)
        self.assertEqual(summary["grid_diagnostics"]["capacity_mw"], 100.0)

    def test_summary_excludes_grid_diagnostics_when_none(self):
        metric = ResourceMetric(
            tank_kg=np.zeros(T_HOURS),
            grid_mw=np.zeros(T_HOURS),
        )
        summary = _metric_summary(metric)
        self.assertNotIn("grid_diagnostics", summary)


# ---------------------------------------------------------------------------
# demo_payload
# ---------------------------------------------------------------------------

class DemoPayloadGridTest(unittest.TestCase):
    """Grid channel and diagnostics in demo_payload output."""

    def test_demo_payload_includes_grid_diagnostics(self):
        payload = demo_payload()
        self.assertIn("grid_diagnostics", payload)
        self.assertIsNotNone(payload["grid_diagnostics"])
        # Default demo uses no capacity → fallback
        self.assertTrue(payload["grid_diagnostics"]["fallback_mode"])

    def test_demo_payload_includes_grid_channel(self):
        payload = demo_payload()
        self.assertIn("grid_channel", payload)
        ch = payload["grid_channel"]
        self.assertEqual(ch["name"], "grid_mw")
        self.assertEqual(ch["unit"], "MW")
        self.assertEqual(ch["dimension"], "power")
        self.assertEqual(len(ch["data"]), T_HOURS)

    def test_demo_payload_grid_channel_data_length(self):
        payload = demo_payload()
        self.assertEqual(len(payload["grid_channel"]["data"]), T_HOURS)

    def test_metric_summary_in_demo_payload_has_grid_diagnostics(self):
        payload = demo_payload()
        ms = payload["metric_summary"]
        self.assertIn("grid_diagnostics", ms)


# ---------------------------------------------------------------------------
# ResourceMetric backward compatibility
# ---------------------------------------------------------------------------

class ResourceMetricBackwardCompatTest(unittest.TestCase):
    """ResourceMetric construction without grid_diagnostics still works."""

    def test_construct_without_diagnostics(self):
        """Legacy two-arg construction still succeeds (diagnostics=None)."""
        metric = ResourceMetric(
            tank_kg=np.zeros(T_HOURS),
            grid_mw=np.zeros(T_HOURS),
        )
        self.assertIsNone(metric.grid_diagnostics)
        self.assertEqual(len(metric.tank_kg), T_HOURS)
        self.assertEqual(len(metric.grid_mw), T_HOURS)

    def test_construct_with_explicit_none(self):
        metric = ResourceMetric(
            tank_kg=np.zeros(T_HOURS),
            grid_mw=np.zeros(T_HOURS),
            grid_diagnostics=None,
        )
        self.assertIsNone(metric.grid_diagnostics)


if __name__ == "__main__":
    unittest.main()
