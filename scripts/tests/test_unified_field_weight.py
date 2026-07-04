"""Tests for the unified field weight and scaling engine (Task 11).

Covers:
  - Zero-scaling Gate-0 invariant (price-only recovery within 1e-12)
  - Per-channel relief contributions (positive/negative sign convention)
  - Constraint-distance penalty addition
  - UnifiedWeightResult serialisation (to_dict, to_json, summary)
  - zero_scaling_weight helper
  - Response dict and UnifiedField input compatibility
  - Channel-disabling via scale=0.0
  - Consistency with existing response_weight() output pattern
  - All-channel coverage: tank_kg, grid_mw, battery_mwh, delivery_kg
"""

import unittest

import numpy as np

from scripts.quantum_kernel.unified_field_contract import (
    DEFAULT_SIGN_CONVENTION,
    T_HOURS,
    FieldChannel,
    UnifiedField,
)
from scripts.quantum_kernel.unified_field_weight import (
    COLD_START_HOURS,
    DEFAULT_SCALES,
    PENALTY_KEY_STARTUP,
    STARTUP_COST_PER_MODULE,
    ZERO_EPS,
    UnifiedWeightResult,
    _compute_startup_penalty,
    compute_unified_weight,
    zero_scaling_weight,
)

# Convenience
KG = 92.5   # P_EL × η_EL — kg per module-hour
MW = 5.0    # P_EL — MW per module


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _make_metric(tank=None, grid=None, battery=None, delivery=None):
    """Build a metric UnifiedField with optional channel arrays."""
    arrays = {}
    if tank is not None:
        arrays["tank_kg"] = np.asarray(tank, dtype=float)
    if grid is not None:
        arrays["grid_mw"] = np.asarray(grid, dtype=float)
    if battery is not None:
        arrays["battery_mwh"] = np.asarray(battery, dtype=float)
    if delivery is not None:
        arrays["delivery_kg"] = np.asarray(delivery, dtype=float)
    return UnifiedField.from_channel_arrays(arrays)


def _make_response(tank=None, grid=None, battery=None, delivery=None):
    """Build a response dict with optional channel arrays."""
    d = {}
    if tank is not None:
        d["tank_kg"] = np.asarray(tank, dtype=float)
    if grid is not None:
        d["grid_mw"] = np.asarray(grid, dtype=float)
    if battery is not None:
        d["battery_mwh"] = np.asarray(battery, dtype=float)
    if delivery is not None:
        d["delivery_kg"] = np.asarray(delivery, dtype=float)
    return d


# ---------------------------------------------------------------------------
# Zero-scaling / Gate-0 invariant
# ---------------------------------------------------------------------------


class ZeroScalingGateTest(unittest.TestCase):
    """Gate-0: all scales → 0 must recover price_benefit within 1e-12."""

    def test_zero_scales_all_channels_price_only(self):
        """All scales = 0.0 → field_total = 0, total = price_benefit."""
        metric = _make_metric(
            tank=[3.0] * 24,
            grid=[0.5] * 24,
            battery=[0.2] * 24,
            delivery=[-0.1] * 24,
        )
        response = _make_response(
            tank=[-KG] * 24,     # delete-style (negative response)
            grid=[-MW] * 24,
            battery=[-MW] * 24,
            delivery=[-KG] * 24,
        )
        result = compute_unified_weight(
            metric, response, 100.0,
            scales={k: 0.0 for k in DEFAULT_SCALES},
        )
        # Gate-0: total must equal price_benefit within 1e-12
        self.assertAlmostEqual(result.total, 100.0, delta=ZERO_EPS)
        self.assertEqual(result.field_total, 0.0)
        for ch, val in result.per_channel.items():
            self.assertEqual(val, 0.0, f"channel {ch} should be zero")

    def test_zero_scales_with_penalties_disabled(self):
        """All scales = 0.0 and no penalties → exact price-only."""
        metric = _make_metric(tank=[3.0] * 24, grid=[0.5] * 24)
        response = _make_response(tank=[-KG] * 24, grid=[-MW] * 24)
        result = compute_unified_weight(
            metric, response, -50.0,
            scales={"tank_kg": 0.0, "grid_mw": 0.0},
        )
        self.assertAlmostEqual(result.total, -50.0, delta=ZERO_EPS)

    def test_zero_scaling_weight_helper(self):
        """zero_scaling_weight() produces price-only result."""
        r = zero_scaling_weight(42.5)
        self.assertEqual(r.price_benefit, 42.5)
        self.assertEqual(r.total, 42.5)
        self.assertEqual(r.field_total, 0.0)
        self.assertEqual(r.per_channel, {})
        self.assertEqual(r.penalties, {})

    def test_zero_scaling_matches_price_only_idempotent(self):
        """Calling with all-zero scales twice produces same result."""
        metric = _make_metric(tank=np.ones(24))
        response = _make_response(tank=np.ones(24) * 10)
        r1 = compute_unified_weight(metric, response, 1.23,
                                     scales={"tank_kg": 0.0})
        r2 = zero_scaling_weight(1.23)
        self.assertEqual(r1.total, r2.total)
        self.assertEqual(r1.field_total, r2.field_total)

    def test_infinite_scale_effectively_zero(self):
        """Extremely large scales → relief ≈ 0."""
        metric = _make_metric(tank=[3.0] * 24)
        response = _make_response(tank=[-KG] * 24)
        result = compute_unified_weight(
            metric, response, 50.0,
            scales={"tank_kg": 1e20},
        )
        self.assertAlmostEqual(result.total, 50.0, delta=ZERO_EPS)

    def test_scale_below_epsilon_treated_as_zero(self):
        """Scale ≤ ZERO_EPS → channel disabled locally."""
        metric = _make_metric(tank=[3.0] * 24)
        response = _make_response(tank=[-KG] * 24)
        result = compute_unified_weight(
            metric, response, 25.0,
            scales={"tank_kg": ZERO_EPS * 0.5},
        )
        self.assertAlmostEqual(result.total, 25.0, delta=ZERO_EPS)
        self.assertEqual(result.per_channel.get("tank_kg", -999), 0.0)


# ---------------------------------------------------------------------------
# Per-channel relief — sign convention
# ---------------------------------------------------------------------------


class PerChannelReliefTest(unittest.TestCase):
    """Per-channel relief follows negative_dot_positive_relief convention."""

    def test_tank_delete_at_surplus_positive_relief(self):
        """Delete at tank surplus → negative response dot positive metric → positive relief."""
        metric = _make_metric(
            tank=[0.0, 0.0, 3.0, 3.0, 3.0, 0.0] + [0.0] * 18,
            grid=np.zeros(24),
        )
        # Delete at hour 2: cumulative pressure drop for hours 2-23
        tank_resp = np.zeros(24)
        tank_resp[2:] = -KG
        response = _make_response(tank=tank_resp, grid=np.zeros(24))
        result = compute_unified_weight(metric, response, 0.0)
        self.assertGreater(result.per_channel["tank_kg"], 0.0)
        self.assertGreater(result.total, 0.0)

    def test_tank_insert_at_surplus_negative_relief(self):
        """Insert at tank surplus → positive response dot positive metric → negative relief."""
        metric = _make_metric(
            tank=[0.0, 0.0, 3.0, 3.0, 3.0, 0.0] + [0.0] * 18,
            grid=np.zeros(24),
        )
        tank_resp = np.zeros(24)
        tank_resp[2:] = +KG
        response = _make_response(tank=tank_resp, grid=np.zeros(24))
        result = compute_unified_weight(metric, response, 0.0)
        self.assertLess(result.per_channel["tank_kg"], 0.0)
        self.assertLess(result.total, 0.0)

    def test_tank_insert_at_shortage_positive_relief(self):
        """Insert at tank shortage → positive response dot negative metric → positive relief."""
        metric = _make_metric(
            tank=[0.0, 0.0, -3.0, -3.0, -3.0, 0.0] + [0.0] * 18,
            grid=np.zeros(24),
        )
        tank_resp = np.zeros(24)
        tank_resp[2:] = +KG
        response = _make_response(tank=tank_resp, grid=np.zeros(24))
        result = compute_unified_weight(metric, response, 0.0)
        self.assertGreater(result.per_channel["tank_kg"], 0.0)
        self.assertGreater(result.total, 0.0)

    def test_tank_delete_at_shortage_negative_relief(self):
        """Delete at tank shortage → negative response dot negative metric → negative relief."""
        metric = _make_metric(
            tank=[0.0, 0.0, -3.0, -3.0, -3.0, 0.0] + [0.0] * 18,
            grid=np.zeros(24),
        )
        tank_resp = np.zeros(24)
        tank_resp[2:] = -KG
        response = _make_response(tank=tank_resp, grid=np.zeros(24))
        result = compute_unified_weight(metric, response, 0.0)
        self.assertLess(result.per_channel["tank_kg"], 0.0)
        self.assertLess(result.total, 0.0)

    def test_grid_delete_at_high_load_positive_relief(self):
        """Delete when grid load above mean → negative response dot positive metric → positive relief."""
        metric = _make_metric(
            tank=np.zeros(24),
            grid=[0.0, 0.0, 2.0, 0.0] + [0.0] * 20,
        )
        response = _make_response(
            tank=np.zeros(24),
            grid=np.array([0.0, 0.0, -MW] + [0.0] * 21),
        )
        result = compute_unified_weight(metric, response, 0.0)
        self.assertGreater(result.per_channel["grid_mw"], 0.0)

    def test_grid_insert_at_high_load_negative_relief(self):
        """Insert when grid load above mean → positive response dot positive metric → negative relief."""
        metric = _make_metric(
            tank=np.zeros(24),
            grid=[0.0, 0.0, 2.0, 0.0] + [0.0] * 20,
        )
        response = _make_response(
            tank=np.zeros(24),
            grid=np.array([0.0, 0.0, +MW] + [0.0] * 21),
        )
        result = compute_unified_weight(metric, response, 0.0)
        self.assertLess(result.per_channel["grid_mw"], 0.0)

    def test_battery_channel_relief(self):
        """Battery channel follows same negative-dot convention."""
        metric = _make_metric(
            battery=[0.0, 0.0, 0.0, 2.0, 2.0, 2.0] + [0.0] * 18,
        )
        # Positive battery pressure = high SOC → deleting production gives
        # discharge opportunity → negative response → positive relief
        response = _make_response(
            battery=np.array([0.0, 0.0, 0.0, -MW, -MW, -MW] + [0.0] * 18),
        )
        result = compute_unified_weight(metric, response, 0.0)
        self.assertIn("battery_mwh", result.per_channel)
        self.assertGreater(result.per_channel["battery_mwh"], 0.0)

    def test_delivery_channel_relief(self):
        """Delivery channel follows same convention — negative pressure = deficit."""
        # Negative delivery pressure = deficit → inserting is rewarded
        metric = _make_metric(
            delivery=[-0.5, -0.5, -0.5, -0.3, -0.3, 0.0] + [0.0] * 18,
        )
        # Insert → positive response → dot negative metric → negative dot → positive relief
        response = _make_response(
            delivery=np.array([KG, KG, KG] + [0.0] * 21),
        )
        result = compute_unified_weight(metric, response, 0.0)
        self.assertIn("delivery_kg", result.per_channel)
        self.assertGreater(result.per_channel["delivery_kg"], 0.0)


# ---------------------------------------------------------------------------
# Price + field integration
# ---------------------------------------------------------------------------


class PriceFieldIntegrationTest(unittest.TestCase):
    """Total weight = price_benefit + sum(channel_contribs) + sum(penalties)."""

    def test_price_passes_through_when_field_zero(self):
        """When field_total = 0, total = price_benefit."""
        metric = _make_metric(tank=np.zeros(24), grid=np.zeros(24))
        response = _make_response(tank=np.zeros(24), grid=np.zeros(24))
        result = compute_unified_weight(metric, response, 150.0)
        self.assertEqual(result.total, 150.0)
        self.assertEqual(result.price_benefit, 150.0)

    def test_price_plus_positive_relief(self):
        """Positive field relief adds to price benefit."""
        metric = _make_metric(tank=[3.0] * 24, grid=np.zeros(24))
        tank_resp = np.zeros(24)
        tank_resp[2:] = -KG
        response = _make_response(tank=tank_resp, grid=np.zeros(24))
        result = compute_unified_weight(metric, response, 100.0)
        self.assertGreater(result.total, 100.0)

    def test_price_plus_negative_relief(self):
        """Negative field relief reduces total below price benefit."""
        metric = _make_metric(tank=[3.0] * 24, grid=np.zeros(24))
        tank_resp = np.zeros(24)
        tank_resp[2:] = +KG
        response = _make_response(tank=tank_resp, grid=np.zeros(24))
        result = compute_unified_weight(metric, response, 100.0)
        self.assertLess(result.total, 100.0)

    def test_price_plus_penalties_reduces_total(self):
        """Penalties always subtract from total."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(
            metric, response, 100.0,
            penalties={"contract_distance": -10.0, "terminal_h2": -5.0},
        )
        self.assertEqual(result.total, 85.0)
        self.assertEqual(result.penalties["contract_distance"], -10.0)
        self.assertEqual(result.penalties["terminal_h2"], -5.0)

    def test_field_total_matches_sum(self):
        """field_total = sum(per_channel) + sum(penalties)."""
        metric = _make_metric(
            tank=[3.0, 3.0, 3.0] + [0.0] * 21,
            grid=[2.0, 2.0, 2.0] + [0.0] * 21,
        )
        response = _make_response(
            tank=np.array([-KG, -KG, 0.0] + [0.0] * 21),
            grid=np.array([-MW, 0.0, +MW] + [0.0] * 21),
        )
        result = compute_unified_weight(
            metric, response, 50.0,
            penalties={"contract_distance": -3.0},
        )
        expected_field = sum(result.per_channel.values()) + sum(result.penalties.values())
        self.assertAlmostEqual(result.field_total, expected_field, delta=ZERO_EPS)
        self.assertAlmostEqual(
            result.total,
            result.price_benefit + result.field_total,
            delta=ZERO_EPS,
        )


# ---------------------------------------------------------------------------
# Per-channel contribution dictionary
# ---------------------------------------------------------------------------


class PerChannelContributionTest(unittest.TestCase):
    """Each channel present in metric+response gets its own key."""

    def test_all_four_channels_appear(self):
        """All four canonical channels appear when both metric and response have them."""
        metric = _make_metric(
            tank=np.ones(24),
            grid=np.ones(24),
            battery=np.ones(24),
            delivery=np.ones(24),
        )
        response = _make_response(
            tank=np.ones(24),
            grid=np.ones(24),
            battery=np.ones(24),
            delivery=np.ones(24),
        )
        result = compute_unified_weight(metric, response, 0.0)
        expected_channels = {"tank_kg", "grid_mw", "battery_mwh", "delivery_kg"}
        for ch in expected_channels:
            self.assertIn(ch, result.per_channel, f"missing channel: {ch}")

    def test_missing_response_channel_skipped(self):
        """Channel in metric but not in response is omitted."""
        metric = _make_metric(tank=np.ones(24), grid=np.ones(24))
        response = _make_response(tank=np.ones(24))  # no grid
        result = compute_unified_weight(metric, response, 0.0)
        self.assertIn("tank_kg", result.per_channel)
        self.assertNotIn("grid_mw", result.per_channel)

    def test_missing_metric_channel_skipped(self):
        """Channel in response but not in metric is omitted."""
        metric = _make_metric(tank=np.ones(24))
        response = _make_response(tank=np.ones(24), grid=np.ones(24))
        result = compute_unified_weight(metric, response, 0.0)
        self.assertIn("tank_kg", result.per_channel)
        self.assertNotIn("grid_mw", result.per_channel)

    def test_scales_used_tracks_applied_scales(self):
        """scales_used records every scale that was resolved."""
        metric = _make_metric(tank=np.ones(24), grid=np.ones(24))
        response = _make_response(tank=np.ones(24), grid=np.ones(24))
        result = compute_unified_weight(metric, response, 0.0)
        self.assertEqual(result.scales_used["tank_kg"], 92.5)
        self.assertEqual(result.scales_used["grid_mw"], 5.0)

    def test_custom_scales_override_defaults(self):
        """Custom scales dict overrides DEFAULT_SCALES."""
        metric = _make_metric(tank=[3.0] * 24)
        response = _make_response(tank=[-KG] * 24)
        # Use compute_unified_weight to check scale application
        r_default = compute_unified_weight(metric, response, 0.0)
        r_custom = compute_unified_weight(
            metric, response, 0.0,
            scales={"tank_kg": 185.0},  # double the default
        )
        # With double scale, relief is halved
        self.assertAlmostEqual(
            r_custom.per_channel["tank_kg"],
            r_default.per_channel["tank_kg"] / 2.0,
            delta=ZERO_EPS,
        )


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


class SerialisationTest(unittest.TestCase):
    """UnifiedWeightResult to_dict/to_json/summary round-trip."""

    def test_to_dict_contains_all_keys(self):
        result = compute_unified_weight(
            _make_metric(tank=[1.0] * 24),
            _make_response(tank=[2.0] * 24),
            50.0,
            penalties={"test_penalty": -1.5},
        )
        d = result.to_dict()
        for key in ("price_benefit", "per_channel", "penalties",
                     "field_total", "total", "scales_used"):
            self.assertIn(key, d)

    def test_to_json_is_valid_json(self):
        import json
        result = compute_unified_weight(
            _make_metric(tank=np.ones(24)),
            _make_response(tank=np.ones(24) * 2),
            42.0,
        )
        s = result.to_json()
        parsed = json.loads(s)
        self.assertEqual(parsed["price_benefit"], 42.0)
        self.assertIn("tank_kg", parsed["per_channel"])

    def test_summary_includes_price_and_channels(self):
        result = compute_unified_weight(
            _make_metric(tank=[3.0] * 24, grid=[2.0] * 24),
            _make_response(tank=[-KG] * 24, grid=[-MW] * 24),
            75.0,
            penalties={"contract_distance": -2.5},
        )
        s = result.summary()
        self.assertIn("price_benefit", s)
        self.assertIn("tank_kg", s)
        self.assertIn("grid_mw", s)
        self.assertIn("contract_distance", s)
        self.assertIn("total", s)

    def test_summary_no_penalties_still_works(self):
        result = zero_scaling_weight(10.0)
        s = result.summary()
        self.assertIn("total", s)
        self.assertIn("10.0", s)  # price_benefit = 10.0

    def test_to_json_round_trip_values_preserved(self):
        """JSON serialise + deserialise preserves all numeric values."""
        import json
        result = compute_unified_weight(
            _make_metric(tank=[3.0] * 24, grid=[2.0] * 24),
            _make_response(tank=[-KG] * 24, grid=[-MW] * 24),
            75.0,
            penalties={"contract_distance": -2.5, "terminal_h2": -1.25},
        )
        payload = json.loads(result.to_json())
        self.assertEqual(payload["price_benefit"], result.price_benefit)
        self.assertEqual(payload["field_total"], result.field_total)
        self.assertEqual(payload["total"], result.total)
        for ch in result.per_channel:
            self.assertAlmostEqual(
                payload["per_channel"][ch],
                result.per_channel[ch],
                delta=ZERO_EPS,
            )
        for pn in result.penalties:
            self.assertEqual(payload["penalties"][pn], result.penalties[pn])


# ---------------------------------------------------------------------------
# Input format compatibility
# ---------------------------------------------------------------------------


class InputCompatibilityTest(unittest.TestCase):
    """Both UnifiedField and plain dict inputs are accepted."""

    def test_unified_field_metric_with_dict_response(self):
        metric = _make_metric(tank=[3.0] * 24, grid=[2.0] * 24)
        response = _make_response(tank=[-KG] * 24, grid=[-MW] * 24)
        result = compute_unified_weight(metric, response, 50.0)
        self.assertIn("tank_kg", result.per_channel)
        self.assertIn("grid_mw", result.per_channel)

    def test_dict_metric_with_unified_field_response(self):
        metric = {"tank_kg": np.array([3.0] * 24), "grid_mw": np.array([2.0] * 24)}
        response = _make_metric(tank=[-KG] * 24, grid=[-MW] * 24)
        result = compute_unified_weight(metric, response, 50.0)
        self.assertIn("tank_kg", result.per_channel)
        self.assertIn("grid_mw", result.per_channel)

    def test_both_dict_inputs(self):
        metric = {"tank_kg": np.array([3.0] * 24)}
        response = {"tank_kg": np.array([-KG] * 24)}
        result = compute_unified_weight(metric, response, 50.0)
        self.assertGreater(result.per_channel["tank_kg"], 0.0)

    def test_both_unified_field_inputs(self):
        metric = _make_metric(tank=[3.0] * 24)
        response = _make_metric(tank=[-KG] * 24)
        result = compute_unified_weight(metric, response, 50.0)
        self.assertGreater(result.per_channel["tank_kg"], 0.0)


# ---------------------------------------------------------------------------
# Channel disabling via scale
# ---------------------------------------------------------------------------


class ChannelDisablingTest(unittest.TestCase):
    """Individual channels can be disabled by setting scale=0."""

    def test_disable_tank_only(self):
        metric = _make_metric(tank=[3.0] * 24, grid=[2.0] * 24)
        response = _make_response(tank=[-KG] * 24, grid=[-MW] * 24)
        result = compute_unified_weight(
            metric, response, 50.0,
            scales={"tank_kg": 0.0, "grid_mw": 5.0},
        )
        self.assertEqual(result.per_channel["tank_kg"], 0.0)
        self.assertNotEqual(result.per_channel["grid_mw"], 0.0)

    def test_disable_all_except_one(self):
        metric = _make_metric(
            tank=[3.0] * 24, grid=[2.0] * 24,
            battery=[1.0] * 24, delivery=[-0.5] * 24,
        )
        response = _make_response(
            tank=[-KG] * 24, grid=[-MW] * 24,
            battery=[-MW] * 24, delivery=[-KG] * 24,
        )
        result = compute_unified_weight(
            metric, response, 50.0,
            scales={"tank_kg": 0.0, "grid_mw": 0.0,
                     "battery_mwh": 0.0, "delivery_kg": 4500.0},
        )
        for ch in ("tank_kg", "grid_mw", "battery_mwh"):
            self.assertEqual(result.per_channel[ch], 0.0, f"{ch} should be zero")
        self.assertNotEqual(result.per_channel["delivery_kg"], 0.0)

    def test_missing_scales_fall_back_to_defaults(self):
        """If a channel's scale is not in the custom dict, DEFAULT_SCALES used."""
        metric = _make_metric(tank=[3.0] * 24, grid=[2.0] * 24)
        response = _make_response(tank=[-KG] * 24, grid=[-MW] * 24)
        # Only override tank, grid should use default
        result = compute_unified_weight(
            metric, response, 50.0,
            scales={"tank_kg": 185.0},
        )
        self.assertEqual(result.scales_used["tank_kg"], 185.0)
        self.assertEqual(result.scales_used["grid_mw"], 5.0)


# ---------------------------------------------------------------------------
# Consistency with existing resource_response.weight function
# ---------------------------------------------------------------------------


class BackwardConsistencyTest(unittest.TestCase):
    """Unified weight matches existing two-channel response_weight() output."""

    def test_matches_resource_response_weight(self):
        """For tank+grid channels with default scales, results match."""
        from scripts.quantum_kernel.resource_response import (
            ResourceMetric,
            ResponseExcitation,
            Slot,
            response_fields,
            response_weight,
        )

        # Build a test metric
        metric = ResourceMetric(
            tank_kg=np.array([0.0, 0.0, 3.0, 3.0, 3.0, 0.0] + [0.0] * 18),
            grid_mw=np.array([0.0, 0.0, 2.0, 2.0, 2.0, 0.0] + [0.0] * 18),
        )
        # Build a test excitation
        off_slots = (Slot(0, 2),)
        on_slots: tuple = ()
        resp = response_fields(off_slots=list(off_slots), on_slots=list(on_slots))
        exc = ResponseExcitation(
            move_id="test",
            off_slots=off_slots,
            on_slots=(),
            price_benefit=100.0,
            response=resp,
            weight=0.0,
        )
        old_weight = response_weight(exc, metric)

        # Unified path
        uf_metric = UnifiedField.from_channel_arrays({
            "tank_kg": metric.tank_kg,
            "grid_mw": metric.grid_mw,
        })
        uf_response = resp  # dict[str, np.ndarray]
        result = compute_unified_weight(uf_metric, uf_response, 100.0)

        self.assertAlmostEqual(result.total, old_weight, delta=ZERO_EPS)


# ---------------------------------------------------------------------------
# Default scales consistency
# ---------------------------------------------------------------------------


class DefaultScalesTest(unittest.TestCase):
    """Frozen default scales match UFS-v1.0.0 spec."""

    def test_default_scales_match_spec(self):
        self.assertEqual(DEFAULT_SCALES["tank_kg"], 92.5)
        self.assertEqual(DEFAULT_SCALES["grid_mw"], 5.0)
        self.assertEqual(DEFAULT_SCALES["battery_mwh"], 5.0)
        self.assertEqual(DEFAULT_SCALES["delivery_kg"], 4500.0)

    def test_default_scales_are_positive(self):
        for name, scale in DEFAULT_SCALES.items():
            self.assertGreater(scale, 0.0, f"{name} scale must be positive")


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class EdgeCaseTest(unittest.TestCase):
    """Boundary conditions and degenerate inputs."""

    def test_empty_metric_and_response(self):
        """No channels → field_total = 0, total = price."""
        metric = _make_metric()  # empty
        response = _make_response()  # empty
        result = compute_unified_weight(metric, response, 99.9)
        self.assertEqual(result.total, 99.9)
        self.assertEqual(result.per_channel, {})

    def test_price_benefit_negative(self):
        """Negative price_benefit handled correctly."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(metric, response, -50.0)
        self.assertEqual(result.total, -50.0)

    def test_nearly_zero_arrays(self):
        """Very small metric and response produce near-zero relief."""
        metric = _make_metric(tank=[1e-10] * 24)
        response = _make_response(tank=[1e-10] * 24)
        result = compute_unified_weight(metric, response, 0.0)
        self.assertAlmostEqual(result.per_channel["tank_kg"], 0.0, delta=1e-8)

    def test_large_values_no_overflow(self):
        """Large but finite values do not cause overflow."""
        metric = _make_metric(tank=[1e6] * 24)
        response = _make_response(tank=[1e6] * 24)
        result = compute_unified_weight(metric, response, 0.0)
        self.assertFalse(np.isinf(result.total))
        self.assertFalse(np.isnan(result.total))

    def test_scales_used_does_not_include_missing_channels(self):
        """Only channels present in both metric and response appear in scales_used."""
        metric = _make_metric(tank=np.ones(24))  # only tank
        response = _make_response(tank=np.ones(24), grid=np.ones(24))  # tank + grid
        result = compute_unified_weight(metric, response, 0.0)
        self.assertIn("tank_kg", result.scales_used)
        self.assertNotIn("grid_mw", result.scales_used)

    def test_unified_field_with_extra_unknown_channels(self):
        """Unknown channel names get a scale of 1.0 (fallback), no crash."""
        metric = UnifiedField.from_channel_arrays(
            {"custom_x": np.ones(24), "tank_kg": np.ones(24)},
        )
        response = {"custom_x": np.ones(24) * 2, "tank_kg": np.ones(24) * 2}
        result = compute_unified_weight(metric, response, 0.0)
        self.assertIn("custom_x", result.per_channel)
        # custom_x falls back to scale 1.0
        self.assertEqual(result.scales_used.get("custom_x"), 1.0)


# ---------------------------------------------------------------------------
# Startup cost penalty
# ---------------------------------------------------------------------------


class StartupPenaltyTest(unittest.TestCase):
    """Startup-cost penalty for moves that cold-start electrolyser modules."""

    @staticmethod
    def _ref(on_hours: dict[int, set[int]] | None = None) -> dict[str, int]:
        """Build a reference_sample dict.  All modules OFF by default."""
        ref: dict[str, int] = {}
        for m in range(6):
            for h in range(24):
                ref[f"u_EL_{m}_{h}"] = 0
        if on_hours:
            for hour, modules in on_hours.items():
                for m in modules:
                    ref[f"u_EL_{m}_{hour}"] = 1
        return ref

    @staticmethod
    def _slot(mod: int, hr: int):
        """Minimal stub with .module and .hour attributes."""
        # Avoids importing effective_kernel.Slot in tests
        class _Stub:
            pass
        s = _Stub()
        s.module = mod
        s.hour = hr
        return s

    # -- unit tests for _compute_startup_penalty -------------------------------

    def test_cold_start_hour_0_always(self):
        """ON at hour 0 is always a cold start (u[-1] = 0 by LP convention)."""
        ref = self._ref()  # all OFF
        on_slots = [self._slot(0, 0)]
        penalty = _compute_startup_penalty(on_slots, ref)
        self.assertEqual(penalty, -STARTUP_COST_PER_MODULE)

    def test_cold_start_off_for_4plus_hours(self):
        """Module OFF for hours 1-4 → ON at hour 5 is a cold start."""
        # Module 0 OFF at hours 1,2,3,4
        ref = self._ref({0: {0}})  # only ON at hour 0
        on_slots = [self._slot(0, 5)]
        penalty = _compute_startup_penalty(on_slots, ref)
        self.assertEqual(penalty, -STARTUP_COST_PER_MODULE)

    def test_not_cold_start_recent_on(self):
        """Module was ON at hour 3 → ON at hour 6 is NOT a cold start."""
        ref = self._ref({3: {0}})  # module 0 ON at hour 3
        on_slots = [self._slot(0, 6)]
        penalty = _compute_startup_penalty(on_slots, ref)
        self.assertEqual(penalty, 0.0)

    def test_cold_start_early_hour_with_pre_day_off(self):
        """ON at hour 2 with hours 0-1 OFF → cold start (pre-day OFF fills gap)."""
        ref = self._ref()  # all OFF
        on_slots = [self._slot(0, 2)]
        # hours 0-1 are OFF, plus pre-day OFF → >= 4 hours
        penalty = _compute_startup_penalty(on_slots, ref)
        self.assertEqual(penalty, -STARTUP_COST_PER_MODULE)

    def test_no_on_slots_zero_penalty(self):
        """Move with only OFF slots (delete) → no startup cost."""
        ref = self._ref({0: {0}})  # module 0 ON
        on_slots: list = []
        penalty = _compute_startup_penalty(on_slots, ref)
        self.assertEqual(penalty, 0.0)

    def test_multiple_modules_cold_start(self):
        """Two modules both cold-start → penalty sums."""
        ref = self._ref()  # all OFF
        on_slots = [self._slot(0, 0), self._slot(1, 0)]
        penalty = _compute_startup_penalty(on_slots, ref)
        self.assertEqual(penalty, -2 * STARTUP_COST_PER_MODULE)

    def test_custom_cold_start_hours(self):
        """Custom cold_start_hours parameter changes threshold."""
        ref = self._ref()  # all OFF
        on_slots = [self._slot(0, 3)]
        # With cold_start_hours=2: hours 1-2 OFF → cold start
        penalty = _compute_startup_penalty(on_slots, ref, cold_start_hours=2)
        self.assertEqual(penalty, -STARTUP_COST_PER_MODULE)
        # With cold_start_hours=4: hours 0-2 OFF, pre-day fills → also cold start
        penalty2 = _compute_startup_penalty(on_slots, ref, cold_start_hours=4)
        self.assertEqual(penalty2, -STARTUP_COST_PER_MODULE)

    def test_module_on_recently_not_cold_start(self):
        """Module was ON within the cold-start window → not a cold start."""
        ref = self._ref({3: {0}, 4: {0}})  # module 0 ON at hours 3,4
        on_slots = [self._slot(0, 5)]
        # Check hours 1-4: hour 3 and 4 are ON → NOT a cold start
        penalty = _compute_startup_penalty(on_slots, ref)
        self.assertEqual(penalty, 0.0)

    # -- integration: compute_unified_weight with startup_penalty --------------

    def test_startup_penalty_in_weight_result(self):
        """startup_penalty appears in result.penalties under startup_cost key."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(
            metric, response, 100.0,
            startup_penalty=-STARTUP_COST_PER_MODULE,
        )
        self.assertIn(PENALTY_KEY_STARTUP, result.penalties)
        self.assertEqual(result.penalties[PENALTY_KEY_STARTUP], -STARTUP_COST_PER_MODULE)
        self.assertEqual(result.total, 100.0 - STARTUP_COST_PER_MODULE)

    def test_startup_penalty_zero_not_included(self):
        """Zero startup_penalty is omitted from penalties dict."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(
            metric, response, 100.0,
            startup_penalty=0.0,
        )
        self.assertNotIn(PENALTY_KEY_STARTUP, result.penalties)

    def test_startup_penalty_with_existing_penalties(self):
        """startup_penalty combines with other penalty terms."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(
            metric, response, 100.0,
            penalties={"contract_distance": -10.0},
            startup_penalty=-STARTUP_COST_PER_MODULE,
        )
        self.assertEqual(result.penalties["contract_distance"], -10.0)
        self.assertEqual(result.penalties[PENALTY_KEY_STARTUP], -STARTUP_COST_PER_MODULE)
        self.assertEqual(result.total, 100.0 - 10.0 - STARTUP_COST_PER_MODULE)

    def test_default_startup_penalty_backward_compatible(self):
        """Existing calls without startup_penalty see zero penalty."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(metric, response, 100.0)
        self.assertNotIn(PENALTY_KEY_STARTUP, result.penalties)
        self.assertEqual(result.total, 100.0)


# ---------------------------------------------------------------------------
# Price-cap parameter
# ---------------------------------------------------------------------------


class PriceCapTest(unittest.TestCase):
    """``price_cap`` clips positive price_benefit; negatives pass through."""

    def test_positive_above_cap_capped(self):
        """Positive price_benefit exceeding cap → clipped to cap."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(metric, response, 500.0, price_cap=100.0)
        self.assertEqual(result.price_benefit, 100.0)
        self.assertEqual(result.original_price_benefit, 500.0)
        self.assertEqual(result.total, 100.0)

    def test_positive_below_cap_unchanged(self):
        """Positive price_benefit below cap → unchanged."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(metric, response, 50.0, price_cap=100.0)
        self.assertEqual(result.price_benefit, 50.0)
        self.assertEqual(result.original_price_benefit, 50.0)
        self.assertEqual(result.total, 50.0)

    def test_equal_to_cap_unchanged(self):
        """Price_benefit exactly equal to cap → unchanged."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(metric, response, 100.0, price_cap=100.0)
        self.assertEqual(result.price_benefit, 100.0)
        self.assertEqual(result.total, 100.0)

    def test_negative_uncapped(self):
        """Negative price_benefit passes through uncapped regardless of cap."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(metric, response, -200.0, price_cap=100.0)
        self.assertEqual(result.price_benefit, -200.0)
        self.assertEqual(result.original_price_benefit, -200.0)
        self.assertEqual(result.total, -200.0)

    def test_negative_with_low_cap_uncapped(self):
        """Negative price_benefit stays uncapped even with a very low cap."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(metric, response, -50.0, price_cap=10.0)
        self.assertEqual(result.price_benefit, -50.0)  # uncapped
        self.assertEqual(result.total, -50.0)

    def test_default_none_backward_compat(self):
        """Default price_cap=None preserves original behavior."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(metric, response, 500.0)
        self.assertEqual(result.price_benefit, 500.0)  # unchanged
        # original_price_benefit should equal price_benefit when no cap
        self.assertEqual(result.original_price_benefit, 500.0)

    def test_cap_does_not_affect_field_relief(self):
        """Cap only affects price_benefit; field relief is unchanged."""
        metric = _make_metric(tank=[3.0] * 24)
        tank_resp = np.zeros(24)
        tank_resp[2:] = -KG
        response = _make_response(tank=tank_resp)
        result = compute_unified_weight(metric, response, 1000.0, price_cap=200.0)
        self.assertEqual(result.price_benefit, 200.0)
        self.assertGreater(result.per_channel["tank_kg"], 0.0)
        expected_total = 200.0 + sum(result.per_channel.values())
        self.assertAlmostEqual(result.total, expected_total, delta=ZERO_EPS)

    def test_original_price_benefit_in_to_dict(self):
        """to_dict includes original_price_benefit key."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(metric, response, 500.0, price_cap=100.0)
        d = result.to_dict()
        self.assertIn("original_price_benefit", d)
        self.assertEqual(d["original_price_benefit"], 500.0)

    def test_zero_price_benefit_with_cap(self):
        """price_benefit = 0 with cap → stays 0 (non-negative, not clipped below)."""
        metric = _make_metric(tank=np.zeros(24))
        response = _make_response(tank=np.zeros(24))
        result = compute_unified_weight(metric, response, 0.0, price_cap=100.0)
        self.assertEqual(result.price_benefit, 0.0)
        self.assertEqual(result.original_price_benefit, 0.0)


if __name__ == "__main__":
    unittest.main()
