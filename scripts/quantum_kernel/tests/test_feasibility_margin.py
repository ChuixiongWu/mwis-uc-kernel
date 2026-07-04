#!/usr/bin/env python3
"""Unit tests for feasibility_margin scoring channel.

Tests the per-move marginal contribution to contract feasibility:
  - ON move below floor → positive margin
  - OFF move below floor → negative margin
  - ON move above floor → near-zero margin
  - Integration through compute_unified_weight() via the relief formula
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Ensure quantum_kernel is importable
THIS_DIR = Path(__file__).resolve().parent
KERNEL_DIR = THIS_DIR.parent
OUR_WORK = KERNEL_DIR.parent
for path in (KERNEL_DIR, OUR_WORK):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.quantum_kernel.feasibility_margin import (
    CONTRACT_FLOOR_HOURS,
    T_HOURS,
    build_feasibility_metric,
    build_feasibility_response,
    compute_feasibility_margin,
    count_module_hours,
)
from scripts.quantum_kernel.unified_field_weight import (
    DEFAULT_SCALES,
    compute_unified_weight,
)


# ═════════════════════════════════════════════════════════════════════════════
# Lightweight Slot stand-in (avoids effective_kernel.Slot import weight)
# ═════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class MockSlot:
    module: int
    hour: int


# ═════════════════════════════════════════════════════════════════════════════
# reference_sample builders
# ═════════════════════════════════════════════════════════════════════════════


def _make_ref(total_on: int, n_modules: int = 6, n_hours: int = 24) -> dict[str, int]:
    """Build a reference_sample with exactly *total_on* module-hours ON.

    Fills hours from h=0 forward across modules to reach the target count.
    Hours beyond *total_on* are OFF.
    """
    sample: dict[str, int] = {}
    placed = 0
    for h in range(n_hours):
        for m in range(n_modules):
            key = f"u_EL_{m}_{h}"
            val = 1 if placed < total_on else 0
            sample[key] = val
            placed += val
    return sample


# ═════════════════════════════════════════════════════════════════════════════
# compute_feasibility_margin — scalar tests
# ═════════════════════════════════════════════════════════════════════════════


class TestComputeFeasibilityMarginScalar(unittest.TestCase):
    """Core scalar function — sign and magnitude checks."""

    def test_on_move_below_floor_positive(self):
        """ON move when reference is 30 (<49) → positive contribution."""
        on = [MockSlot(0, 5), MockSlot(0, 6)]   # +2 module-hours
        off: list = []
        margin = compute_feasibility_margin(on, off, reference_module_hours=30)
        assert margin > 0, f"ON below floor should be positive, got {margin}"
        # Deficit = 49-30=19, delta=2, margin = 19*2/49 = 38/49 ≈ 0.7755
        assert abs(margin - 38.0 / 49.0) < 1e-12

    def test_off_move_below_floor_negative(self):
        """OFF move when reference is 30 → negative contribution."""
        off = [MockSlot(2, 10), MockSlot(2, 11)]  # -2 module-hours
        on: list = []
        margin = compute_feasibility_margin(on, off, reference_module_hours=30)
        assert margin < 0, f"OFF below floor should be negative, got {margin}"
        assert abs(margin + 38.0 / 49.0) < 1e-12

    def test_on_move_above_floor_near_zero(self):
        """ON move when reference is 60 (>>49) → zero contribution."""
        on = [MockSlot(3, 5)]
        off: list = []
        margin = compute_feasibility_margin(on, off, reference_module_hours=60)
        assert margin == 0.0, f"ON above floor should be zero, got {margin}"

    def test_off_move_above_floor_stays_above_zero(self):
        """OFF move at ref=60, delta=-2 → still above 49 → zero."""
        off = [MockSlot(4, 10), MockSlot(4, 11)]
        on: list = []
        margin = compute_feasibility_margin(on, off, reference_module_hours=60)
        assert margin == 0.0

    def test_zero_delta_zero_margin(self):
        """No net change (equal ON and OFF) → zero margin regardless of floor."""
        on = [MockSlot(1, 3)]
        off = [MockSlot(1, 7)]
        margin = compute_feasibility_margin(on, off, reference_module_hours=10)
        assert margin == 0.0

    def test_at_exact_floor_zero_margin(self):
        """Reference exactly at 49 → deficit=0 → zero margin."""
        on = [MockSlot(5, 5)]
        off: list = []
        margin = compute_feasibility_margin(on, off, reference_module_hours=49)
        assert margin == 0.0

    def test_deep_deficit_large_positive(self):
        """Reference=0 (all OFF) → max deficit → max positive contribution."""
        on = [MockSlot(0, h) for h in range(6)]  # +6 module-hours
        off: list = []
        margin = compute_feasibility_margin(on, off, reference_module_hours=0)
        # deficit=49, delta=6 → 49*6/49 = 6.0
        assert abs(margin - 6.0) < 1e-12


# ═════════════════════════════════════════════════════════════════════════════
# count_module_hours
# ═════════════════════════════════════════════════════════════════════════════


class TestCountModuleHours(unittest.TestCase):
    def test_empty_sample_zero(self):
        sample = _make_ref(0)
        assert count_module_hours(sample) == 0

    def test_half_on(self):
        sample = _make_ref(72)  # half of 6*24=144
        assert count_module_hours(sample) == 72

    def test_all_on(self):
        sample = _make_ref(144)
        assert count_module_hours(sample) == 144


# ═════════════════════════════════════════════════════════════════════════════
# build_feasibility_metric / build_feasibility_response
# ═════════════════════════════════════════════════════════════════════════════


class TestMetricResponseBuilders(unittest.TestCase):
    def test_metric_below_floor_uniform_negative(self):
        metric = build_feasibility_metric(30, contract_floor_hours=49)
        assert metric.shape == (T_HOURS,)
        # Deficit = 19 → uniform -19
        assert np.allclose(metric, -19.0)

    def test_metric_above_floor_uniform_zero(self):
        metric = build_feasibility_metric(60, contract_floor_hours=49)
        assert np.allclose(metric, 0.0)

    def test_response_on_slots(self):
        on = [MockSlot(0, 2), MockSlot(1, 4)]
        off: list = []
        resp = build_feasibility_response(on, off)
        assert resp[2] == 1.0
        assert resp[4] == 1.0
        assert resp.sum() == 2.0

    def test_response_off_slots(self):
        on: list = []
        off = [MockSlot(3, 7), MockSlot(3, 8)]
        resp = build_feasibility_response(on, off)
        assert resp[7] == -1.0
        assert resp[8] == -1.0
        assert resp.sum() == -2.0

    def test_response_mixed(self):
        on = [MockSlot(0, 1), MockSlot(0, 1)]  # same hour, different module
        off = [MockSlot(2, 10)]
        resp = build_feasibility_response(on, off)
        assert resp[1] == 2.0
        assert resp[10] == -1.0
        assert resp.sum() == 1.0


# ═════════════════════════════════════════════════════════════════════════════
# Integration: compute_unified_weight with feasibility_margin channel
# ═════════════════════════════════════════════════════════════════════════════


class TestIntegrationWithUnifiedWeight(unittest.TestCase):
    """Verify that the feasibility_margin channel flows through
    compute_unified_weight() and produces the correct signed contribution."""

    def test_on_below_floor_gives_positive_channel_contribution(self):
        """ON move + reference below floor → positive feasibility_margin in result."""
        # Reference: 30 module-hours ON (below 49)
        metric = {
            "feasibility_margin": build_feasibility_metric(30),
        }
        on = [MockSlot(0, 5), MockSlot(0, 6)]
        off: list = []
        response = {
            "feasibility_margin": build_feasibility_response(on, off),
        }

        result = compute_unified_weight(metric, response, price_benefit=100.0)

        assert "feasibility_margin" in result.per_channel
        fm = result.per_channel["feasibility_margin"]
        assert fm > 0, f"Expected positive margin, got {fm}"
        # deficit=19, delta=+2, scale=49 → relief = 19*2/49 = 38/49
        expected = 38.0 / 49.0
        assert abs(fm - expected) < 1e-12

    def test_off_below_floor_gives_negative_channel_contribution(self):
        """OFF move + reference below floor → negative feasibility_margin."""
        metric = {
            "feasibility_margin": build_feasibility_metric(25),
        }
        off = [MockSlot(1, 3), MockSlot(1, 4)]
        on: list = []
        response = {
            "feasibility_margin": build_feasibility_response(on, off),
        }

        result = compute_unified_weight(metric, response, price_benefit=50.0)

        fm = result.per_channel["feasibility_margin"]
        assert fm < 0, f"Expected negative margin, got {fm}"
        # deficit=24, delta=-2, scale=49 → relief = 24*(-2)/49 = -48/49
        expected = -48.0 / 49.0
        assert abs(fm - expected) < 1e-12

    def test_above_floor_gives_zero_contribution(self):
        """Reference above floor → feasibility_margin = 0 regardless of move."""
        metric = {
            "feasibility_margin": build_feasibility_metric(70),
        }
        on = [MockSlot(2, 10)]
        off = [MockSlot(2, 12)]
        response = {
            "feasibility_margin": build_feasibility_response(on, off),
        }

        result = compute_unified_weight(metric, response, price_benefit=200.0)

        fm = result.per_channel.get("feasibility_margin", 0.0)
        assert abs(fm) < 1e-12

    def test_scale_in_dedault_scales(self):
        """feasibility_margin scale is present in DEFAULT_SCALES."""
        assert "feasibility_margin" in DEFAULT_SCALES
        assert DEFAULT_SCALES["feasibility_margin"] == 49.0

    def test_channel_adds_to_total_weight(self):
        """The channel contribution affects result.total (not just per_channel)."""
        metric = {
            "feasibility_margin": build_feasibility_metric(20),
        }
        on = [MockSlot(3, 10)]
        off: list = []
        response = {
            "feasibility_margin": build_feasibility_response(on, off),
        }

        result = compute_unified_weight(metric, response, price_benefit=10.0)

        # field_total should include the positive feasibility_margin
        assert result.field_total > 0
        assert result.total > result.price_benefit
        self.assertAlmostEqual(result.total, result.price_benefit + result.field_total, places=12)
