"""Tests for kernel_field_bridge — Hybrid unified_field dependency bridge.

Verifies:
  - bridge re-exports _excitations_conflict from unified_field_graph
  - bridge re-exports _extract_on_hours from unified_field_graph
  - bridge re-exports _DEFAULT_TSP_LATE_HOURS from unified_field_graph
  - bridge re-exports _build_metric_unified_field from unified_field_generators
  - re-exported symbols are identical (``is``) to originals
  - _excitations_conflict behaviour: same slot-hour, same module, disjoint
  - _extract_on_hours behaviour: from on_slots, from move_id string
  - _parse_on_hours_from_move_id is also available (transitive helper)
  - _DEFAULT_TSP_LATE_HOURS has expected value
"""

import unittest

from scripts.quantum_kernel.effective_kernel import Slot
from scripts.quantum_kernel.resource_response import ResponseExcitation

# ── Bridge imports (the module under test) ───────────────────────────────
from scripts.quantum_kernel.kernel_field_bridge import (
    _excitations_conflict,
    _extract_on_hours,
    _DEFAULT_TSP_LATE_HOURS,
    _build_metric_unified_field,
    _parse_on_hours_from_move_id,
)

# ── Original sources for identity checks ─────────────────────────────────
from scripts.unified_field.unified_field_graph import (
    _excitations_conflict as _orig_excitations_conflict,
    _extract_on_hours as _orig_extract_on_hours,
    _DEFAULT_TSP_LATE_HOURS as _orig_DEFAULT_TSP_LATE_HOURS,
    _parse_on_hours_from_move_id as _orig_parse_on_hours_from_move_id,
)
from scripts.unified_field.unified_field_generators import (
    _build_metric_unified_field as _orig_build_metric_unified_field,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_exc(
    move_id: str,
    off_slots: list[tuple[int, int]],
    on_slots: list[tuple[int, int]],
    weight: float = 100.0,
) -> ResponseExcitation:
    off = tuple(Slot(m, h) for m, h in off_slots)
    on = tuple(Slot(m, h) for m, h in on_slots)
    return ResponseExcitation(
        move_id=move_id,
        off_slots=off,
        on_slots=on,
        price_benefit=weight * 0.6,
        response={},
        weight=weight,
    )


# ---------------------------------------------------------------------------
# Identity checks (bridge re-exports the SAME objects)
# ---------------------------------------------------------------------------


class IdentityTests(unittest.TestCase):
    """Verify that the bridge re-exports the identical python objects."""

    def test_excitations_conflict_is_identical(self) -> None:
        self.assertIs(_excitations_conflict, _orig_excitations_conflict)

    def test_extract_on_hours_is_identical(self) -> None:
        self.assertIs(_extract_on_hours, _orig_extract_on_hours)

    def test_default_tsp_late_hours_is_identical(self) -> None:
        self.assertIs(_DEFAULT_TSP_LATE_HOURS, _orig_DEFAULT_TSP_LATE_HOURS)

    def test_parse_on_hours_is_identical(self) -> None:
        self.assertIs(_parse_on_hours_from_move_id, _orig_parse_on_hours_from_move_id)

    def test_build_metric_unified_field_is_identical(self) -> None:
        self.assertIs(_build_metric_unified_field, _orig_build_metric_unified_field)


# ---------------------------------------------------------------------------
# Behaviour checks
# ---------------------------------------------------------------------------


class ExcitationsConflictTests(unittest.TestCase):
    """Verify _excitations_conflict from bridge behaves correctly."""

    def test_same_slot_hour_conflicts(self) -> None:
        """Two moves touching the same (module, hour) conflict."""
        a = _make_exc("a", off_slots=[(0, 10)], on_slots=[])
        b = _make_exc("b", off_slots=[(0, 10)], on_slots=[])
        self.assertTrue(_excitations_conflict(a, b))

    def test_same_module_different_hour_conflicts(self) -> None:
        """Two moves on the same module conflict even at different hours."""
        a = _make_exc("a", off_slots=[(0, 5)], on_slots=[])
        b = _make_exc("b", off_slots=[(0, 20)], on_slots=[])
        self.assertTrue(_excitations_conflict(a, b))

    def test_different_modules_no_conflict(self) -> None:
        """Moves on disjoint modules do not conflict."""
        a = _make_exc("a", off_slots=[(0, 10)], on_slots=[])
        b = _make_exc("b", off_slots=[(1, 10)], on_slots=[])
        self.assertFalse(_excitations_conflict(a, b))

    def test_mix_on_off_slots_conflict(self) -> None:
        """Conflict via on_slots vs off_slots on same module."""
        a = _make_exc("a", off_slots=[(2, 15)], on_slots=[])
        b = _make_exc("b", off_slots=[], on_slots=[(2, 14)])
        self.assertTrue(_excitations_conflict(a, b))

    def test_touched_slots_property(self) -> None:
        """Excitations with touched_slots property are handled."""
        a = _make_exc("a", off_slots=[(0, 8)], on_slots=[(0, 9)])
        b = _make_exc("b", off_slots=[(0, 8)], on_slots=[])
        self.assertTrue(_excitations_conflict(a, b))

    def test_precomputed_touched_modules(self) -> None:
        """Pre-computed touched_modules_a is used correctly."""
        a = _make_exc("a", off_slots=[(3, 5)], on_slots=[])
        b = _make_exc("b", off_slots=[(3, 6)], on_slots=[])
        self.assertTrue(_excitations_conflict(a, b, touched_modules_a={3}))


class ExtractOnHoursTests(unittest.TestCase):
    """Verify _extract_on_hours from bridge."""

    def test_from_on_slots(self) -> None:
        exc = _make_exc("x", off_slots=[(0, 0)], on_slots=[(0, 5), (1, 20), (2, 5)])
        self.assertEqual(_extract_on_hours(exc), {5, 20})

    def test_no_on_slots_empty(self) -> None:
        exc = _make_exc("x", off_slots=[(0, 0)], on_slots=[])
        self.assertEqual(_extract_on_hours(exc), set())

    def test_from_move_id_string(self) -> None:
        hours = _extract_on_hours("rr_block_m0_off0_1_2_on20_21_22")
        self.assertEqual(hours, {20, 21, 22})

    def test_plain_string_no_on_section(self) -> None:
        self.assertEqual(_extract_on_hours("no_on_here"), set())

    def test_from_object_with_move_id(self) -> None:
        """Object with move_id attribute (no on_slots) is parsed via string."""

        class FakeExc:
            move_id = "rr_x_off5_6_on10_11"

        self.assertEqual(_extract_on_hours(FakeExc()), {10, 11})


class DefaultTspLateHoursTests(unittest.TestCase):
    """Verify _DEFAULT_TSP_LATE_HOURS value."""

    def test_expected_value(self) -> None:
        self.assertEqual(_DEFAULT_TSP_LATE_HOURS, (20, 21, 22, 23))

    def test_is_tuple(self) -> None:
        self.assertIsInstance(_DEFAULT_TSP_LATE_HOURS, tuple)

    def test_all_ints(self) -> None:
        for h in _DEFAULT_TSP_LATE_HOURS:
            self.assertIsInstance(h, int)


class ParseOnHoursFromMoveIdTests(unittest.TestCase):
    """Verify _parse_on_hours_from_move_id from bridge."""

    def test_standard_pattern(self) -> None:
        self.assertEqual(
            _parse_on_hours_from_move_id("rr_block_m0_off0_1_on20_21_22"),
            {20, 21, 22},
        )

    def test_no_on_section(self) -> None:
        self.assertEqual(
            _parse_on_hours_from_move_id("rr_block_m0_off0_1_2_3"),
            set(),
        )

    def test_single_on_hour(self) -> None:
        self.assertEqual(
            _parse_on_hours_from_move_id("dc_ls1_m2_off10_on15"),
            {15},
        )

    def test_on_underscore_no_trailing(self) -> None:
        self.assertEqual(
            _parse_on_hours_from_move_id("test_on_5"),
            {5},
        )


# ---------------------------------------------------------------------------
# _build_metric_unified_field sanity (light — does not need full pipeline)
# ---------------------------------------------------------------------------


class BuildMetricUnifiedFieldTests(unittest.TestCase):
    """Verify _build_metric_unified_field from bridge is callable and returns
    a UnifiedField with expected channels."""

    def test_returns_unified_field_with_channels(self) -> None:
        """Minimal budgets should produce a UnifiedField with core channels."""
        ref = {f"el_{m}_{h}": 1 if h < 19 else 0 for m in range(6) for h in range(24)}
        budgets = {
            "prices": [88.0] * 24,
            "contract_kg": 4500.0,
            "tank_initial_kg": 2500.0,
            "tank_ceiling_kg": 5000.0,
        }
        uf = _build_metric_unified_field(ref, budgets)
        names = uf.channel_names()
        self.assertIn("tank_kg", names)
        self.assertIn("grid_mw", names)
        self.assertIn("delivery_kg", names)
        self.assertIn("feasibility_margin", names)


if __name__ == "__main__":
    unittest.main()
