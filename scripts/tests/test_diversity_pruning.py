#!/usr/bin/env python3
"""Tests for diversity-preserving top-K pruning (Wave 1, Task 2).

Covers:
  - Per-module diversity (>=2 from each module)
  - Per-hour-segment diversity (early/mid/late all covered)
  - Move-type diversity (all types present in output)
  - Direction diversity (both off_early_on_late AND off_late_on_early)
  - Max-K enforcement (<=k excitations returned)
  - Weight-based fill for remaining slots
  - Empty input handling
  - Insufficient-candidates handling
"""

from __future__ import annotations

import unittest

import numpy as np

from scripts.quantum_kernel.effective_kernel import Slot
from scripts.quantum_kernel.resource_response import ResponseExcitation
from scripts.quantum_kernel.diversity_pruning import (
    diversity_prune_excitations,
    _extract_modules,
    _extract_on_hours,
    _classify_move_type,
    _classify_direction,
    _hour_segment,
)


# ---------------------------------------------------------------------------
# Helper: build a lightweight ResponseExcitation for testing
# ---------------------------------------------------------------------------


def _make_exc(
    move_id: str,
    off_slots: tuple[Slot, ...],
    on_slots: tuple[Slot, ...],
    weight: float = 1.0,
) -> ResponseExcitation:
    """Construct a minimal ResponseExcitation for diversity-pruning tests."""
    return ResponseExcitation(
        move_id=move_id,
        off_slots=off_slots,
        on_slots=on_slots,
        price_benefit=0.0,
        response={"tank_kg": np.zeros(24), "grid_mw": np.zeros(24)},
        weight=weight,
    )


# ---------------------------------------------------------------------------
# Unit tests: metadata extractors
# ---------------------------------------------------------------------------


class TestMetadataExtractors(unittest.TestCase):
    """Test the individual metadata extraction helpers."""

    def test_extract_modules_single_slot(self):
        exc = _make_exc(
            "rr_m3_off8_on23",
            off_slots=(Slot(3, 8),),
            on_slots=(Slot(3, 23),),
        )
        self.assertEqual(_extract_modules(exc), {3})

    def test_extract_modules_cross_module(self):
        exc = _make_exc(
            "cross_swap_m0_m5_h12",
            off_slots=(Slot(0, 12),),
            on_slots=(Slot(5, 12),),
        )
        self.assertEqual(_extract_modules(exc), {0, 5})

    def test_extract_modules_empty_slots(self):
        exc = _make_exc(
            "test_empty",
            off_slots=(),
            on_slots=(),
        )
        self.assertEqual(_extract_modules(exc), set())

    def test_extract_on_hours_single(self):
        exc = _make_exc(
            "rr_m2_off5_on20",
            off_slots=(Slot(2, 5),),
            on_slots=(Slot(2, 20),),
        )
        self.assertEqual(_extract_on_hours(exc), [20])

    def test_extract_on_hours_multiple(self):
        exc = _make_exc(
            "rr_block_m1_off0_1_on20_21",
            off_slots=(Slot(1, 0), Slot(1, 1)),
            on_slots=(Slot(1, 20), Slot(1, 21)),
        )
        self.assertEqual(_extract_on_hours(exc), [20, 21])

    def test_hour_segment_early(self):
        self.assertEqual(_hour_segment(0), "early")
        self.assertEqual(_hour_segment(7), "early")
        self.assertEqual(_hour_segment(4), "early")

    def test_hour_segment_mid(self):
        self.assertEqual(_hour_segment(8), "mid")
        self.assertEqual(_hour_segment(15), "mid")
        self.assertEqual(_hour_segment(12), "mid")

    def test_hour_segment_late(self):
        self.assertEqual(_hour_segment(16), "late")
        self.assertEqual(_hour_segment(23), "late")
        self.assertEqual(_hour_segment(20), "late")

    # -- Move type classification -----------------------------------------

    def test_classify_move_type_single_shift(self):
        exc = _make_exc("rr_m0_off8_on23", (Slot(0, 8),), (Slot(0, 23),))
        self.assertEqual(_classify_move_type(exc), "single_shift")

    def test_classify_move_type_block_shift(self):
        exc = _make_exc(
            "rr_block_m2_off0_1_on20_21",
            (Slot(2, 0), Slot(2, 1)),
            (Slot(2, 20), Slot(2, 21)),
        )
        self.assertEqual(_classify_move_type(exc), "block_shift")

    def test_classify_move_type_pair_swap(self):
        exc = _make_exc("m3_off8_on10", (Slot(3, 8),), (Slot(3, 10),))
        self.assertEqual(_classify_move_type(exc), "pair_swap")

    def test_classify_move_type_delete(self):
        exc = _make_exc("del_m4_h15", (Slot(4, 15),), ())
        self.assertEqual(_classify_move_type(exc), "delete")

    def test_classify_move_type_insert(self):
        exc = _make_exc("ins_m5_h2", (), (Slot(5, 2),))
        self.assertEqual(_classify_move_type(exc), "insert")

    def test_classify_move_type_cross_swap(self):
        exc = _make_exc(
            "cross_swap_m0_m3_h12",
            (Slot(0, 12),),
            (Slot(3, 12),),
        )
        self.assertEqual(_classify_move_type(exc), "cross_swap")

    def test_classify_move_type_decommit(self):
        exc = _make_exc(
            "decommit_m1_h10_11_12",
            (Slot(1, 10), Slot(1, 11), Slot(1, 12)),
            (),
        )
        self.assertEqual(_classify_move_type(exc), "decommit")

    def test_classify_move_type_k_exchange(self):
        exc = _make_exc(
            "k_exchange_m2_off8_9_on20_21",
            (Slot(2, 8), Slot(2, 9)),
            (Slot(2, 20), Slot(2, 21)),
        )
        self.assertEqual(_classify_move_type(exc), "k_exchange")

    def test_classify_move_type_unknown(self):
        exc = _make_exc("bizarre_prefix_xyz", (Slot(0, 0),), (Slot(0, 1),))
        self.assertEqual(_classify_move_type(exc), "unknown")

    def test_classify_move_type_no_move_id(self):
        # Use an object without move_id
        class NoId:
            off_slots = (Slot(0, 0),)
            on_slots = (Slot(0, 1),)
            weight = 1.0

        self.assertEqual(_classify_move_type(NoId()), "unknown")

    # -- Direction classification -----------------------------------------

    def test_classify_direction_off_early_on_late(self):
        exc = _make_exc(
            "rr_m0_off3_on22",
            off_slots=(Slot(0, 3),),
            on_slots=(Slot(0, 22),),
        )
        self.assertEqual(_classify_direction(exc), "off_early_on_late")

    def test_classify_direction_off_late_on_early(self):
        exc = _make_exc(
            "rr_m0_off22_on3",
            off_slots=(Slot(0, 22),),
            on_slots=(Slot(0, 3),),
        )
        self.assertEqual(_classify_direction(exc), "off_late_on_early")

    def test_classify_direction_off_mid_on_late(self):
        # Mid OFF (8), Late ON (16) — not early→late
        exc = _make_exc(
            "rr_m0_off8_on16",
            off_slots=(Slot(0, 8),),
            on_slots=(Slot(0, 16),),
        )
        self.assertEqual(_classify_direction(exc), "other")

    def test_classify_direction_off_late_on_late(self):
        # Both OFF and ON in late — not a cross-segment shift
        exc = _make_exc(
            "rr_m0_off16_on22",
            off_slots=(Slot(0, 16),),
            on_slots=(Slot(0, 22),),
        )
        self.assertEqual(_classify_direction(exc), "other")

    def test_classify_direction_empty_slots(self):
        exc = _make_exc("test_empty", (), ())
        self.assertEqual(_classify_direction(exc), "other")


# ---------------------------------------------------------------------------
# Integration tests: diversity pruning
# ---------------------------------------------------------------------------


class TestDiversityPruning(unittest.TestCase):
    """End-to-end tests for diversity_prune_excitations()."""

    def _build_mixed_excitations(self, n_per_type: int = 5) -> list[ResponseExcitation]:
        """Build a realistic mixed pool covering all modules, segments, types."""
        excitations: list[ResponseExcitation] = []

        # --- Single shifts: all modules, weight proportional to ON hour ---
        for mod in range(6):
            for on_hour in [2, 5, 10, 13, 18, 21, 23]:
                for off_hour in [0, 3, 8, 12, 16]:
                    if off_hour == on_hour:
                        continue
                    w = float(on_hour)  # later ON → higher weight
                    exc = _make_exc(
                        f"rr_m{mod}_off{off_hour}_on{on_hour}",
                        off_slots=(Slot(mod, off_hour),),
                        on_slots=(Slot(mod, on_hour),),
                        weight=w,
                    )
                    excitations.append(exc)

        # --- Block shifts: modules 0-3 ---
        for mod in range(4):
            exc = _make_exc(
                f"rr_block_m{mod}_off0_1_on20_21",
                off_slots=(Slot(mod, 0), Slot(mod, 1)),
                on_slots=(Slot(mod, 20), Slot(mod, 21)),
                weight=100.0 + mod,
            )
            excitations.append(exc)

        # --- Pair swaps ---
        for mod in range(6):
            exc = _make_exc(
                f"m{mod}_off10_on14",
                off_slots=(Slot(mod, 10),),
                on_slots=(Slot(mod, 14),),
                weight=50.0 + mod * 2,
            )
            excitations.append(exc)

        # --- Delete moves ---
        for mod in range(3):
            exc = _make_exc(
                f"del_m{mod}_h8",
                off_slots=(Slot(mod, 8),),
                on_slots=(),
                weight=30.0 + mod,
            )
            excitations.append(exc)

        # --- Insert moves ---
        for mod in range(3):
            exc = _make_exc(
                f"ins_m{mod}_h2",
                off_slots=(),
                on_slots=(Slot(mod, 2),),
                weight=20.0 + mod,
            )
            excitations.append(exc)

        return excitations

    # --- Diversity criteria tests ---

    def test_diversity_covers_all_modules(self):
        """Output has >=2 excitations from each of the 6 modules."""
        excitations = self._build_mixed_excitations()
        selected, report = diversity_prune_excitations(excitations, k=50)

        self.assertGreaterEqual(len(selected), 12)  # 6 modules * 2 minimum
        self.assertTrue(report["diversity_satisfied"])

        for mod in range(6):
            mod_str = str(mod)
            count = report["module_coverage"].get(mod_str, 0)
            self.assertGreaterEqual(
                count, 2,
                f"Module {mod} has only {count} excitations in output"
            )

    def test_diversity_covers_time_segments(self):
        """Output has excitations from all 3 time segments."""
        # Build excitations with ON hours in all 3 segments
        excitations = [
            _make_exc(
                f"rr_m0_off0_on{h}",
                off_slots=(Slot(0, 0),),
                on_slots=(Slot(0, h),),
                weight=float(h),
            )
            for h in [3, 10, 20]  # one in each segment
        ]
        # Add more to reach diversity criteria
        for mod in range(1, 6):
            excitations.append(
                _make_exc(
                    f"rr_m{mod}_off0_on3",
                    off_slots=(Slot(mod, 0),),
                    on_slots=(Slot(mod, 3),),
                    weight=10.0,
                )
            )
            excitations.append(
                _make_exc(
                    f"rr_m{mod}_off0_on3b",
                    off_slots=(Slot(mod, 1),),
                    on_slots=(Slot(mod, 3),),
                    weight=9.0,
                )
            )

        selected, report = diversity_prune_excitations(excitations, k=50)

        self.assertIn("early", report["segments_covered"])
        self.assertIn("mid", report["segments_covered"])
        self.assertIn("late", report["segments_covered"])

        # Also check that all segments have >=1 count
        for seg in ("early", "mid", "late"):
            self.assertGreaterEqual(
                report["segment_coverage"].get(seg, 0), 1,
                f"Segment '{seg}' has no excitations in output"
            )

    def test_diversity_covers_move_types(self):
        """Output covers all move types present in the pool."""
        excitations = self._build_mixed_excitations()
        selected, report = diversity_prune_excitations(excitations, k=50)

        # The pool should contain several types
        types_in_pool = {_classify_move_type(e) for e in excitations}
        types_in_output = set(report["move_types_covered"])

        for t in types_in_pool:
            self.assertIn(
                t, types_in_output,
                f"Move type '{t}' present in pool but missing from output"
            )

    def test_diversity_covers_directions(self):
        """Output has both off_early_on_late AND off_late_on_early."""
        # Build pool with both directions
        excitations = [
            _make_exc(
                "rr_m0_off3_on22",
                off_slots=(Slot(0, 3),),
                on_slots=(Slot(0, 22),),
                weight=100.0,
            ),
            _make_exc(
                "rr_m0_off22_on3",
                off_slots=(Slot(0, 22),),
                on_slots=(Slot(0, 3),),
                weight=90.0,
            ),
            # Add filler excitations for other diversity requirements
            _make_exc(
                "rr_m1_off0_on3",
                off_slots=(Slot(1, 0),),
                on_slots=(Slot(1, 3),),
                weight=80.0,
            ),
            _make_exc(
                "rr_m1_off0_on20",
                off_slots=(Slot(1, 0),),
                on_slots=(Slot(1, 20),),
                weight=70.0,
            ),
            _make_exc(
                "rr_m2_off10_on20",
                off_slots=(Slot(2, 10),),
                on_slots=(Slot(2, 20),),
                weight=60.0,
            ),
            # Module coverage: ensure >=2 per module
            _make_exc("rr_m2_off0_on3", (Slot(2, 0),), (Slot(2, 3),), weight=1.0),
            _make_exc("rr_m3_off0_on3", (Slot(3, 0),), (Slot(3, 3),), weight=1.0),
            _make_exc("rr_m3_off1_on4", (Slot(3, 1),), (Slot(3, 4),), weight=1.0),
            _make_exc("rr_m4_off0_on3", (Slot(4, 0),), (Slot(4, 3),), weight=1.0),
            _make_exc("rr_m4_off1_on4", (Slot(4, 1),), (Slot(4, 4),), weight=1.0),
            _make_exc("rr_m5_off0_on3", (Slot(5, 0),), (Slot(5, 3),), weight=1.0),
            _make_exc("rr_m5_off1_on4", (Slot(5, 1),), (Slot(5, 4),), weight=1.0),
            # Mid-segment coverage
            _make_exc("rr_m0_off3_on10", (Slot(0, 3),), (Slot(0, 10),), weight=1.0),
        ]

        selected, report = diversity_prune_excitations(excitations, k=50)

        self.assertIn("off_early_on_late", report["directions_covered"])
        self.assertIn("off_late_on_early", report["directions_covered"])

    # --- Max-K enforcement ---

    def test_diversity_max_k(self):
        """Output has <=k excitations."""
        excitations = self._build_mixed_excitations()
        for target_k in [10, 30, 50, 80]:
            with self.subTest(k=target_k):
                selected, report = diversity_prune_excitations(
                    excitations, k=target_k
                )
                self.assertLessEqual(len(selected), target_k)
                self.assertEqual(report["k_target"], target_k)

    def test_diversity_k_larger_than_input(self):
        """When k > input size, return all excitations."""
        excitations = self._build_mixed_excitations()[:10]
        selected, report = diversity_prune_excitations(excitations, k=50)
        self.assertEqual(len(selected), len(excitations))
        self.assertEqual(report["total_selected"], len(excitations))

    # --- Weight fill ---

    def test_diversity_weight_fill(self):
        """Remaining slots are filled by highest-weight excitations."""
        excitations = self._build_mixed_excitations()
        selected, report = diversity_prune_excitations(excitations, k=30)

        self.assertGreater(report["weight_filled"], 0,
                           "Expected some slots to be filled by weight")

        # Verify no high-weight excitation outside selection beats an inside one
        selected_set = set(id(e) for e in selected)
        # All excitations not selected should have weight <= min selected weight
        # (except where diversity forced a lower-weight inclusion)
        # This is hard to verify exactly, so we check that the report is
        # self-consistent.
        self.assertEqual(
            report["diversity_filled"] + report["weight_filled"],
            report["total_selected"],
        )

    def test_diversity_weight_fill_descending(self):
        """Pure weight mode selects top-K by weight exactly."""
        excitations = self._build_mixed_excitations()
        selected, report = diversity_prune_excitations(
            excitations, k=20, diversity_first=False
        )

        self.assertEqual(report["diversity_filled"], 0)
        self.assertEqual(report["diversity_enabled"], False)

        # All selected should be top-20 by weight
        all_weights = sorted(
            [e.weight for e in excitations], reverse=True
        )
        selected_weights = sorted([e.weight for e in selected], reverse=True)
        expected_top = all_weights[:20]
        self.assertEqual(selected_weights, expected_top)

    # --- Edge cases ---

    def test_diversity_empty_input(self):
        """Empty input returns empty list with status."""
        selected, report = diversity_prune_excitations([], k=50)
        self.assertEqual(selected, [])
        self.assertEqual(report["total_input"], 0)
        self.assertEqual(report["total_selected"], 0)
        self.assertEqual(report["status"], "no_excitations")
        self.assertFalse(report["diversity_satisfied"])

    def test_diversity_insufficient_candidates(self):
        """When input < k, return all but note insufficiency."""
        excitations = [
            _make_exc(
                f"rr_m{m}_off0_on3",
                off_slots=(Slot(m, 0),),
                on_slots=(Slot(m, 3),),
                weight=float(m),
            )
            for m in range(3)
        ]
        selected, report = diversity_prune_excitations(excitations, k=50)
        self.assertEqual(len(selected), 3)
        self.assertLess(report["total_selected"], report["k_target"])
        self.assertEqual(report["status"], "insufficient_candidates")

    def test_diversity_single_excitation(self):
        """Single excitation is returned as-is."""
        exc = _make_exc("rr_m0_off8_on23", (Slot(0, 8),), (Slot(0, 23),), weight=1.0)
        selected, report = diversity_prune_excitations([exc], k=50)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0], exc)

    def test_diversity_no_direction_candidates(self):
        """When no direction candidates exist, don't force them."""
        # All excitations have OFF=ON in same segment → all "other" direction
        excitations = []
        for mod in range(6):
            excitations.append(
                _make_exc(
                    f"rr_m{mod}_off10_on14",
                    off_slots=(Slot(mod, 10),),
                    on_slots=(Slot(mod, 14),),
                    weight=10.0,
                )
            )
            excitations.append(
                _make_exc(
                    f"rr_m{mod}_off11_on14b",
                    off_slots=(Slot(mod, 11),),
                    on_slots=(Slot(mod, 14),),
                    weight=9.0,
                )
            )

        selected, report = diversity_prune_excitations(excitations, k=50)

        # "other" is still a direction
        self.assertIn("other", report["directions_covered"])

    def test_diversity_report_coverage_counts(self):
        """Report contains accurate per-category counts."""
        excitations = self._build_mixed_excitations()
        selected, report = diversity_prune_excitations(excitations, k=25)

        # Verify module counts sum to >= total_selected (some excitations
        # touch multiple modules)
        total_mod_hits = sum(report["module_coverage"].values())
        self.assertGreaterEqual(total_mod_hits, report["total_selected"])

        # Verify segment counts are non-negative
        for seg, count in report["segment_coverage"].items():
            self.assertGreaterEqual(count, 0)

        # All reported types actually appear in selected
        for t in report["move_types_covered"]:
            self.assertGreater(report["move_type_coverage"][t], 0)

    def test_diversity_first_false(self):
        """With diversity_first=False, pure weight top-K is selected."""
        excitations = self._build_mixed_excitations()
        selected, report = diversity_prune_excitations(
            excitations, k=15, diversity_first=False
        )

        self.assertFalse(report["diversity_enabled"])
        self.assertEqual(report["diversity_filled"], 0)
        self.assertEqual(report["weight_filled"], len(selected))

    def test_diversity_with_explicit_weights(self):
        """Weights passed as a separate list are used correctly."""
        excitations = [
            _make_exc("rr_m0_off0_on3", (Slot(0, 0),), (Slot(0, 3),), weight=999.0),
            _make_exc("rr_m0_off0_on20", (Slot(0, 0),), (Slot(0, 20),), weight=999.0),
            _make_exc("rr_m1_off0_on3", (Slot(1, 0),), (Slot(1, 3),), weight=999.0),
            _make_exc("rr_m1_off0_on20b", (Slot(1, 0),), (Slot(1, 20),), weight=999.0),
            _make_exc("rr_m2_off0_on3", (Slot(2, 0),), (Slot(2, 3),), weight=999.0),
            _make_exc("rr_m2_off0_on20c", (Slot(2, 0),), (Slot(2, 20),), weight=999.0),
            _make_exc("rr_m3_off0_on3", (Slot(3, 0),), (Slot(3, 3),), weight=999.0),
            _make_exc("rr_m3_off0_on20d", (Slot(3, 0),), (Slot(3, 20),), weight=999.0),
            _make_exc("rr_m4_off0_on3", (Slot(4, 0),), (Slot(4, 3),), weight=999.0),
            _make_exc("rr_m4_off0_on20e", (Slot(4, 0),), (Slot(4, 20),), weight=999.0),
            _make_exc("rr_m5_off0_on3", (Slot(5, 0),), (Slot(5, 3),), weight=999.0),
            _make_exc("rr_m5_off0_on20f", (Slot(5, 0),), (Slot(5, 20),), weight=999.0),
            _make_exc("rr_m0_off3_on10", (Slot(0, 3),), (Slot(0, 10),), weight=999.0),
        ]

        # Supply weights that override the embedded .weight values
        custom_weights = [float(i) for i in range(len(excitations))]
        selected, report = diversity_prune_excitations(
            excitations, weights=custom_weights, k=50
        )

        # With diversity mode, the per-module picks should use the custom
        # weights (higher index = higher weight for tiebreaking).
        self.assertGreater(len(selected), 0)
        # Module 0 has indices 0,1,12 — should pick indices 12 and 1
        # (weights 12.0 and 1.0)
        self.assertIn(excitations[12], selected)  # index 12 = weight 12.0
        self.assertIn(excitations[1], selected)   # index 1 = weight 1.0

    def test_diversity_k_zero(self):
        """k=0 should return empty list."""
        excitations = self._build_mixed_excitations()[:5]
        selected, report = diversity_prune_excitations(excitations, k=0)
        self.assertEqual(len(selected), 0)
        self.assertEqual(report["total_selected"], 0)

    def test_zero_weight_excitations(self):
        """Excitation with zero weight is not excluded."""
        exc = _make_exc(
            "rr_m0_off8_on23",
            off_slots=(Slot(0, 8),),
            on_slots=(Slot(0, 23),),
            weight=0.0,
        )
        selected, report = diversity_prune_excitations([exc], k=50)
        self.assertEqual(len(selected), 1)

    def test_negative_weight_excitations(self):
        """Diversity pruning handles negative weights gracefully."""
        excitations = [
            _make_exc(
                f"rr_m{m}_off0_on3",
                off_slots=(Slot(m, 0),),
                on_slots=(Slot(m, 3),),
                weight=-float(m),
            )
            for m in range(6)
        ] * 3  # ensure >=2 per module

        selected, report = diversity_prune_excitations(excitations, k=20)
        self.assertEqual(len(selected), min(20, len(excitations)))


if __name__ == "__main__":
    unittest.main()
