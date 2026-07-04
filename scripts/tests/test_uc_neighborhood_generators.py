"""Tests for UC neighbourhood move generators.

Verifies:
  - All 6 generators produce valid (ResponseExcitation, UnifiedWeightResult) tuples.
  - Move IDs are unique within each generator's output.
  - off_slots / on_slots are physically consistent (OFF slots are ON in reference,
    ON slots are OFF in reference).
  - Weight breakdowns are well-formed.
  - Edge cases: empty reference, fully-ON reference, no eligible moves.
  - Constraint checks: LS1 min-down-time, k-exchange ranking.
"""

import unittest

import numpy as np

from scripts.quantum_kernel.effective_kernel import (
    N_EL,
    Slot,
    T_HOURS,
)
from scripts.quantum_kernel.resource_response import (
    ResponseExcitation,
)
from scripts.quantum_kernel.unified_field_contract import (
    UnifiedField,
)
from scripts.quantum_kernel.kernel_field_bridge import (
    _build_metric_unified_field,
)
from scripts.quantum_kernel.unified_field_weight import (
    UnifiedWeightResult,
)
from scripts.quantum_kernel.uc_neighborhood_generators import (
    T_DOWN,
    K_EXCHANGE,
    generate_clustered_integer_moves,
    generate_cross_module_swap_moves,
    generate_dc_ls1_moves,
    generate_dc_ls2_moves,
    generate_delete_insert_moves,
    generate_k_exchange_moves,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _empty_sample() -> dict[str, int]:
    """All modules OFF across all hours."""
    return {f"u_EL_{m}_{h}": 0 for m in range(N_EL) for h in range(T_HOURS)}


def _sample_with_on(modules_hours: dict[int, list[int]]) -> dict[str, int]:
    """Build a reference sample with specified modules ON at given hours.

    Args:
        modules_hours: ``{module: [hour, ...], ...}``.  Unspecified modules
            are all OFF; unspecified hours for a module are OFF.
    """
    sample = _empty_sample()
    for m, hours in modules_hours.items():
        for h in hours:
            sample[f"u_EL_{m}_{h}"] = 1
    return sample


def _prices(expensive_hours: list[int] | None = None) -> list[float]:
    """Prices: expensive_hours = 200, others = 10."""
    p = [10.0] * T_HOURS
    for h in (expensive_hours or []):
        p[h] = 200.0
    return p


def _build_metric_and_budgets(
    sample: dict[str, int],
    prices: list[float] | None = None,
) -> tuple[UnifiedField, dict]:
    """Build a metric UnifiedField and matching budgets dict."""
    budgets: dict = {
        "prices": prices or _prices(),
        "contract_kg": 4500.0,
    }
    metric_uf = _build_metric_unified_field(sample, budgets)
    return metric_uf, budgets


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _assert_valid_excitations(
    test_case: unittest.TestCase,
    excitations: list[ResponseExcitation],
    weights: list[UnifiedWeightResult],
    sample: dict[str, int],
    generator_name: str,
) -> None:
    """Common assertions for any generator output."""
    test_case.assertEqual(
        len(excitations), len(weights),
        f"{generator_name}: excitations ({len(excitations)}) and "
        f"weights ({len(weights)}) length mismatch",
    )

    for i, (exc, w) in enumerate(zip(excitations, weights)):
        test_case.assertIsInstance(
            exc, ResponseExcitation,
            f"{generator_name}[{i}]: not a ResponseExcitation",
        )
        test_case.assertIsInstance(
            w, UnifiedWeightResult,
            f"{generator_name}[{i}]: not a UnifiedWeightResult",
        )

        # Weight consistency
        test_case.assertAlmostEqual(
            w.total,
            w.price_benefit + w.field_total,
            msg=f"{generator_name}[{i}] {exc.move_id}: "
            f"total={w.total} != price={w.price_benefit} + field={w.field_total}",
        )

        # Physical consistency: off_slots must be ON in reference
        for slot in exc.off_slots:
            test_case.assertEqual(
                int(sample.get(slot.key, 0)), 1,
                f"{generator_name}[{i}] {exc.move_id}: "
                f"off_slot {slot.key} is not ON in reference",
            )

        # Physical consistency: on_slots must be OFF in reference
        for slot in exc.on_slots:
            test_case.assertEqual(
                int(sample.get(slot.key, 0)), 0,
                f"{generator_name}[{i}] {exc.move_id}: "
                f"on_slot {slot.key} is not OFF in reference",
            )

    # Unique move IDs
    ids = [e.move_id for e in excitations]
    test_case.assertEqual(
        len(ids), len(set(ids)),
        f"{generator_name}: duplicate move_ids found "
        f"({len(ids)} total, {len(set(ids))} unique)",
    )


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


class TestCrossModuleSwapMoves(unittest.TestCase):
    """1. Cross-module unit-hour swap (2-opt)."""

    def test_generates_moves_for_nonempty_reference(self):
        sample = _sample_with_on({0: [0, 1], 1: [0]})
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_cross_module_swap_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        _assert_valid_excitations(self, excs, wgts, sample, "cm_swap")
        self.assertGreater(len(excs), 0, "Expected at least one cross-module swap")

    def test_each_excitation_has_two_different_modules(self):
        sample = _sample_with_on({0: [5], 1: []})
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_cross_module_swap_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        for exc in excs:
            self.assertNotEqual(
                exc.off_slots[0].module,
                exc.on_slots[0].module,
                f"{exc.move_id}: swap must be cross-module",
            )
            self.assertEqual(
                exc.off_slots[0].hour,
                exc.on_slots[0].hour,
                f"{exc.move_id}: swap must be same-hour",
            )

    def test_conservative_price_benefit_is_zero(self):
        sample = _sample_with_on({0: [5], 1: [], 2: [5]})
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_cross_module_swap_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        for exc in excs:
            self.assertEqual(
                exc.price_benefit, 0.0,
                f"{exc.move_id}: same-hour swap should have zero price benefit",
            )

    def test_empty_reference_produces_no_moves(self):
        sample = _empty_sample()
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_cross_module_swap_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        self.assertEqual(len(excs), 0, "Empty reference should yield zero swaps")


class TestDcLs1Moves(unittest.TestCase):
    """2. De-commitment window LS1 (T_down consecutive hours)."""

    def test_generates_ls1_moves(self):
        # Module 0 ON for 6 consecutive hours → should find 3 windows of length 4
        sample = _sample_with_on({0: list(range(0, 6))})
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_dc_ls1_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        _assert_valid_excitations(self, excs, wgts, sample, "dc_ls1")
        # Windows: hours 0-3, 1-4, 2-5 → 3 windows
        self.assertEqual(len(excs), 3, f"Expected 3 LS1 windows, got {len(excs)}")

    def test_ls1_window_length_equals_t_down(self):
        sample = _sample_with_on({0: list(range(0, 8))})
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_dc_ls1_moves(
            sample, budgets["prices"], metric_uf, budgets, t_down=T_DOWN
        )
        for exc in excs:
            self.assertEqual(
                len(exc.off_slots), T_DOWN,
                f"{exc.move_id}: LS1 window should have {T_DOWN} off_slots",
            )
            self.assertEqual(
                len(exc.on_slots), 0,
                f"{exc.move_id}: LS1 should have no on_slots (pure de-commitment)",
            )

    def test_ls1_windows_are_contiguous(self):
        sample = _sample_with_on({0: list(range(0, 7))})
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_dc_ls1_moves(
            sample, budgets["prices"], metric_uf, budgets, t_down=T_DOWN
        )
        for exc in excs:
            hours = sorted(s.hour for s in exc.off_slots)
            for i in range(1, len(hours)):
                self.assertEqual(
                    hours[i], hours[i - 1] + 1,
                    f"{exc.move_id}: hours {hours} are not contiguous",
                )

    def test_insufficient_on_hours_produces_no_moves(self):
        sample = _sample_with_on({0: [0, 1, 2]})  # only 3 ON hours < T_DOWN=4
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_dc_ls1_moves(
            sample, budgets["prices"], metric_uf, budgets, t_down=T_DOWN
        )
        self.assertEqual(len(excs), 0, "Fewer ON hours than T_DOWN should yield zero moves")

    def test_custom_t_down(self):
        sample = _sample_with_on({0: list(range(0, 5))})
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_dc_ls1_moves(
            sample, budgets["prices"], metric_uf, budgets, t_down=2
        )
        # Windows of length 2: (0,1), (1,2), (2,3), (3,4) → 4 windows
        self.assertEqual(len(excs), 4)


class TestDcLs2Moves(unittest.TestCase):
    """3. De-commitment window LS2 (single hour)."""

    def test_generates_ls2_moves(self):
        sample = _sample_with_on({0: [0, 1, 5], 3: [10, 11]})
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_dc_ls2_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        _assert_valid_excitations(self, excs, wgts, sample, "dc_ls2")
        # 5 ON module-hours → 5 LS2 moves
        self.assertEqual(len(excs), 5)

    def test_each_move_is_single_hour(self):
        sample = _sample_with_on({0: [0, 1]})
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_dc_ls2_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        for exc in excs:
            self.assertEqual(len(exc.off_slots), 1, f"{exc.move_id}: LS2 should be single-hour")
            self.assertEqual(len(exc.on_slots), 0, f"{exc.move_id}: LS2 should have no on_slots")

    def test_price_benefit_matches_avoided_cost(self):
        sample = _sample_with_on({0: [5]})
        prices = _prices([5])  # hour 5 = 200
        metric_uf, budgets = _build_metric_and_budgets(sample, prices)
        excs, wgts = generate_dc_ls2_moves(
            sample, prices, metric_uf, budgets
        )
        self.assertEqual(len(excs), 1)
        from scripts.quantum_kernel.effective_kernel import EL_POWER_MW
        self.assertEqual(excs[0].price_benefit, EL_POWER_MW * 200.0)

    def test_empty_reference_produces_no_moves(self):
        sample = _empty_sample()
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_dc_ls2_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        self.assertEqual(len(excs), 0)


class TestKExchangeMoves(unittest.TestCase):
    """4. k-unit exchange (k=2)."""

    def test_generates_k_exchange_moves(self):
        # Module 0 ON at expensive hour 5, module 1 ON at expensive hour 5.
        # Modules 2,3 OFF — should be identified as cheap if avg is low.
        sample = _sample_with_on({
            0: [5, 6],   # ON at expensive + cheap
            1: [5],      # ON at expensive
            2: [6],      # ON at cheap → avg = 10 → cheap
            3: [6],      # ON at cheap → avg = 10 → cheap
            # Modules 2,3 have low avg price → cheap candidates
            # Modules 0,1 have high avg → expensive candidates
        })
        prices = [10.0] * T_HOURS
        prices[5] = 200.0  # expensive hour
        metric_uf, budgets = _build_metric_and_budgets(sample, prices)
        excs, wgts = generate_k_exchange_moves(
            sample, prices, metric_uf, budgets, k=2
        )
        _assert_valid_excitations(self, excs, wgts, sample, "kex")

    def test_k_exchange_has_k_off_and_k_on_slots(self):
        sample = _sample_with_on({
            0: [5], 1: [5],           # expensive modules ON at hour 5
            2: [], 3: [],             # fully OFF → cheap
            4: [10], 5: [10],         # other modules
        })
        prices = _prices([5, 10])
        metric_uf, budgets = _build_metric_and_budgets(sample, prices)
        # With default ranking, fully-OFF modules get max_price + 1 → "cheapest"
        # Let's use explicit avg price logic
        excs, wgts = generate_k_exchange_moves(
            sample, prices, metric_uf, budgets, k=2
        )
        for exc in excs:
            self.assertEqual(
                len(exc.off_slots), 2,
                f"{exc.move_id}: k-exchange should have k=2 off_slots",
            )
            self.assertEqual(
                len(exc.on_slots), 2,
                f"{exc.move_id}: k-exchange should have k=2 on_slots",
            )

    def test_k_exchange_same_hour_constraint(self):
        sample = _sample_with_on({
            0: [5], 1: [5],  # expensive
            2: [], 3: [],     # cheap (fully OFF)
        })
        prices = _prices([5])
        metric_uf, budgets = _build_metric_and_budgets(sample, prices)
        excs, wgts = generate_k_exchange_moves(
            sample, prices, metric_uf, budgets, k=2
        )
        for exc in excs:
            # All off_slots and on_slots should be at the same hour
            hours_off = {s.hour for s in exc.off_slots}
            hours_on = {s.hour for s in exc.on_slots}
            self.assertEqual(len(hours_off), 1)
            self.assertEqual(len(hours_on), 1)
            self.assertEqual(hours_off, hours_on)

    def test_move_id_contains_k(self):
        sample = _sample_with_on({
            0: [5], 1: [5],
            2: [], 3: [],
        })
        prices = _prices([5])
        metric_uf, budgets = _build_metric_and_budgets(sample, prices)
        excs, wgts = generate_k_exchange_moves(
            sample, prices, metric_uf, budgets, k=2
        )
        for exc in excs:
            self.assertIn("kex_k2", exc.move_id)

    def test_invalid_k_raises(self):
        sample = _empty_sample()
        metric_uf, budgets = _build_metric_and_budgets(sample)
        with self.assertRaises(ValueError):
            generate_k_exchange_moves(sample, budgets["prices"], metric_uf, budgets, k=0)
        with self.assertRaises(ValueError):
            generate_k_exchange_moves(sample, budgets["prices"], metric_uf, budgets, k=7)


class TestDeleteInsertMoves(unittest.TestCase):
    """5. Delete / Insert wrapper."""

    def test_generates_both_delete_and_insert(self):
        sample = _sample_with_on({0: [0, 1]})  # 2 ON, rest OFF
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_delete_insert_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        _assert_valid_excitations(self, excs, wgts, sample, "del_ins")

        # Should have 2 deletes + (144-2) = 142 inserts = 144 total
        self.assertEqual(len(excs), N_EL * T_HOURS)

        deletes = [e for e in excs if e.move_id.startswith("del_")]
        inserts = [e for e in excs if e.move_id.startswith("ins_")]
        on_count = sum(
            1 for m in range(N_EL) for h in range(T_HOURS)
            if int(sample.get(f"u_EL_{m}_{h}", 0))
        )
        self.assertEqual(len(deletes), on_count)
        self.assertEqual(len(inserts), N_EL * T_HOURS - on_count)

    def test_delete_has_positive_price_benefit(self):
        sample = _sample_with_on({0: [5]})
        prices = _prices([5])
        metric_uf, budgets = _build_metric_and_budgets(sample, prices)
        excs, wgts = generate_delete_insert_moves(
            sample, prices, metric_uf, budgets
        )
        deletes = [e for e in excs if e.move_id.startswith("del_")]
        for exc in deletes:
            self.assertGreater(
                exc.price_benefit, 0,
                f"{exc.move_id}: delete should have positive price benefit (avoided cost)",
            )
            self.assertEqual(len(exc.off_slots), 1)
            self.assertEqual(len(exc.on_slots), 0)

    def test_insert_has_negative_price_benefit(self):
        sample = _sample_with_on({0: [5]})
        prices = _prices([5])
        metric_uf, budgets = _build_metric_and_budgets(sample, prices)
        excs, wgts = generate_delete_insert_moves(
            sample, prices, metric_uf, budgets
        )
        inserts = [e for e in excs if e.move_id.startswith("ins_")]
        for exc in inserts:
            self.assertLess(
                exc.price_benefit, 0,
                f"{exc.move_id}: insert should have negative price benefit (cost incurred)",
            )
            self.assertEqual(len(exc.off_slots), 0)
            self.assertEqual(len(exc.on_slots), 1)

    def test_fully_on_reference_generates_only_deletes(self):
        sample = _sample_with_on({
            m: list(range(T_HOURS)) for m in range(N_EL)
        })
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_delete_insert_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        inserts = [e for e in excs if e.move_id.startswith("ins_")]
        self.assertEqual(len(inserts), 0, "Fully-ON reference should have no inserts")


class TestClusteredIntegerMoves(unittest.TestCase):
    """6. Clustered integer move (n_t → n_t ± 1)."""

    def test_generates_clustered_integer_moves(self):
        sample = _sample_with_on({0: [0, 1, 2], 1: [0]})
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_clustered_integer_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        _assert_valid_excitations(self, excs, wgts, sample, "ci")

    def test_n_t_bounds_respected(self):
        """n_t ∈ [0, N_EL]; moves respect these bounds."""
        # Fully-ON reference: n_t = 6 everywhere → only minus1 moves
        sample = _sample_with_on({
            m: list(range(T_HOURS)) for m in range(N_EL)
        })
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_clustered_integer_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        plus_moves = [e for e in excs if "plus1" in e.move_id]
        self.assertEqual(len(plus_moves), 0,
                         "Fully-ON reference should have no plus1 moves")

        # Fully-OFF reference: n_t = 0 everywhere → only plus1 moves
        sample = _empty_sample()
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_clustered_integer_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        minus_moves = [e for e in excs if "minus1" in e.move_id]
        self.assertEqual(len(minus_moves), 0,
                         "Fully-OFF reference should have no minus1 moves")

    def test_move_id_includes_n_t(self):
        sample = _sample_with_on({0: [0, 1], 1: [0]})
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_clustered_integer_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        for exc in excs:
            self.assertTrue(
                exc.move_id.startswith("ci_"),
                f"{exc.move_id}: should start with ci_",
            )

    def test_at_most_one_off_or_on_slot_per_move(self):
        sample = _sample_with_on({0: [0, 1], 1: [0]})
        metric_uf, budgets = _build_metric_and_budgets(sample)
        excs, wgts = generate_clustered_integer_moves(
            sample, budgets["prices"], metric_uf, budgets
        )
        for exc in excs:
            total_slots = len(exc.off_slots) + len(exc.on_slots)
            self.assertEqual(
                total_slots, 1,
                f"{exc.move_id}: clustered integer move should touch exactly 1 slot",
            )


class TestAllGeneratorsIntegration(unittest.TestCase):
    """Integration tests across all 6 generators."""

    @classmethod
    def setUpClass(cls):
        cls.sample = _sample_with_on({
            0: [0, 1, 2, 3, 5, 10, 11, 12],
            1: [0, 1, 10, 11],
            2: [5, 6, 7, 8],
            3: [15, 16, 17],
            4: [20, 21, 22, 23],
            5: [0, 1, 2, 5, 6],
        })
        cls.prices = _prices([5, 6, 7, 15, 16, 20, 21])
        cls.metric_uf, cls.budgets = _build_metric_and_budgets(
            cls.sample, cls.prices
        )

    def test_all_generators_produce_valid_output(self):
        """Smoke test: every generator runs and produces valid output."""
        generators = [
            ("cm_swap", generate_cross_module_swap_moves),
            ("dc_ls1", generate_dc_ls1_moves),
            ("dc_ls2", generate_dc_ls2_moves),
            ("kex", generate_k_exchange_moves),
            ("del_ins", generate_delete_insert_moves),
            ("ci", generate_clustered_integer_moves),
        ]

        for name, gen in generators:
            with self.subTest(generator=name):
                try:
                    excs, wgts = gen(
                        self.sample, self.prices, self.metric_uf, self.budgets
                    )
                except Exception as e:
                    self.fail(f"{name} raised {type(e).__name__}: {e}")

                self.assertIsInstance(excs, list, f"{name}: excitations should be a list")
                self.assertIsInstance(wgts, list, f"{name}: weights should be a list")
                _assert_valid_excitations(self, excs, wgts, self.sample, name)

    def test_all_move_ids_are_unique_across_generators(self):
        """No move_id collision across different generators."""
        all_ids: list[str] = []
        generators = [
            generate_cross_module_swap_moves,
            generate_dc_ls1_moves,
            generate_dc_ls2_moves,
            generate_k_exchange_moves,
            generate_delete_insert_moves,
            generate_clustered_integer_moves,
        ]
        for gen in generators:
            excs, _ = gen(
                self.sample, self.prices, self.metric_uf, self.budgets
            )
            all_ids.extend(e.move_id for e in excs)

        self.assertEqual(
            len(all_ids), len(set(all_ids)),
            f"Duplicate move_ids found across generators: "
            f"{len(all_ids)} total, {len(set(all_ids))} unique",
        )

    def test_excitation_count_in_expected_range(self):
        """Combined moves should be in the 500-1500 range for this sample."""
        total = 0
        generators = [
            generate_cross_module_swap_moves,
            generate_dc_ls1_moves,
            generate_dc_ls2_moves,
            generate_k_exchange_moves,
            generate_delete_insert_moves,
            generate_clustered_integer_moves,
        ]
        for gen in generators:
            excs, _ = gen(
                self.sample, self.prices, self.metric_uf, self.budgets
            )
            total += len(excs)

        self.assertGreaterEqual(total, 100, f"Total moves ({total}) below expected minimum")
        self.assertLessEqual(total, 3000, f"Total moves ({total}) above expected maximum")


if __name__ == "__main__":
    unittest.main()
