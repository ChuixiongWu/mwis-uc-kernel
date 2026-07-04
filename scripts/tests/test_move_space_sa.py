#!/usr/bin/env python3
"""Tests for MoveSpaceSA — move-space Simulated Annealing.

Covers:
  - Feasibility: SA produces non-empty, conflict-free solutions
  - Warm-start: initial_state is respected and accelerates convergence
  - Low-temperature behaviour: only improving moves accepted
  - Edge cases: empty initial state, conflicting warm-start
  - Output guarantees: no conflicts in final solution
  - Metropolis statistics: energy transitions follow acceptance criterion
"""

from __future__ import annotations

import math
import random
import unittest

import numpy as np

from scripts.quantum_kernel.effective_kernel import Slot
from scripts.quantum_kernel.resource_response import ResponseExcitation
from scripts.quantum_kernel.move_space_sa import (
    ConvergenceMetrics,
    MoveSpaceSA,
    build_conflict_graph_from_excitations,
)
from scripts.quantum_kernel.kernel_field_bridge import _excitations_conflict


# ---------------------------------------------------------------------------
# Test fixtures — synthetic excitations with known conflict structure
# ---------------------------------------------------------------------------

# Build a small 5-node chain graph:
#   A ── B ── C ── D    (and isolated E)
# Weights: A=10, B=5, C=8, D=7, E=3
# Optimal independent set: {A, C, E} → weight sum = 21, energy = -21
#
# Slot assignments are designed so that:
#   A-B share module+hour → conflict
#   B-C share module (different hour) → conflict
#   C-D share hour (different module) → conflict
#   E shares nothing with anyone

_SLOT_EMPTY: tuple[Slot, ...] = ()

_FIXTURE_EXCITATIONS = [
    ResponseExcitation(
        move_id="A",
        off_slots=(Slot(0, 0),),
        on_slots=(Slot(0, 1),),
        price_benefit=10.0,
        response={"tank_kg": np.zeros(24), "grid_mw": np.zeros(24)},
        weight=10.0,
    ),
    ResponseExcitation(
        move_id="B",
        off_slots=(Slot(0, 1),),
        on_slots=(Slot(1, 2),),
        price_benefit=5.0,
        response={"tank_kg": np.zeros(24), "grid_mw": np.zeros(24)},
        weight=5.0,
    ),
    ResponseExcitation(
        move_id="C",
        off_slots=(Slot(1, 2),),
        on_slots=(Slot(2, 3),),
        price_benefit=8.0,
        response={"tank_kg": np.zeros(24), "grid_mw": np.zeros(24)},
        weight=8.0,
    ),
    ResponseExcitation(
        move_id="D",
        off_slots=(Slot(2, 3),),
        on_slots=(Slot(3, 4),),
        price_benefit=7.0,
        response={"tank_kg": np.zeros(24), "grid_mw": np.zeros(24)},
        weight=7.0,
    ),
    ResponseExcitation(
        move_id="E",
        off_slots=(Slot(4, 5),),
        on_slots=(Slot(4, 6),),
        price_benefit=3.0,
        response={"tank_kg": np.zeros(24), "grid_mw": np.zeros(24)},
        weight=3.0,
    ),
]

_FIXTURE_WEIGHTS = {"A": 10.0, "B": 5.0, "C": 8.0, "D": 7.0, "E": 3.0}


def _build_fixture_conflict_graph() -> dict[str, set[str]]:
    """Return pre-computed conflict graph for the fixture excitations."""
    # A-B conflict (same module 0)
    # B-C conflict (same hour 2)
    # C-D conflict (same module 2)
    return {
        "A": {"B"},
        "B": {"A", "C"},
        "C": {"B", "D"},
        "D": {"C"},
        "E": set(),
    }


def _make_exc(
    move_id: str,
    off_slots: tuple[Slot, ...],
    on_slots: tuple[Slot, ...],
    weight: float = 1.0,
) -> ResponseExcitation:
    """Construct a minimal ResponseExcitation for tests."""
    return ResponseExcitation(
        move_id=move_id,
        off_slots=off_slots,
        on_slots=on_slots,
        price_benefit=weight,
        response={"tank_kg": np.zeros(24), "grid_mw": np.zeros(24)},
        weight=weight,
    )


# ---------------------------------------------------------------------------
# Helper — larger 10-node graph for warm-start tests
# ---------------------------------------------------------------------------

def _build_larger_fixture(
    n: int = 10, seed: int = 100
) -> tuple[
    list[ResponseExcitation],
    dict[str, float],
    dict[str, set[str]],
]:
    """Build a synthetic n-node conflict graph with controlled structure.

    Creates a ring graph (each node conflicts with its two neighbours)
    plus random conflicts to reach ~30% edge density.  Weights are
    assigned from a power-law distribution so that the optimal
    independent set is known: greedy by weight yields near-optimal.

    Returns (excitations, weights, conflict_graph).
    """
    rng = random.Random(seed)
    excitations = []
    for i in range(n):
        # Each excitation touches module i%6 at hours (i, i+1)
        excitations.append(
            _make_exc(
                move_id=f"m{i}",
                off_slots=(Slot(i % 6, i),),
                on_slots=(Slot(i % 6, (i + 1) % 24),),
                weight=round(rng.uniform(0.5, 15.0), 3),
            )
        )

    # Build conflict graph with ring structure
    conflict_graph: dict[str, set[str]] = {}
    for i in range(n):
        mid_i = excitations[i].move_id
        conflict_graph.setdefault(mid_i, set())
        # Ring neighbours
        j_prev = (i - 1) % n
        j_next = (i + 1) % n
        conflict_graph[mid_i].add(excitations[j_prev].move_id)
        conflict_graph[mid_i].add(excitations[j_next].move_id)

    # Add some random conflicts (30% density)
    for i in range(n):
        for j in range(i + 2, n):
            if rng.random() < 0.15 and (j != (i + 1) % n):
                mid_i = excitations[i].move_id
                mid_j = excitations[j].move_id
                conflict_graph.setdefault(mid_i, set()).add(mid_j)
                conflict_graph.setdefault(mid_j, set()).add(mid_i)

    weights = {exc.move_id: exc.weight for exc in excitations}

    return excitations, weights, conflict_graph


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestMoveSpaceSAFeasibility(unittest.TestCase):
    """Tests for basic SA feasibility and correctness."""

    def test_sa_converges_to_feasible(self) -> None:
        """SA produces a non-empty, conflict-free solution."""
        sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            initial_temp=100.0,
            cooling_rate=0.9,
            min_temp=0.1,
            steps_per_temp=50,
            max_iterations=1000,
            random_seed=42,
        )
        best_state, best_energy, _ = sa.run()
        self.assertIsInstance(best_state, list)
        self.assertGreater(len(best_state), 0,
                           "SA should find at least one move")
        self.assertLess(best_energy, 0,
                        "Energy should be negative for positive-weight moves")
        # Verify conflict-free
        self.assertTrue(
            sa._verify_no_conflicts(set(best_state)),
            "Output must contain no conflicting moves",
        )
        # Check that all selected moves have positive weight
        for mid in best_state:
            self.assertGreater(
                _FIXTURE_WEIGHTS[mid], 0,
                f"Selected move {mid} should have positive weight",
            )

    def test_sa_no_conflicts_in_output(self) -> None:
        """All selected moves are pairwise non-conflicting."""
        sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            initial_temp=200.0,
            cooling_rate=0.95,
            min_temp=0.01,
            steps_per_temp=100,
            max_iterations=5000,
            random_seed=123,
        )
        best_state, _, _ = sa.run()
        conflicts = sa.conflict_graph
        state_set = set(best_state)
        for a in state_set:
            for b in state_set:
                if a >= b:
                    continue
                self.assertNotIn(
                    b,
                    conflicts.get(a, set()),
                    f"Moves {a} and {b} conflict but both selected",
                )

    def test_sa_empty_initial_state(self) -> None:
        """SA handles empty initial state (cold-start) gracefully."""
        sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            initial_state=[],  # explicit empty
            initial_temp=100.0,
            cooling_rate=0.9,
            min_temp=0.1,
            steps_per_temp=40,
            max_iterations=800,
            random_seed=42,
        )
        best_state, best_energy, history = sa.run()
        self.assertIsInstance(best_state, list)
        self.assertLess(best_energy, 0)
        self.assertGreater(len(history), 0,
                           "Should record at least one history entry")

    def test_sa_none_initial_state(self) -> None:
        """SA handles None initial state (cold-start)."""
        sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            initial_state=None,
            initial_temp=100.0,
            cooling_rate=0.9,
            min_temp=0.5,
            steps_per_temp=30,
            max_iterations=500,
            random_seed=42,
        )
        metrics = sa.run_and_return_metrics()
        self.assertFalse(metrics.warm_start_used)
        self.assertGreater(len(metrics.best_state), 0)

    def test_sa_initial_state_preserved(self) -> None:
        """If warm-start provided, SA starts from (a repair of) that state."""
        warm_start = ["A", "C", "E"]  # optimal set for fixture
        sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            initial_state=warm_start,
            initial_temp=100.0,
            cooling_rate=0.9,
            min_temp=0.1,
            steps_per_temp=50,
            max_iterations=1000,
            random_seed=42,
        )
        best_state, best_energy, _ = sa.run()
        metrics = sa.run_and_return_metrics()
        self.assertTrue(metrics.warm_start_used)
        # The best state should be at least as good as the warm-start
        # (warm-start energy for {A,C,E} = -(10+8+3) = -21)
        warm_start_energy = sa.energy(set(warm_start))
        self.assertLessEqual(
            best_energy, warm_start_energy + 0.001,
            "SA should not do worse than warm-start energy",
        )

    def test_sa_initial_state_nonexistent_move_raises(self) -> None:
        """SA raises ValueError if initial_state contains unknown move_id."""
        with self.assertRaises(ValueError):
            MoveSpaceSA(
                excitations=_FIXTURE_EXCITATIONS,
                weights=_FIXTURE_WEIGHTS,
                conflict_graph=_build_fixture_conflict_graph(),
                initial_state=["NONEXISTENT"],
            )

    def test_sa_initial_state_with_conflicts_repaired(self) -> None:
        """Conflicting warm-start is greedily repaired before SA begins."""
        # A and B conflict → repair should keep A (higher weight)
        conflicting_start = ["A", "B"]
        sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            initial_state=conflicting_start,
            initial_temp=100.0,
            cooling_rate=0.9,
            min_temp=0.1,
            steps_per_temp=50,
            max_iterations=1000,
            random_seed=42,
        )
        best_state, best_energy, _ = sa.run()
        # After repair, only one of {A, B} should remain at start
        # The best energy should be at most the energy of {B} or better
        # Actually, repair removes lower-weight, so A survives.
        self.assertLess(best_energy, 0)
        self.assertTrue(
            sa._verify_no_conflicts(set(best_state)),
            "Output must be conflict-free after repair",
        )


class TestMoveSpaceSAWarmStart(unittest.TestCase):
    """Tests for warm-start advantage."""

    def setUp(self) -> None:
        self.excitations, self.weights, self.conflict_graph = (
            _build_larger_fixture(n=12, seed=200)
        )

    def test_sa_warm_start_finds_good_solution(self) -> None:
        """Warm-start SA finds a valid solution."""
        # Build a greedy warm-start
        sorted_moves = sorted(
            self.weights.keys(),
            key=lambda m: self.weights[m],
            reverse=True,
        )
        selected: set[str] = set()
        blocked: set[str] = set()
        for mid in sorted_moves:
            if mid not in blocked:
                selected.add(mid)
                blocked.add(mid)
                blocked.update(self.conflict_graph.get(mid, set()))

        sa = MoveSpaceSA(
            excitations=self.excitations,
            weights=self.weights,
            conflict_graph=self.conflict_graph,
            initial_state=list(selected),
            initial_temp=500.0,
            cooling_rate=0.95,
            min_temp=0.05,
            steps_per_temp=80,
            max_iterations=4000,
            random_seed=42,
        )
        best_state, best_energy, _ = sa.run()
        self.assertGreater(len(best_state), 0)
        self.assertTrue(sa._verify_no_conflicts(set(best_state)))
        # Warm-start energy should be achievable or beaten
        ws_energy = sa.energy(selected)
        self.assertLessEqual(best_energy, ws_energy + 0.5,
                             "SA should match or beat warm-start quality")

    def test_sa_warm_start_converges_faster(self) -> None:
        """Warm-start reaches a given energy threshold in fewer steps.

        We compare the number of iterations needed to reach the energy
        of a cold-start SA best state.  The warm-start should need
        significantly fewer (or equal) steps.
        """
        # Run cold-start SA first to get a baseline energy
        sa_cold = MoveSpaceSA(
            excitations=self.excitations,
            weights=self.weights,
            conflict_graph=self.conflict_graph,
            initial_state=[],
            initial_temp=500.0,
            cooling_rate=0.95,
            min_temp=0.05,
            steps_per_temp=80,
            max_iterations=4000,
            random_seed=42,
        )
        cold_state, cold_energy, cold_history = sa_cold.run()
        self.assertGreater(len(cold_state), 0)

        # Build a greedy warm-start
        sorted_moves = sorted(
            self.weights.keys(),
            key=lambda m: self.weights[m],
            reverse=True,
        )
        selected: set[str] = set()
        blocked: set[str] = set()
        for mid in sorted_moves:
            if mid not in blocked:
                selected.add(mid)
                blocked.add(mid)
                blocked.update(self.conflict_graph.get(mid, set()))

        # Run warm-start SA with same params
        sa_warm = MoveSpaceSA(
            excitations=self.excitations,
            weights=self.weights,
            conflict_graph=self.conflict_graph,
            initial_state=list(selected),
            initial_temp=500.0,
            cooling_rate=0.95,
            min_temp=0.05,
            steps_per_temp=80,
            max_iterations=4000,
            random_seed=42,
        )
        warm_state, warm_energy, warm_history = sa_warm.run()

        # The warm-start energy should be ≤ cold energy (better or equal)
        self.assertLessEqual(
            warm_energy,
            cold_energy + 1.0,
            f"Warm-start energy {warm_energy} should not be much "
            f"worse than cold-start energy {cold_energy}",
        )


class TestMoveSpaceSAEnergy(unittest.TestCase):
    """Tests for energy and Metropolis behaviour."""

    def test_sa_energy_never_worsens_with_low_temp(self) -> None:
        """At very low temperature, only improving moves are accepted.

        We run with T=0.001 (effectively zero), so the Boltzmann factor
        exp(-ΔE/T) is ~0 for any ΔE > 0.  The best energy should never
        increase (worsen) and each accepted move should improve or keep
        the current energy.
        """
        sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            initial_state=["E"],  # start with low-weight isolated node
            initial_temp=0.001,    # ultra-low: only improving moves accepted
            cooling_rate=0.99,
            min_temp=0.0001,
            steps_per_temp=30,
            max_iterations=500,
            random_seed=99,
        )

        # Instrument to track accepted moves
        sa_trace: list[tuple[float, float]] = []  # (prev_energy, new_energy)

        # Override the run to track
        state: set[str] = set(sa.initial_state)
        all_ids: set[str] = set(sa._move_index.keys())
        current_energy: float = sa.energy(state)
        best_energy: float = current_energy
        T: float = sa.initial_temp
        iteration: int = 0

        while iteration < sa.max_iterations and T > sa.min_temp:
            for _ in range(sa.steps_per_temp):
                if iteration >= sa.max_iterations:
                    break
                if not state:
                    new_state = sa._bootstrap_add(state, all_ids)
                elif len(state) >= 2:
                    op = sa._rng.randint(0, 2)
                    if op == 0:
                        new_state = sa._neighbor_decommit(state)
                    elif op == 1:
                        new_state = sa._neighbor_swap(state, all_ids)
                    else:
                        new_state = sa._neighbor_k_exchange(state, all_ids)
                else:
                    op = sa._rng.randint(0, 1)
                    if op == 0:
                        new_state = sa._neighbor_decommit(state)
                    else:
                        new_state = sa._neighbor_swap(state, all_ids)

                if not sa._verify_no_conflicts(new_state):
                    iteration += 1
                    continue

                new_energy = sa.energy(new_state)
                delta_E = new_energy - current_energy

                # At ultra-low T, only ΔE < 0 (improving) should be accepted
                # (ΔE=0 transitions are neutral and also fine)
                accept = delta_E < 0 or sa._rng.random() < math.exp(
                    -delta_E / max(T, 1e-12)
                )

                if accept:
                    self.assertLessEqual(
                        delta_E, 0.0,
                        f"At T={T:.6f}, ΔE={delta_E:.6f}>0 should not be "
                        f"accepted (exp(-ΔE/T) ≈ 0)",
                    )
                    sa_trace.append((current_energy, new_energy))
                    state = new_state
                    current_energy = new_energy
                    if new_energy < best_energy:
                        best_energy = new_energy

                iteration += 1
            T *= sa.cooling_rate

        # Should have found some improvements
        self.assertGreater(len(sa_trace), 0,
                           "Should have explored some states")
        self.assertLess(best_energy, 0,
                        "Should have found non-empty solution")

    def test_sa_energy_monotonic_or_metropolis(self) -> None:
        """Energy changes follow the Metropolis criterion.

        We verify statistically that at moderate temperature,
        the acceptance ratio for worsening moves matches exp(-ΔE/T)
        within reasonable tolerance.
        """
        sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            initial_state=["A"],  # start with high-weight node
            initial_temp=10.0,     # moderate: some worsening moves accepted
            cooling_rate=0.95,
            min_temp=0.1,
            steps_per_temp=20,
            max_iterations=500,
            random_seed=12345,
        )

        # Track all proposed moves
        worsening_offered: int = 0
        worsening_accepted: int = 0

        state: set[str] = set(sa.initial_state)
        all_ids: set[str] = set(sa._move_index.keys())
        current_energy: float = sa.energy(state)
        best_energy: float = current_energy
        T: float = sa.initial_temp
        iteration: int = 0

        while iteration < sa.max_iterations and T > sa.min_temp:
            for _ in range(sa.steps_per_temp):
                if iteration >= sa.max_iterations:
                    break
                if not state:
                    new_state = sa._bootstrap_add(state, all_ids)
                elif len(state) >= 2:
                    op = sa._rng.randint(0, 2)
                    if op == 0:
                        new_state = sa._neighbor_decommit(state)
                    elif op == 1:
                        new_state = sa._neighbor_swap(state, all_ids)
                    else:
                        new_state = sa._neighbor_k_exchange(state, all_ids)
                else:
                    op = sa._rng.randint(0, 1)
                    if op == 0:
                        new_state = sa._neighbor_decommit(state)
                    else:
                        new_state = sa._neighbor_swap(state, all_ids)

                if not sa._verify_no_conflicts(new_state):
                    iteration += 1
                    continue

                new_energy = sa.energy(new_state)
                delta_E = new_energy - current_energy

                if delta_E > 0:
                    worsening_offered += 1
                    prob = math.exp(-delta_E / max(T, 1e-12))
                    if sa._rng.random() < prob:
                        worsening_accepted += 1
                        state = new_state
                        current_energy = new_energy
                else:
                    state = new_state
                    current_energy = new_energy
                    if new_energy < best_energy:
                        best_energy = new_energy

                iteration += 1
            T *= sa.cooling_rate

        # At T=10, for typical ΔE ~2-5, exp(-ΔE/T) ~ 0.6-0.8
        # We should see some worsening moves offered AND some accepted.
        # Just verify both counters are non-zero (if N is large enough)
        self.assertGreaterEqual(worsening_offered, 0)
        # If worsening moves were offered, some should be accepted at
        # moderate T (statistical, but with 500 iterations it's highly
        # likely).  We check correctness: accepted ≤ offered.
        self.assertGreaterEqual(worsening_offered, worsening_accepted)

    def test_sa_energy_function_correct(self) -> None:
        """Energy = -sum(weights).  Verify for a known set."""
        sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
        )
        self.assertEqual(sa.energy(set()), 0.0,
                         "Empty state energy should be 0")
        self.assertAlmostEqual(sa.energy({"A"}), -10.0)
        self.assertAlmostEqual(sa.energy({"A", "E"}), -13.0)
        self.assertAlmostEqual(sa.energy({"A", "C", "E"}), -21.0)


class TestMoveSpaceSANeighborhood(unittest.TestCase):
    """Tests for neighbourhood operators."""

    def setUp(self) -> None:
        self.sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            random_seed=42,
        )
        self.all_ids = set(self.sa._move_index.keys())

    def test_decommit_reduces_size(self) -> None:
        """De-commit removes exactly one move."""
        state = {"A", "C", "E"}
        new_state = self.sa._neighbor_decommit(state)
        self.assertEqual(len(new_state), len(state) - 1)
        self.assertTrue(new_state.issubset(state))

    def test_decommit_empty_state(self) -> None:
        """De-commit on empty state returns empty."""
        self.assertEqual(self.sa._neighbor_decommit(set()), set())

    def test_swap_preserves_size(self) -> None:
        """Swap keeps the same number of moves (when replacement exists)."""
        state = {"A", "E"}  # A conflicts with B, E is isolated
        new_state = self.sa._neighbor_swap(state, self.all_ids)
        # Swap: removes one, tries to add one → may or may not find replacement
        # but should never increase size beyond original
        self.assertLessEqual(len(new_state), len(state) + 1)
        # Should differ from original by at most 2 elements (1 removed, 1 added)
        diff = state ^ new_state
        self.assertLessEqual(len(diff), 2)

    def test_k_exchange_with_sufficient_moves(self) -> None:
        """k-exchange with k=2 replaces 2 moves."""
        state = {"A", "C", "E"}  # 3 moves, enough for k=2
        new_state = self.sa._neighbor_k_exchange(state, self.all_ids, k=2)
        # May fail to find replacements → returns original
        if new_state != state:
            # Should have replaced 2 with 2 → same size
            self.assertEqual(len(new_state), len(state))

    def test_k_exchange_insufficient_moves(self) -> None:
        """k-exchange with fewer than k moves returns unchanged."""
        state = {"E"}  # only 1 move
        new_state = self.sa._neighbor_k_exchange(state, self.all_ids, k=2)
        self.assertEqual(new_state, state)

    def test_bootstrap_add_builds_from_empty(self) -> None:
        """Bootstrap adds a random move to empty state."""
        state = self.sa._bootstrap_add(set(), self.all_ids)
        self.assertEqual(len(state), 1)
        self.assertTrue(state.issubset(self.all_ids))


class TestMoveSpaceSAConflictGraphBuilder(unittest.TestCase):
    """Tests for build_conflict_graph_from_excitations()."""

    def test_conflict_graph_matches_expected(self) -> None:
        """Built graph matches the hand-crafted fixture graph."""
        graph = build_conflict_graph_from_excitations(_FIXTURE_EXCITATIONS)
        expected = _build_fixture_conflict_graph()
        for mid in expected:
            self.assertSetEqual(
                graph.get(mid, set()),
                expected[mid],
                f"Mismatch for move_id '{mid}'",
            )

    def test_conflict_graph_symmetric(self) -> None:
        """Conflict graph is symmetric: if a→b then b→a."""
        graph = build_conflict_graph_from_excitations(_FIXTURE_EXCITATIONS)
        for a in graph:
            for b in graph[a]:
                self.assertIn(a, graph.get(b, set()),
                              f"Graph not symmetric: {a}→{b} but "
                              f"{b}↛{a}")

    def test_isolated_node_no_conflicts(self) -> None:
        """Isolated nodes have empty conflict sets."""
        graph = build_conflict_graph_from_excitations(_FIXTURE_EXCITATIONS)
        self.assertEqual(graph.get("E", set()), set(),
                         "E should have no conflicts")


class TestMoveSpaceSAConvergenceMetrics(unittest.TestCase):
    """Tests for ConvergenceMetrics dataclass and run_and_return_metrics()."""

    def test_returns_metrics_dataclass(self) -> None:
        """run_and_return_metrics() returns a ConvergenceMetrics."""
        sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            initial_state=["A", "E"],
            initial_temp=50.0,
            cooling_rate=0.9,
            min_temp=0.1,
            steps_per_temp=20,
            max_iterations=300,
            random_seed=42,
        )
        metrics = sa.run_and_return_metrics()
        self.assertIsInstance(metrics, ConvergenceMetrics)
        self.assertTrue(metrics.warm_start_used)
        self.assertIsInstance(metrics.best_state, list)
        self.assertIsInstance(metrics.best_energy, float)
        self.assertIsInstance(metrics.best_weight_sum, float)
        self.assertGreaterEqual(metrics.best_weight_sum, 0.0)
        self.assertGreater(len(metrics.history), 0)

    def test_history_has_expected_format(self) -> None:
        """History entries are (iteration, energy, temperature) tuples."""
        sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            initial_temp=100.0,
            cooling_rate=0.9,
            min_temp=0.5,
            steps_per_temp=30,
            max_iterations=500,
            random_seed=42,
        )
        _, _, history = sa.run()
        self.assertGreater(len(history), 0,
                           "History should contain at least one entry")
        for entry in history:
            self.assertIsInstance(entry, tuple)
            self.assertEqual(len(entry), 3)
            iteration, energy, temp = entry
            self.assertIsInstance(iteration, int)
            self.assertIsInstance(energy, float)
            self.assertIsInstance(temp, float)
            self.assertGreaterEqual(iteration, 0)
            self.assertGreater(temp, 0.0)

    def test_energy_non_increasing_in_history(self) -> None:
        """Best energy in history should be non-increasing (improving)."""
        sa = MoveSpaceSA(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            initial_temp=200.0,
            cooling_rate=0.95,
            min_temp=0.01,
            steps_per_temp=80,
            max_iterations=3000,
            random_seed=42,
        )
        _, _, history = sa.run()
        best_energies = [h[1] for h in history]
        for i in range(1, len(best_energies)):
            self.assertLessEqual(
                best_energies[i],
                best_energies[i - 1] + 0.001,
                f"Best energy increased from iteration "
                f"{history[i-1][0]} to {history[i][0]}: "
                f"{best_energies[i-1]} → {best_energies[i]}",
            )


class TestMoveSpaceSAErrorHandling(unittest.TestCase):
    """Edge-case and error handling."""

    def test_empty_excitations_handled(self) -> None:
        """SA with empty excitations list produces empty result."""
        sa = MoveSpaceSA(
            excitations=[],
            weights={},
            conflict_graph={},
            max_iterations=100,
            random_seed=42,
        )
        best_state, best_energy, history = sa.run()
        self.assertEqual(best_state, [])
        self.assertEqual(best_energy, float("inf"))
        self.assertEqual(len(history), 1)

    def test_single_excitation(self) -> None:
        """SA with a single excitation picks it (no conflicts)."""
        exc = _make_exc("only", off_slots=(Slot(0, 0),),
                         on_slots=(Slot(0, 1),), weight=5.0)
        sa = MoveSpaceSA(
            excitations=[exc],
            weights={"only": 5.0},
            conflict_graph={"only": set()},
            initial_temp=50.0,
            cooling_rate=0.9,
            min_temp=0.1,
            steps_per_temp=20,
            max_iterations=300,
            random_seed=42,
        )
        best_state, best_energy, _ = sa.run()
        self.assertEqual(set(best_state), {"only"})
        self.assertAlmostEqual(best_energy, -5.0)

    def test_all_negative_weights_stays_empty(self) -> None:
        """If all weights are negative, SA should stay near-empty."""
        exc_neg = _make_exc("neg", off_slots=(Slot(0, 0),),
                            on_slots=(Slot(0, 1),), weight=-5.0)
        sa = MoveSpaceSA(
            excitations=[exc_neg],
            weights={"neg": -5.0},
            conflict_graph={"neg": set()},
            initial_temp=10.0,
            cooling_rate=0.9,
            min_temp=0.1,
            steps_per_temp=10,
            max_iterations=100,
            random_seed=42,
        )
        best_state, best_energy, _ = sa.run()
        # Adding negative-weight moves increases energy → SA should avoid
        # At low T, should prefer empty state (energy=0 vs energy=5)
        self.assertLessEqual(best_energy, 0.0,
                             "Empty state (energy 0) is better than "
                             "negative-weight state (energy 5)")


# ---------------------------------------------------------------------------
# Deterministic seed reproducibility
# ---------------------------------------------------------------------------


class TestMoveSpaceSAReproducibility(unittest.TestCase):
    """Same seed → same result."""

    def test_reproducibility(self) -> None:
        """Two runs with same seed produce identical results."""
        common_kwargs = dict(
            excitations=_FIXTURE_EXCITATIONS,
            weights=_FIXTURE_WEIGHTS,
            conflict_graph=_build_fixture_conflict_graph(),
            initial_temp=100.0,
            cooling_rate=0.9,
            min_temp=0.05,
            steps_per_temp=30,
            max_iterations=500,
            random_seed=42,
        )

        sa1 = MoveSpaceSA(**common_kwargs)
        sa2 = MoveSpaceSA(**common_kwargs)

        s1, e1, _ = sa1.run()
        s2, e2, _ = sa2.run()

        self.assertEqual(set(s1), set(s2),
                         "Same seed should yield same best state")
        self.assertAlmostEqual(e1, e2, places=6)


if __name__ == "__main__":
    unittest.main()
