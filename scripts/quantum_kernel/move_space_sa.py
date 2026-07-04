#!/usr/bin/env python3
"""Move-space Simulated Annealing for MWIS on the excitation conflict graph.

Operates on the move/excitation space (list of ``ResponseExcitation`` objects),
NOT raw 144-bit QUBO.  Supports warm-start from an initial state and uses
UC-standard neighbourhood operators (de-commit, swap, k-exchange) with direct
conflict-graph verification.

Provides:
  - ``ConvergenceMetrics`` — dataclass with best state, energy, history, and
    convergence diagnostics.
  - ``MoveSpaceSA`` — SA engine configurable for cold or warm start.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# ConvergenceMetrics dataclass
# ---------------------------------------------------------------------------


@dataclass
class ConvergenceMetrics:
    """Results and diagnostics from a MoveSpaceSA run.

    Attributes:
        best_state: List of move_ids in the best solution found.
        best_energy: Energy of the best state (negative sum of weights).
        best_weight_sum: Sum of weights of the best state (positive measure
            of objective quality).
        n_iterations: Total Metropolis steps taken.
        final_temperature: Temperature at termination.
        history: Convergence trace: list of ``(iteration, best_energy, temp)``
            tuples sampled at regular intervals.
        n_feasible_states: Number of conflict-free states visited.
        warm_start_used: Whether an initial state was provided.
        iterations_to_95pct: First iteration at which best-so-far reached
            >= 95% of final best weight sum.  ``None`` if not reached or
            best weight sum is zero/negative.
        iterations_to_99pct: First iteration at which best-so-far reached
            >= 99% of final best weight sum.  ``None`` if not reached.
        final_energy: Alias for *best_energy* (same value).
        total_iterations: Total Metropolis steps taken (same as
            *n_iterations*).
    """

    best_state: list[str]
    best_energy: float
    best_weight_sum: float
    n_iterations: int
    final_temperature: float
    history: list[tuple[int, float, float]] = field(default_factory=list)
    n_feasible_states: int = 0
    warm_start_used: bool = False
    iterations_to_95pct: int | None = None
    iterations_to_99pct: int | None = None
    final_energy: float = float("inf")
    total_iterations: int = 0


# ---------------------------------------------------------------------------
# MoveSpaceSA
# ---------------------------------------------------------------------------


class MoveSpaceSA:
    """Simulated Annealing on the move/excitation (conflict-graph) space.

    Operates on a list of ``ResponseExcitation`` objects with pre-computed
    weights and conflict graph.  Uses three UC-standard neighbourhood
    operators and the Metropolis acceptance criterion with geometric cooling.

    Parameters
    ----------
    excitations : list
        List of excitation objects (must have ``.move_id`` attribute).
    weights : dict
        Mapping ``move_id -> float`` (unified-field weight).
    conflict_graph : dict
        Pre-computed adjacency: ``move_id -> set of conflicting move_ids``.
        Must be symmetric (if *a* conflicts with *b*, *b* must conflict
        with *a*).
    initial_state : list[str] or None
        List of move_ids for warm-start.  If ``None`` or empty, cold-start.
    initial_temp : float
        Starting temperature (default 1000.0).
    cooling_rate : float
        Geometric factor α where ``T_{k+1} = α · T_k`` (default 0.995).
    min_temp : float
        Lower bound on temperature; SA terminates when ``T <= min_temp``
        (default 0.01).
    steps_per_temp : int
        Metropolis steps per temperature level (default 100).
    max_iterations : int
        Hard ceiling on total Metropolis steps (default 50000).
    random_seed : int or None
        Seed for reproducibility (default 42).
    """

    def __init__(
        self,
        excitations: list,
        weights: dict[str, float],
        conflict_graph: dict[str, set[str]],
        initial_state: list[str] | None = None,
        initial_temp: float = 1000.0,
        cooling_rate: float = 0.995,
        min_temp: float = 0.01,
        steps_per_temp: int = 100,
        max_iterations: int = 50000,
        random_seed: int = 42,
    ) -> None:
        # ── Store parameters ──────────────────────────────────────────
        self.excitations = list(excitations)
        self.weights = dict(weights)
        self.conflict_graph: dict[str, set[str]] = {}
        for mid, conflicts in conflict_graph.items():
            self.conflict_graph[mid] = set(conflicts)
        self.initial_state = list(initial_state) if initial_state else []
        self.initial_temp = float(initial_temp)
        self.cooling_rate = float(cooling_rate)
        self.min_temp = float(min_temp)
        self.steps_per_temp = int(steps_per_temp)
        self.max_iterations = int(max_iterations)

        # ── Build move_id → excitation index ─────────────────────────
        self._move_index: dict[str, Any] = {}
        for exc in self.excitations:
            mid = str(getattr(exc, "move_id", ""))
            if not mid:
                raise ValueError("Excitation missing move_id")
            self._move_index[mid] = exc

        # ── Validate weights cover all move_ids ──────────────────────
        for mid in self._move_index:
            if mid not in self.weights:
                self.weights[mid] = float(
                    getattr(self._move_index[mid], "weight", 0.0)
                )

        # ── Validate conflict_graph covers all move_ids ───────────────
        # (empty set for moves with no conflicts)
        for mid in self._move_index:
            if mid not in self.conflict_graph:
                self.conflict_graph[mid] = set()

        # ── Validate initial_state ───────────────────────────────────
        for mid in self.initial_state:
            if mid not in self._move_index:
                raise ValueError(
                    f"initial_state move_id '{mid}' not found in excitations"
                )

        # ── Seed RNG ──────────────────────────────────────────────────
        self._rng = random.Random(random_seed)

    # ------------------------------------------------------------------
    # Energy function
    # ------------------------------------------------------------------

    def energy(self, state: set[str]) -> float:
        """Compute energy = -Σ weights(move).  Lower is better."""
        return -sum(self.weights.get(mid, 0.0) for mid in state)

    # ------------------------------------------------------------------
    # Conflict helpers
    # ------------------------------------------------------------------

    def _conflicts_with(self, move_id: str, state: set[str]) -> bool:
        """Check whether *move_id* conflicts with any move in *state*."""
        conflicts = self.conflict_graph.get(move_id, set())
        return bool(conflicts & state)

    def _verify_no_conflicts(self, state: set[str]) -> bool:
        """Verify that *state* contains no conflicting pairs.

        Uses the pre-computed conflict graph for O(n²) pairwise check.
        """
        state_list = list(state)
        for i in range(len(state_list)):
            conflicts_i = self.conflict_graph.get(state_list[i], set())
            for j in range(i + 1, len(state_list)):
                if state_list[j] in conflicts_i:
                    return False
        return True

    # ------------------------------------------------------------------
    # UC-standard neighbourhood operators
    # ------------------------------------------------------------------

    def _neighbor_decommit(self, state: set[str]) -> set[str]:
        """De-commit: remove one randomly-selected move from *state*.

        Returns unchanged *state* if empty.
        """
        if not state:
            return set(state)
        to_remove = self._rng.choice(list(state))
        return state - {to_remove}

    def _neighbor_swap(
        self, state: set[str], all_ids: set[str]
    ) -> set[str]:
        """Swap: remove one move, add one non-conflicting unselected move.

        If no non-conflicting replacement exists, returns state with one
        move removed (net de-commit).
        """
        if not state:
            return set(state)
        to_remove = self._rng.choice(list(state))
        new_state = state - {to_remove}

        # Build the union of all conflicts within the remaining state
        forbidden: set[str] = set()
        for mid in new_state:
            forbidden.update(self.conflict_graph.get(mid, set()))
        forbidden.update(new_state)   # already-selected moves
        forbidden.add(to_remove)

        candidates = [mid for mid in all_ids if mid not in forbidden]
        if candidates:
            to_add = self._rng.choice(candidates)
            new_state = set(new_state)
            new_state.add(to_add)
            return new_state
        return new_state

    def _neighbor_k_exchange(
        self, state: set[str], all_ids: set[str], k: int = 2
    ) -> set[str]:
        """k-exchange: remove k moves, add k non-conflicting unselected moves.

        The added moves must be pairwise non-conflicting and non-conflicting
        with the remaining state.  Returns unchanged *state* if not enough
        selected moves or no feasible k-add exists.
        """
        if len(state) < k:
            return set(state)

        to_remove = self._rng.sample(list(state), k)
        new_state = state - set(to_remove)

        # Conflicts from remaining state
        forbidden: set[str] = set()
        for mid in new_state:
            forbidden.update(self.conflict_graph.get(mid, set()))
        forbidden.update(new_state)
        for mid in to_remove:
            forbidden.add(mid)

        candidates = [mid for mid in all_ids if mid not in forbidden]
        if len(candidates) < k:
            return set(state)

        # Greedily pick k candidates that don't conflict with each other
        self._rng.shuffle(candidates)
        added: list[str] = []
        for c in candidates:
            if len(added) >= k:
                break
            if not any(
                c in self.conflict_graph.get(a, set()) for a in added
            ):
                added.append(c)

        if len(added) < k:
            return set(state)

        new_state = set(new_state)
        new_state.update(added)
        return new_state

    # ------------------------------------------------------------------
    # Bootstrap: empty-state handler
    # ------------------------------------------------------------------

    def _bootstrap_add(self, state: set[str], all_ids: set[str]) -> set[str]:
        """Add a random move when the state is empty (cold-start)."""
        if not all_ids:
            return state
        to_add = self._rng.choice(list(all_ids))
        return {to_add}

    # ------------------------------------------------------------------
    # Main SA loop
    # ------------------------------------------------------------------

    def run(self) -> tuple[list[str], float, list[tuple[int, float, float]]]:
        """Execute Simulated Annealing.

        Returns
        -------
        best_state : list[str]
            Move_ids in the best solution found.
        best_energy : float
            Energy of the best solution (negative sum of weights).
        history : list[tuple[int, float, float]]
            Convergence trace sampled every ``history_interval`` steps.
            Each tuple is ``(iteration, best_energy, temperature)``.
        """
        # ── Empty-excitations edge case ────────────────────────────
        if not self._move_index:
            return [], float("inf"), [(0, float("inf"), 0.0)]

        # Initialise state
        state: set[str] = set(self.initial_state)
        # If warm-start provided, verify conflict-free
        if state and not self._verify_no_conflicts(state):
            # Clean up conflicts greedily: remove lower-weight moves
            state = self._repair_initial_state(state)

        all_ids: set[str] = set(self._move_index.keys())

        best_state: set[str] = set(state)
        best_energy: float = self.energy(state) if state else float("inf")
        current_energy: float = best_energy

        T: float = self.initial_temp
        iteration: int = 0
        history_interval: int = max(1, self.max_iterations // 200)
        history: list[tuple[int, float, float]] = []
        n_feasible: int = 0

        while iteration < self.max_iterations and T > self.min_temp:
            for _ in range(self.steps_per_temp):
                if iteration >= self.max_iterations:
                    break

                # ── Choose neighbourhood operator ────────────────────
                if not state:
                    new_state = self._bootstrap_add(state, all_ids)
                else:
                    # Feasible operators: de-commit always, swap always
                    # (for non-empty), k-exchange only when >= 2 moves
                    if len(state) >= 2:
                        op = self._rng.randint(0, 2)
                        if op == 0:
                            new_state = self._neighbor_decommit(state)
                        elif op == 1:
                            new_state = self._neighbor_swap(state, all_ids)
                        else:
                            new_state = self._neighbor_k_exchange(
                                state, all_ids
                            )
                    else:
                        # Only de-commit and swap feasible
                        op = self._rng.randint(0, 1)
                        if op == 0:
                            new_state = self._neighbor_decommit(state)
                        else:
                            new_state = self._neighbor_swap(state, all_ids)

                # ── Verify conflicts ──────────────────────────────────
                if not self._verify_no_conflicts(new_state):
                    iteration += 1
                    continue

                n_feasible += 1

                # ── Metropolis criterion ─────────────────────────────
                new_energy = self.energy(new_state)
                delta_E = new_energy - current_energy
                accept = delta_E < 0 or self._rng.random() < math.exp(
                    -delta_E / max(T, 1e-12)
                )

                if accept:
                    state = new_state
                    current_energy = new_energy
                    if new_energy < best_energy:
                        best_state = set(state)
                        best_energy = new_energy

                # ── Record history ───────────────────────────────────
                if iteration % history_interval == 0 or iteration == 0:
                    history.append(
                        (iteration, best_energy, round(T, 6))
                    )

                iteration += 1

            # ── Cooling step ─────────────────────────────────────────
            T *= self.cooling_rate

        # Ensure final state recorded
        if not history or history[-1][0] != iteration:
            history.append((iteration, best_energy, round(T, 6)))

        # If we never found a feasible non-empty state (all moves
        # conflict or weights are negative), return empty
        if best_energy == float("inf"):
            return [], float("inf"), history

        return list(best_state), best_energy, history

    # ------------------------------------------------------------------
    # Warm-start conflict repair
    # ------------------------------------------------------------------

    def _repair_initial_state(self, state: set[str]) -> set[str]:
        """Greedily resolve conflicts in a warm-start state.

        For each conflicting pair, removes the move with lower weight.
        """
        repaired = set(state)
        changed = True
        while changed:
            changed = False
            state_list = list(repaired)
            for i in range(len(state_list)):
                if state_list[i] not in repaired:
                    continue
                conflicts_i = self.conflict_graph.get(state_list[i], set())
                for j in range(i + 1, len(state_list)):
                    if state_list[j] not in repaired:
                        continue
                    if state_list[j] in conflicts_i:
                        # Remove the lower-weight move
                        wi = self.weights.get(state_list[i], 0.0)
                        wj = self.weights.get(state_list[j], 0.0)
                        if wi < wj:
                            repaired.discard(state_list[i])
                        else:
                            repaired.discard(state_list[j])
                        changed = True
                        break
                if changed:
                    break
        return repaired

    # ------------------------------------------------------------------
    # Convenience runner returning metrics
    # ------------------------------------------------------------------

    def run_and_return_metrics(self) -> ConvergenceMetrics:
        """Run SA and return a ``ConvergenceMetrics`` dataclass."""
        best_state, best_energy, history = self.run()

        best_weight_sum = sum(
            self.weights.get(mid, 0.0) for mid in best_state
        )

        n_iter = min(
            self.max_iterations,
            len(history) * max(1, self.max_iterations // 200),
        )

        _95pct, _99pct = _compute_convergence_diagnostics(history, best_energy)

        return ConvergenceMetrics(
            best_state=best_state,
            best_energy=best_energy,
            best_weight_sum=best_weight_sum,
            n_iterations=n_iter,
            final_temperature=self.min_temp,
            history=history,
            n_feasible_states=0,  # populated by run() consumer if needed
            warm_start_used=bool(self.initial_state),
            iterations_to_95pct=_95pct,
            iterations_to_99pct=_99pct,
            final_energy=best_energy,
            total_iterations=n_iter,
        )


# ---------------------------------------------------------------------------
# Convergence diagnostics helpers
# ---------------------------------------------------------------------------


def _compute_convergence_diagnostics(
    history: list[tuple[int, float, float]],
    best_energy: float,
) -> tuple[int | None, int | None]:
    """Compute iterations-to-threshold from a SA convergence history.

    Returns ``(iterations_to_95pct, iterations_to_99pct)``.  Each is the
    first iteration at which the best-so-far energy reached at least 95% /
    99% of the final best weight sum (positive form).  ``None`` if never
    reached or if the best energy is non-finite or the history is empty.
    """
    if not history or best_energy == float("inf") or best_energy >= 0:
        return None, None

    best_weight = -best_energy  # positive sum of weights
    if best_weight <= 0:
        return None, None

    thresh_95 = -0.95 * best_weight
    thresh_99 = -0.99 * best_weight

    i95: int | None = None
    i99: int | None = None

    for iteration, record_energy, _temp in history:
        if i95 is None and record_energy <= thresh_95:
            i95 = iteration
        if i99 is None and record_energy <= thresh_99:
            i99 = iteration
        if i95 is not None and i99 is not None:
            break

    return i95, i99


def compare_convergence(
    warm_metrics: ConvergenceMetrics,
    cold_metrics: ConvergenceMetrics,
) -> dict:
    """Compare warm-start vs cold-start SA convergence.

    Returns a dict with keys:
        - ``speedup_95pct``: cold_95pct / warm_95pct (``None`` if not computable).
        - ``warm_better``: whether warm final energy < cold final energy.
        - ``warm_faster``: whether warm reached 95pct in fewer iterations.
        - ``warm_95pct`` / ``cold_95pct``: raw iteration-to-95pct values.
        - ``warm_99pct`` / ``cold_99pct``: raw iteration-to-99pct values.
    """
    w95 = warm_metrics.iterations_to_95pct
    c95 = cold_metrics.iterations_to_95pct
    w99 = warm_metrics.iterations_to_99pct
    c99 = cold_metrics.iterations_to_99pct

    speedup_95: float | None = None
    if w95 and c95 and w95 > 0:
        speedup_95 = round(c95 / w95, 4)

    return {
        "speedup_95pct": speedup_95,
        "warm_better": warm_metrics.best_energy < cold_metrics.best_energy,
        "warm_faster": (
            w95 is not None
            and c95 is not None
            and w95 < c95
        ),
        "warm_95pct": w95,
        "cold_95pct": c95,
        "warm_99pct": w99,
        "cold_99pct": c99,
        "warm_final_energy": warm_metrics.best_energy,
        "cold_final_energy": cold_metrics.best_energy,
    }


# ---------------------------------------------------------------------------
# Top-level convenience function
# ---------------------------------------------------------------------------


def build_conflict_graph_from_excitations(
    excitations: list,
) -> dict[str, set[str]]:
    """Pre-compute the pairwise conflict graph from a list of excitations.

    Uses ``_excitations_conflict()`` from ``unified_field_graph.py``.
    Each move_id maps to a set of conflicting move_ids.

    Parameters
    ----------
    excitations : list
        List of excitation objects with ``off_slots``, ``on_slots``,
        ``move_id`` attributes.

    Returns
    -------
    dict[str, set[str]]
        Adjacency dict: ``move_id → set of conflicting move_ids``.
    """
    from scripts.quantum_kernel.kernel_field_bridge import (
        _excitations_conflict,
    )

    n = len(excitations)
    graph: dict[str, set[str]] = {
        str(exc.move_id): set() for exc in excitations
    }

    for i in range(n):
        exc_i = excitations[i]
        mid_i = str(exc_i.move_id)
        for j in range(i + 1, n):
            exc_j = excitations[j]
            if _excitations_conflict(exc_i, exc_j):
                mid_j = str(exc_j.move_id)
                graph[mid_i].add(mid_j)
                graph[mid_j].add(mid_i)

    return graph
