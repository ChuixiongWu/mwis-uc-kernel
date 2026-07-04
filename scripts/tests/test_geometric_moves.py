#!/usr/bin/env python3
"""TDD tests for geometric_moves.py — geometry-native move vocabulary.

Tests follow the RED→GREEN discipline:
  1. Test a) every emitted move has a valid (module_id, hour) cell
  2. Test b) conflict edges only between cells with Chebyshev distance ≤ 1
  3. Test c) multi-atom moves excluded + appear in exclusion log
  4. Test d) trivial input (1 module, 3 hours) — verify graph structure manually
"""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any


class TestGeometricMoveGraph(unittest.TestCase):
    """Geometry-native move graph invariants."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build a small synthetic reference with 2 modules, 5 hours."""
        cls.N_EL = 2  # modules
        cls.T_HOURS = 5  # hours
        cls.prices = [50.0, 120.0, 80.0, 200.0, 60.0]

        # Module 0: ON at hours 0, 2, 4; OFF at 1, 3
        # Module 1: ON at hours 1, 3; OFF at 0, 2, 4
        cls.reference: dict[str, int] = {}
        for m in range(cls.N_EL):
            for h in range(cls.T_HOURS):
                cls.reference[f"u_EL_{m}_{h}"] = 0
        cls.reference["u_EL_0_0"] = 1
        cls.reference["u_EL_0_2"] = 1
        cls.reference["u_EL_0_4"] = 1
        cls.reference["u_EL_1_1"] = 1
        cls.reference["u_EL_1_3"] = 1

        # Import here so the test module can be imported before
        # geometric_moves.py exists (RED phase).
        try:
            from scripts.geometric_kernel.geometric_moves import (
                GeometricMoveGraph,
                build_geometric_move_graph,
            )
            cls.graph: GeometricMoveGraph = build_geometric_move_graph(
                reference=cls.reference,
                prices=cls.prices,
                top_k=20,
            )
            cls._graph_available = True
        except ImportError:
            cls._graph_available = False

    def _require_graph(self) -> Any:
        """Fail cleanly if geometric_moves.py is not yet written (RED phase)."""
        if not self._graph_available:
            self.skipTest("geometric_moves.py not yet implemented (RED phase)")
        return self.graph

    # ── Test a: single-cell mapping ────────────────────────────────────────

    def test_a_every_move_has_valid_cell(self) -> None:
        """Each emitted move maps to exactly one (module_id, hour) cell."""
        graph = self._require_graph()
        move_to_cell = graph.move_to_cell

        self.assertGreater(len(graph.nodes), 0,
                           "Expected non-empty move set from non-trivial reference")

        for move_id in graph.nodes:
            with self.subTest(move_id=move_id):
                self.assertIn(move_id, move_to_cell,
                              f"move {move_id} missing from move_to_cell map")
                cell = move_to_cell[move_id]
                self.assertIsInstance(cell, tuple,
                                      f"cell for {move_id} is not a tuple: {type(cell)}")
                self.assertEqual(len(cell), 2,
                                 f"cell for {move_id} should be (module, hour), got {cell}")
                module, hour = cell
                self.assertIsInstance(module, int, f"module not int: {type(module)}")
                self.assertIsInstance(hour, int, f"hour not int: {type(hour)}")
                self.assertGreaterEqual(module, 0, f"module negative: {module}")
                self.assertLess(module, self.N_EL, f"module out of range: {module}")
                self.assertGreaterEqual(hour, 0, f"hour negative: {hour}")
                self.assertLess(hour, self.T_HOURS, f"hour out of range: {hour}")

    # ── Test b: Chebyshev conflict rule ────────────────────────────────────

    def test_b_conflict_edges_chebyshev_le_1(self) -> None:
        """Every conflict edge must connect cells with Chebyshev distance ≤ 1."""
        graph = self._require_graph()
        move_to_cell = graph.move_to_cell
        edges = graph.edges

        self.assertGreater(len(edges), 0,
                           "Expected at least one conflict edge in non-trivial graph")

        for a_id, b_id in edges:
            with self.subTest(a=a_id, b=b_id):
                ma, ha = move_to_cell[a_id]
                mb, hb = move_to_cell[b_id]
                chebyshev = max(abs(ma - mb), abs(ha - hb))
                self.assertLessEqual(chebyshev, 1,
                    f"Conflict edge ({a_id}, {b_id}) has Chebyshev={chebyshev} > 1 "
                    f"(cells: ({ma},{ha}) ↔ ({mb},{hb}))")

    def test_b_no_conflict_when_chebyshev_gt_1(self) -> None:
        """Cells with Chebyshev distance > 1 must NOT have a conflict edge."""
        graph = self._require_graph()
        move_to_cell = graph.move_to_cell

        # Build set of edges for O(1) lookup
        edge_set: set[tuple[str, str]] = set()
        for a, b in graph.edges:
            edge_set.add((a, b))
            edge_set.add((b, a))

        nodes = graph.nodes
        if len(nodes) < 2:
            self.skipTest("Not enough nodes to check distant pairs")
            return

        violations: list[str] = []
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                a_id, b_id = nodes[i], nodes[j]
                ma, ha = move_to_cell[a_id]
                mb, hb = move_to_cell[b_id]
                chebyshev = max(abs(ma - mb), abs(ha - hb))
                if chebyshev > 1:
                    if (a_id, b_id) in edge_set:
                        violations.append(
                            f"({a_id}, {b_id}) cells=({ma},{ha})↔({mb},{hb}) Chebyshev={chebyshev}"
                        )

        self.assertEqual(len(violations), 0,
                         f"Found {len(violations)} spurious conflict edges: {violations}")

    # ── Test c: exclusion log ──────────────────────────────────────────────

    def test_c_exclusion_log_present(self) -> None:
        """exclusion_log must exist and document excluded move families."""
        graph = self._require_graph()
        log = graph.exclusion_log

        self.assertIsInstance(log, list, "exclusion_log must be a list")
        self.assertGreater(len(log), 0,
                           "Expected at least one excluded move type documented")

        # Each entry must have move_type and reason
        for entry in log:
            with self.subTest(entry=entry):
                self.assertIn("move_type", entry,
                              f"exclusion log entry missing 'move_type': {entry}")
                self.assertIn("reason", entry,
                              f"exclusion log entry missing 'reason': {entry}")
                self.assertIsInstance(entry["move_type"], str)
                self.assertIsInstance(entry["reason"], str)
                self.assertGreater(len(entry["reason"]), 0,
                                   f"'reason' is empty for {entry['move_type']}")

    def test_c_multi_atom_types_excluded(self) -> None:
        """Multi-cell Hybrid move types must appear in exclusion log."""
        graph = self._require_graph()
        excluded_types = {e["move_type"] for e in graph.exclusion_log}

        # pair_swap touches (i,t) and (j,t) — two cells → must be excluded
        self.assertIn("pair_swap", excluded_types,
                      "pair_swap (2 cells) must be in exclusion log")

        # dc_ls1 touches 4 consecutive hours — multi-cell → excluded
        self.assertIn("dc_ls1", excluded_types,
                      "dc_ls1 (4-hour window) must be in exclusion log")

        # k_exchange touches up to 4 cells — excluded
        self.assertIn("k_exchange", excluded_types,
                      "k_exchange (multi-cell) must be in exclusion log")

    def test_c_surviving_types_not_in_exclusion_log(self) -> None:
        """Single-cell compatible types must NOT be in exclusion log."""
        graph = self._require_graph()
        excluded_types = {e["move_type"] for e in graph.exclusion_log}

        # dc_ls2: single OFF cell — should survive
        self.assertNotIn("dc_ls2", excluded_types,
                         "dc_ls2 is single-cell, should NOT be excluded")
        # delete: single OFF cell
        self.assertNotIn("delete", excluded_types,
                         "delete is single-cell, should NOT be excluded")
        # insert: single ON cell
        self.assertNotIn("insert", excluded_types,
                         "insert is single-cell, should NOT be excluded")
        # clustered_integer n_t±1: single OFF/ON cell
        self.assertNotIn("clustered_integer", excluded_types,
                         "clustered_integer is single-cell, should NOT be excluded")

    # ── Test d: trivial input, manual verification ─────────────────────────

    def test_d_trivial_1_module_3_hours(self) -> None:
        """Trivial input: 1 module, 3 hours, known ground truth."""
        from scripts.geometric_kernel.geometric_moves import (
            build_geometric_move_graph,
        )

        prices_small = [100.0, 200.0, 50.0]
        ref_small: dict[str, int] = {
            "u_EL_0_0": 0,
            "u_EL_0_1": 1,  # ON at hour 1
            "u_EL_0_2": 0,
        }

        graph = build_geometric_move_graph(
            reference=ref_small,
            prices=prices_small,
            top_k=10,
        )

        # We expect:
        #   - delete at (0, 1): OFF move
        #   - insert at (0, 0): ON move
        #   - insert at (0, 2): ON move
        # Total: 3 nodes
        # Conflicts (Chebyshev ≤ 1):
        #   (0,1) ↔ (0,0): Chebyshev = max(0,1) = 1 → edge
        #   (0,1) ↔ (0,2): Chebyshev = max(0,1) = 1 → edge
        #   (0,0) ↔ (0,2): Chebyshev = max(0,2) = 2 → NO edge
        # Expected: 3 nodes, 2 edges

        self.assertEqual(len(graph.nodes), 3,
                         f"Expected 3 moves, got {len(graph.nodes)}: {graph.nodes}")

        # Verify all cells are within bounds (module 0 only)
        for move_id in graph.nodes:
            module, hour = graph.move_to_cell[move_id]
            self.assertEqual(module, 0, f"Only module 0 exists, got module={module}")
            self.assertIn(hour, (0, 1, 2), f"hour {hour} out of [0,1,2]")

        # Verify exactly 2 edges
        self.assertEqual(len(graph.edges), 2,
                         f"Expected 2 conflict edges, got {len(graph.edges)}: {graph.edges}")

        # Verify each edge has Chebyshev ≤ 1
        for a, b in graph.edges:
            ma, ha = graph.move_to_cell[a]
            mb, hb = graph.move_to_cell[b]
            d = max(abs(ma - mb), abs(ha - hb))
            self.assertEqual(d, 1, f"All pairs should be Chebyshev=1, got {d}")

        # Verify (0,0) ↔ (0,2) is NOT an edge
        edge_set = set(graph.edges)
        # We don't know the exact move_ids, so check by cell positions
        for a in graph.nodes:
            for b in graph.nodes:
                if a >= b:
                    continue
                ma, ha = graph.move_to_cell[a]
                mb, hb = graph.move_to_cell[b]
                if (ha == 0 and hb == 2) or (ha == 2 and hb == 0):
                    self.assertNotIn((a, b), edge_set,
                        f"Cells ({ma},{ha})↔({mb},{hb}) Chebyshev=2 should have NO edge")
                    self.assertNotIn((b, a), edge_set,
                        f"Cells ({mb},{hb})↔({ma},{ha}) Chebyshev=2 should have NO edge")

    # ── Atom budget ────────────────────────────────────────────────────────

    def test_e_atom_budget_respected(self) -> None:
        """Graph must respect N ≤ 64 atom budget (Aquila practical limit)."""
        graph = self._require_graph()
        n_nodes = len(graph.nodes)
        self.assertLessEqual(n_nodes, 64,
            f"Atom budget exceeded: {n_nodes} > 64 (Aquila practical limit)")

    # ── Top-k pruning ──────────────────────────────────────────────────────

    def test_f_top_k_pruning(self) -> None:
        """When top_k is small, the graph must contain at most top_k nodes."""
        from scripts.geometric_kernel.geometric_moves import (
            build_geometric_move_graph,
        )

        # Large reference to generate many moves
        prices_big = [100.0 + i * 10 for i in range(24)]
        ref_big: dict[str, int] = {}
        for m in range(6):
            for h in range(24):
                ref_big[f"u_EL_{m}_{h}"] = 1 if (m + h) % 2 == 0 else 0

        for k in [5, 10, 20]:
            with self.subTest(top_k=k):
                graph = build_geometric_move_graph(
                    reference=ref_big,
                    prices=prices_big,
                    top_k=k,
                )
                self.assertLessEqual(len(graph.nodes), k,
                    f"top_k={k} but graph has {len(graph.nodes)} nodes")

    # ── Every node has a weight ────────────────────────────────────────────

    def test_g_node_weights_present(self) -> None:
        """Every node must have an associated weight."""
        graph = self._require_graph()
        for move_id in graph.nodes:
            with self.subTest(move_id=move_id):
                self.assertIn(move_id, graph.node_weights,
                              f"move {move_id} missing from node_weights")
                weight = graph.node_weights[move_id]
                self.assertIsInstance(weight, (int, float),
                                      f"weight for {move_id} is {type(weight)}")


if __name__ == "__main__":
    unittest.main()
