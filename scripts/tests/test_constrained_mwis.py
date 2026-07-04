"""Tests for constrained MWIS solver (T5).

Verifies:
  - Empty constraints → equivalent to plain MWIS (no regressions).
  - Resource constraints enforce tighter selection.
  - Over-constrained problems return status="over_constrained" (no exception).
  - Multiple constraints with mixed senses work together.
  - Empty constraint list handled gracefully.
  - Solution provably satisfies all constraints.
  - GraphResult input path works correctly.
"""

from __future__ import annotations

import unittest

import networkx as nx

from scripts.quantum_kernel.constrained_mwis import solve_constrained_mwis
from scripts.quantum_kernel.kernel_field_bridge import GraphResult, ResourceConstraint
from scripts.mwis.classical_baselines import solve_exact_mwis


# ═══════════════════════════════════════════════════════════════════════════════
# Helper — build a small test graph with weighted nodes
# ═══════════════════════════════════════════════════════════════════════════════


def _make_test_graph(
    edges: list[tuple[str, str]],
    weights: dict[str, float],
) -> nx.Graph:
    """Create an ``nx.Graph`` with weighted nodes."""
    G = nx.Graph()
    for node, w in weights.items():
        G.add_node(node, weight=w)
    G.add_edges_from(edges)
    return G


# ═══════════════════════════════════════════════════════════════════════════════
# Test cases
# ═══════════════════════════════════════════════════════════════════════════════


class TestConstrainedMWIS(unittest.TestCase):
    """Core test suite for solve_constrained_mwis()."""

    # ── graph fixtures ──────────────────────────────────────────────────────

    @staticmethod
    def _triangle_graph() -> tuple[nx.Graph, dict[str, float]]:
        """Triangle (3-cycle) — MWIS picks the two heaviest non-adjacent.

        Edges:  A-B, B-C, C-A  (all pairs conflict)
        Weights: A=10, B=5, C=3
        Optimal: {A} → objective=10  (A conflicts with both B and C)
        But actually {B, C} both have weight 8 if they didn't conflict...
        Wait — all pairs conflict → at most ONE node can be selected.
        Optimal: {A} weight 10.
        """
        edges = [("A", "B"), ("B", "C"), ("C", "A")]
        weights = {"A": 10.0, "B": 5.0, "C": 3.0}
        return _make_test_graph(edges, weights), weights

    @staticmethod
    def _star_graph() -> tuple[nx.Graph, dict[str, float]]:
        r"""Star K_{1,4} — centre conflicts with all leaves.

        Nodes: centre (C), leaves L0..L3
        Edges: C-L0, C-L1, C-L2, C-L3  (no leaf-leaf edges)
        Weights: C=2, L0=7, L1=5, L2=4, L3=3
        Optimal MWIS: all leaves → 7+5+4+3 = 19  (leaves don't conflict)
        """
        edges = [("C", f"L{i}") for i in range(4)]
        weights = {"C": 2.0, **{f"L{i}": w for i, w in enumerate([7.0, 5.0, 4.0, 3.0])}}
        return _make_test_graph(edges, weights), weights

    @staticmethod
    def _independent_set_graph() -> tuple[nx.Graph, dict[str, float]]:
        """Edgeless graph with 5 nodes — all can be selected."""
        weights = {f"N{i}": float(i + 1) for i in range(5)}  # 1,2,3,4,5
        G = nx.Graph()
        for node, w in weights.items():
            G.add_node(node, weight=w)
        return G, weights

    # ── tests ───────────────────────────────────────────────────────────────

    def test_empty_constraints_equivalent_to_plain_mwis(self):
        """No resource constraints → same result as solve_exact_mwis()."""
        G, weights = self._star_graph()
        # Constrained with no constraints
        res = solve_constrained_mwis(G, weights, [])
        # Reference: classical exact MWIS
        ref = solve_exact_mwis(G)

        self.assertIn(res["status"], ("optimal", "feasible"))
        self.assertTrue(ref["success"])
        # Both should select the same set (all leaves in star)
        self.assertEqual(
            set(res["selected_move_ids"]),
            set(ref["selected_nodes"]),
            "Empty-constraint solver should match exact MWIS",
        )
        self.assertAlmostEqual(res["objective"], ref["optimal_value"], places=4)

    def test_constraint_limits_selection(self):
        """A ≤ cap forces fewer moves than unconstrained MWIS."""
        G, weights = self._star_graph()  # unconstrained: all 4 leaves = 19
        # Constraint: pick at most 2 leaves
        rc = ResourceConstraint(
            name="cap_2",
            sense="<=",
            coefficients={f"L{i}": 1.0 for i in range(4)},
            rhs=2.0,
        )
        res = solve_constrained_mwis(G, weights, [rc])
        self.assertIn(res["status"], ("optimal", "feasible"))
        # Should select at most 2 leaves (best: L0=7, L1=5 → 12)
        self.assertLessEqual(res["n_selected"], 2)
        # Verify constraint: sum of L_i selection ≤ 2
        leaf_count = sum(
            1 for m in res["selected_move_ids"] if m.startswith("L")
        )
        self.assertLessEqual(leaf_count, 2)

    def test_over_constrained_graceful(self):
        """Impossible constraints → status='over_constrained', not exception."""
        G, weights = self._triangle_graph()  # at most 1 node (all conflict)

        # Contradiction: x_A ≥ 1  AND  sum(all) ≤ 0
        rc1 = ResourceConstraint(
            name="must_pick_A",
            sense=">=",
            coefficients={"A": 1.0},
            rhs=1.0,
        )
        rc2 = ResourceConstraint(
            name="nothing_allowed",
            sense="<=",
            coefficients={"A": 1.0, "B": 1.0, "C": 1.0},
            rhs=0.0,
        )
        res = solve_constrained_mwis(G, weights, [rc1, rc2])
        self.assertEqual(res["status"], "over_constrained")
        self.assertIsNone(res["objective"])
        self.assertEqual(res["selected_move_ids"], [])
        self.assertEqual(res["n_selected"], 0)

    def test_multiple_constraints_combined(self):
        """Mixed ≤ and ≥ constraints applied together."""
        G, weights = self._independent_set_graph()  # all 5 selectable
        # Constraints:
        #   1) N0 + N1 + N2 >= 2   (pick at least 2 from first 3)
        #   2) N3 + N4 <= 1         (pick at most 1 from last 2)
        #   3) N0 + N4 >= 1         (must pick at least one of N0 or N4)
        rc1 = ResourceConstraint(
            name="at_least_2_front",
            sense=">=",
            coefficients={"N0": 1.0, "N1": 1.0, "N2": 1.0},
            rhs=2.0,
        )
        rc2 = ResourceConstraint(
            name="at_most_1_back",
            sense="<=",
            coefficients={"N3": 1.0, "N4": 1.0},
            rhs=1.0,
        )
        rc3 = ResourceConstraint(
            name="must_pick_endpoint",
            sense=">=",
            coefficients={"N0": 1.0, "N4": 1.0},
            rhs=1.0,
        )
        res = solve_constrained_mwis(G, weights, [rc1, rc2, rc3])
        self.assertIn(res["status"], ("optimal", "feasible"))

        selected = set(res["selected_move_ids"])
        # Verify each constraint
        # rc1: N0+N1+N2 >= 2
        front = {"N0", "N1", "N2"}
        self.assertGreaterEqual(len(selected & front), 2)
        # rc2: N3+N4 <= 1
        back = {"N3", "N4"}
        self.assertLessEqual(len(selected & back), 1)
        # rc3: N0+N4 >= 1
        self.assertGreaterEqual(len(selected & {"N0", "N4"}), 1)

    def test_empty_constraints_list(self):
        """Empty resource_constraints list → works like plain MWIS."""
        G, weights = self._triangle_graph()
        res = solve_constrained_mwis(G, weights, [])
        self.assertIn(res["status"], ("optimal", "feasible"))
        # Triangle: at most one node selected
        self.assertLessEqual(res["n_selected"], 1)
        # Best node is A with weight 10
        if res["n_selected"] == 1:
            self.assertAlmostEqual(res["objective"], 10.0, places=4)

    def test_coefficient_correctness(self):
        """Constraint with non-unit coefficients is satisfied by solution."""
        G, weights = self._independent_set_graph()  # N0..N4, weights 1..5
        # Weighted budget: 2*N0 + 3*N1 <= 10
        # If we pick N0(1)+N1(2)=5, cost=2*1+3*2=8 ≤10  ✓
        # If we pick N1(2)+N2(3)=5, cost=3*2+0*3=6 ≤10    ✓
        # All 5: cost=2*1+3*2+0*3+0*4+0*5=8 ≤10           ✓
        rc = ResourceConstraint(
            name="weighted_budget",
            sense="<=",
            coefficients={"N0": 2.0, "N1": 3.0},
            rhs=10.0,
        )
        res = solve_constrained_mwis(G, weights, [rc])
        self.assertIn(res["status"], ("optimal", "feasible"))
        # Verify the constraint
        cost = sum(
            rc.coefficients.get(m, 0.0) for m in res["selected_move_ids"]
        )
        self.assertLessEqual(cost, rc.rhs)

    def test_graph_result_input(self):
        """GraphResult input path works correctly."""
        # Build a GraphResult that matches a 3-node path: A-B-C
        # Nodes: A(weight 10), B(5), C(3)
        # Edges: A-B, B-C
        weights = {"A": 10.0, "B": 5.0, "C": 3.0}
        move_ids = sorted(weights.keys())  # ["A","B","C"]
        adjacency = [
            [1],     # A -> B
            [0, 2],  # B -> A, C
            [1],     # C -> B
        ]
        gr = GraphResult(
            n_nodes=3,
            n_edges=2,
            density=2 / 3,
            max_degree=2,
            components=1,
            coefficient_range={"min": -10.0, "max": 5.0, "U_penalty": 100.0},
            node_weights=[10.0, 5.0, 3.0],
            adjacency=adjacency,
        )
        res = solve_constrained_mwis(gr, weights, [])
        self.assertIn(res["status"], ("optimal", "feasible"))
        # Path A-B-C: edges A-B, B-C → MWIS = {A, C} weight 13
        selected = set(res["selected_move_ids"])
        # Either {A, C} (weight 13) or something consistent
        self.assertLessEqual(res["n_selected"], 2)
        self.assertNotIn("B", selected) if res["n_selected"] == 2 else None
        if res["n_selected"] == 2:
            self.assertAlmostEqual(res["objective"], 13.0, places=4)

    def test_graph_result_with_constraints(self):
        """GraphResult + resource constraints → solution satisfies them."""
        weights = {"A": 10.0, "B": 5.0, "C": 3.0}
        adjacency = [[1], [0, 2], [1]]  # path A-B-C
        gr = GraphResult(
            n_nodes=3,
            n_edges=2,
            density=2 / 3,
            max_degree=2,
            components=1,
            coefficient_range={"min": -10.0, "max": 5.0, "U_penalty": 100.0},
            node_weights=[10.0, 5.0, 3.0],
            adjacency=adjacency,
        )
        # Constraint: A + C >= 1 — must pick at least one endpoint
        rc = ResourceConstraint(
            name="endpoint",
            sense=">=",
            coefficients={"A": 1.0, "C": 1.0},
            rhs=1.0,
        )
        res = solve_constrained_mwis(gr, weights, [rc])
        self.assertIn(res["status"], ("optimal", "feasible"))
        selected = set(res["selected_move_ids"])
        self.assertTrue("A" in selected or "C" in selected)

    def test_over_constrained_via_contradictory_edges_and_constraints(self):
        """Constraint + pairwise edges together cause infeasibility."""
        G, weights = self._triangle_graph()
        # Triangle: all pairs conflict → at most 1 node.
        # Add constraint: A + B >= 2 → infeasible (can't pick both A and B)
        rc = ResourceConstraint(
            name="need_both",
            sense=">=",
            coefficients={"A": 1.0, "B": 1.0},
            rhs=2.0,
        )
        res = solve_constrained_mwis(G, weights, [rc])
        self.assertEqual(res["status"], "over_constrained")

    def test_empty_graph(self):
        """Empty graph returns status='empty'."""
        G = nx.Graph()
        res = solve_constrained_mwis(G, {}, [])
        self.assertEqual(res["status"], "empty")
        self.assertEqual(res["n_nodes"], 0)
        self.assertEqual(res["objective"], 0.0)

    def test_single_node_no_edges(self):
        """Single node with no edges → trivially selected."""
        weights = {"X": 42.0}
        G = nx.Graph()
        G.add_node("X", weight=42.0)
        res = solve_constrained_mwis(G, weights, [])
        self.assertIn(res["status"], ("optimal", "feasible"))
        self.assertEqual(res["selected_move_ids"], ["X"])
        self.assertAlmostEqual(res["objective"], 42.0, places=4)

    def test_trivially_satisfied_constraints_are_skipped(self):
        """Resource constraint with no matching graph nodes is handled.

        E.g., 0 <= 100 is trivially satisfied — shouldn't crash.
        """
        G, weights = self._triangle_graph()
        rc = ResourceConstraint(
            name="ghost_moves",
            sense="<=",
            coefficients={"UNKNOWN_A": 1.0, "UNKNOWN_B": 2.0},
            rhs=100.0,
        )
        # Should work fine — constraint has no variables in the graph, 0<=100 ✓
        res = solve_constrained_mwis(G, weights, [rc])
        self.assertIn(res["status"], ("optimal", "feasible"))
        self.assertLessEqual(res["n_selected"], 1)  # triangle MWIS

    def test_constraint_with_zero_rhs_geq(self):
        """≥ constraint with rhs=0 is always satisfied (0 >= 0)."""
        G, weights = self._independent_set_graph()
        rc = ResourceConstraint(
            name="non_negative",
            sense=">=",
            coefficients={"N0": 1.0},
            rhs=0.0,
        )
        res = solve_constrained_mwis(G, weights, [rc])
        self.assertIn(res["status"], ("optimal", "feasible"))
        self.assertEqual(res["n_selected"], len(weights))  # all 5 selectable

    def test_return_dict_keys(self):
        """Return dict has all expected keys."""
        G, weights = self._star_graph()
        rc = ResourceConstraint(
            name="cap",
            sense="<=",
            coefficients={f"L{i}": 1.0 for i in range(4)},
            rhs=2.0,
        )
        res = solve_constrained_mwis(G, weights, [rc])
        expected_keys = {
            "status",
            "objective",
            "selected_move_ids",
            "n_selected",
            "n_nodes",
            "n_resource_constraints",
            "runtime_s",
            "solver_message",
        }
        self.assertEqual(set(res.keys()), expected_keys)
        self.assertIsInstance(res["runtime_s"], float)
        self.assertGreater(res["runtime_s"], 0)


if __name__ == "__main__":
    unittest.main()
