#!/usr/bin/env python3
"""Tests for AHS-based MWIS solver (Wave 1, Task 5 — adapter).

Covers:
  - N=12 simulator mode end-to-end with post-processing
  - Empty graph → correct empty response
  - Output schema validation (all required keys + correct types)
  - Post-processing: known broken-edge conflicts are resolved
"""

from __future__ import annotations

import unittest

import networkx as nx


class TestAHSMWISSolver(unittest.TestCase):
    """Tests for ``solve_ahs_mwis()``."""

    # ------------------------------------------------------------------
    # Test 1: Simulator mode on N=12 King graph
    # ------------------------------------------------------------------

    def test_sim_n12_basic(self) -> None:
        """Build N=12 King graph, run simulator mode (n_shots=10), check output."""
        from scripts.quantum_kernel.ahs_mwis_solver import solve_ahs_mwis

        # Build 12-node graph: 2 modules × 6 hours, chain edges
        graph = nx.Graph()
        for i in range(12):
            graph.add_node(
                f"n{i}",
                weight=100.0 - i * 8.0,  # descending weights
                module=i // 6,
                hour=10 + i % 6,
            )
        for i in range(11):
            graph.add_edge(f"n{i}", f"n{i + 1}")

        result = solve_ahs_mwis(graph, n_shots=10)

        # Required keys
        for key in ("status", "message", "objective", "selected_moves", "n_selected"):
            self.assertIn(key, result, f"Missing required key: {key}")

        # Positive selection
        self.assertGreater(result["n_selected"], 0, "Expected at least one selected move")
        self.assertIsInstance(result["selected_moves"], list)
        self.assertEqual(result["n_selected"], len(result["selected_moves"]))

        # Post-processing applied (diagnostic fields present)
        self.assertIn("raw_selected", result)
        self.assertIn("post_selected", result)
        self.assertIn("ahs_params", result)
        self.assertIn("ahs_layout", result)

        # Status must be "optimal" since n_selected > 0
        self.assertEqual(result["status"], "optimal")

        # Objective must match sum of weights of selected moves
        obj_from_weights = sum(
            graph.nodes[n].get("weight", 0.0) for n in result["selected_moves"]
        )
        self.assertAlmostEqual(
            result["objective"],
            obj_from_weights,
            msg="objective does not match sum of selected weights",
        )

    # ------------------------------------------------------------------
    # Test 2: Empty graph
    # ------------------------------------------------------------------

    def test_empty_graph(self) -> None:
        """Empty graph → status='empty', zero selections."""
        from scripts.quantum_kernel.ahs_mwis_solver import solve_ahs_mwis

        result = solve_ahs_mwis(nx.Graph())
        self.assertEqual(result["status"], "empty")
        self.assertEqual(result["objective"], 0.0)
        self.assertEqual(result["selected_moves"], [])
        self.assertEqual(result["n_selected"], 0)

    # ------------------------------------------------------------------
    # Test 3: Output schema (all required fields + correct types)
    # ------------------------------------------------------------------

    def test_output_schema(self) -> None:
        """All required fields present with correct Python types.

        This test also verifies the schema matches ``solve_exact_mwis_graph()``
        (effective_kernel.py:549-555).
        """
        from scripts.quantum_kernel.ahs_mwis_solver import solve_ahs_mwis

        graph = nx.Graph()
        for i in range(5):
            graph.add_node(f"n{i}", weight=10.0 * (i + 1), module=0, hour=i)
        for i in range(4):
            graph.add_edge(f"n{i}", f"n{i + 1}")

        result = solve_ahs_mwis(graph, n_shots=10)

        # Required fields from effective_kernel.py:549-555
        REQUIRED_TYPES: dict[str, type] = {
            "status": str,
            "message": str,
            "objective": float,
            "selected_moves": list,
            "n_selected": int,
        }

        for key, expected_type in REQUIRED_TYPES.items():
            self.assertIn(key, result, f"Missing required key: {key}")
            self.assertIsInstance(
                result[key],
                expected_type,
                f"Key '{key}' has type {type(result[key]).__name__}, expected {expected_type.__name__}",
            )

        # selected_moves must be list of str
        for item in result["selected_moves"]:
            self.assertIsInstance(item, str)

        # len consistency
        self.assertEqual(result["n_selected"], len(result["selected_moves"]))

        # Diagnostic fields present (optional but expected)
        for diag_key in ("raw_selected", "post_selected", "n_valid_shots", "n_atom_loss"):
            self.assertIn(diag_key, result, f"Missing diagnostic key: {diag_key}")

    # ------------------------------------------------------------------
    # Test 4: Post-processing actually resolves broken-edge conflicts
    # ------------------------------------------------------------------

    def test_post_processing_applied(self) -> None:
        """Build a graph where we KNOW there will be broken-edge conflicts
        and verify the final ``selected_moves`` set has no broken-edge violations.

        We use a small graph with 2 modules × 3 hours, which will fold into
        2 rows and produce at least one inter-row Chebyshev ≤1 edge.
        """
        from scripts.quantum_kernel.ahs_mwis_solver import solve_ahs_mwis

        graph = nx.Graph()
        # 2 modules × 3 hours = 6 nodes
        # Module 0: hours 10, 11, 12
        # Module 1: hours 10, 11, 12
        graph.add_node("a", weight=100.0, module=0, hour=10)
        graph.add_node("b", weight=80.0, module=0, hour=11)
        graph.add_node("c", weight=60.0, module=0, hour=12)
        graph.add_node("d", weight=40.0, module=1, hour=10)
        graph.add_node("e", weight=20.0, module=1, hour=11)
        graph.add_node("f", weight=10.0, module=1, hour=12)

        # King-graph edges: Chebyshev ≤ 1
        king_edges = [
            ("a", "b"), ("a", "d"), ("b", "c"), ("b", "d"), ("b", "e"),
            ("c", "e"), ("c", "f"),
            ("d", "e"), ("e", "f"),
        ]
        for u, v in king_edges:
            graph.add_edge(u, v)

        result = solve_ahs_mwis(graph, n_shots=10)

        # Assert post-processing was applied: raw and post differ or are valid
        self.assertIn("raw_selected", result)
        self.assertIn("post_selected", result)
        self.assertEqual(result["post_selected"], result["selected_moves"])

        # Verify no broken-edge conflicts in final selected set
        # (we can check this by ensuring selected set is an independent set
        # when considering all original King-graph edges — this is a strong check)
        selected_set = set(result["selected_moves"])
        for u, v in king_edges:
            self.assertFalse(
                u in selected_set and v in selected_set,
                f"Conflict not resolved: both {u} and {v} selected after post-processing",
            )

    # ------------------------------------------------------------------
    # Test 5: Hardware mode stub returns blocked status
    # ------------------------------------------------------------------

    def test_hardware_mode_stub(self) -> None:
        """Hardware mode with default gate evidence returns hardware_blocked."""
        from scripts.quantum_kernel.ahs_mwis_solver import solve_ahs_mwis

        graph = nx.Graph()
        graph.add_node("x", weight=1.0, module=0, hour=0)
        result = solve_ahs_mwis(graph, use_hardware=True)

        self.assertEqual(result["status"], "hardware_blocked")
        self.assertIn("message", result)
        # Required output schema still satisfied
        self.assertIn("objective", result)
        self.assertIn("selected_moves", result)
        self.assertIn("n_selected", result)


if __name__ == "__main__":
    unittest.main()
