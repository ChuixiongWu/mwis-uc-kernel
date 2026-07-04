#!/usr/bin/env python3
"""Tests for AHS broken-edge post-processor (Wave 1, Task 2).

Covers:
  - No conflicts: all selected nodes are non-conflicting → all preserved
  - All conflicts: every pair conflicts → only highest-weight node survives
  - Mixed: some conflicts, some non-conflicting → correct greedy resolution
  - Empty selected_ids → empty set returned
  - Tie-breaking: equal weights → first node in pair is removed
"""

from __future__ import annotations

import unittest

from scripts.quantum_kernel.ahs_broken_edge_post import (
    postprocess_broken_edges,
    postprocess_ahs_sample,
)


class TestBrokenEdgePostprocess(unittest.TestCase):
    """Tests for postprocess_broken_edges()."""

    # ------------------------------------------------------------------
    # Test 1: No conflicts — all nodes preserved
    # ------------------------------------------------------------------

    def test_no_conflicts(self) -> None:
        """Broken edges that don't involve selected nodes are ignored."""
        selected = {"a", "b", "c"}
        edges = [("a", "x"), ("y", "z")]  # x, y, z not selected
        weights = {"a": 10.0, "b": 5.0, "c": 1.0}

        result = postprocess_broken_edges(selected, edges, weights)
        self.assertEqual(result, {"a", "b", "c"})

    def test_no_broken_edges_at_all(self) -> None:
        """Empty broken_edges list → no removals."""
        selected = {"a", "b", "c"}
        result = postprocess_broken_edges(selected, [], {"a": 1.0, "b": 2.0, "c": 3.0})
        self.assertEqual(result, {"a", "b", "c"})

    # ------------------------------------------------------------------
    # Test 2: All conflicts — only max-weight node survives
    # ------------------------------------------------------------------

    def test_all_conflicts(self) -> None:
        """Complete K3 triangle: only the highest-weight node survives."""
        selected = {"a", "b", "c"}
        edges = [("a", "b"), ("a", "c"), ("b", "c")]
        weights = {"a": 10.0, "b": 5.0, "c": 1.0}

        result = postprocess_broken_edges(selected, edges, weights)
        self.assertEqual(result, {"a"})

    def test_all_conflicts_reverse_order(self) -> None:
        """Different weight ordering: max-weight is in the middle."""
        selected = {"a", "b", "c"}
        edges = [("a", "b"), ("a", "c"), ("b", "c")]
        weights = {"a": 1.0, "b": 10.0, "c": 5.0}

        result = postprocess_broken_edges(selected, edges, weights)
        self.assertEqual(result, {"b"})

    # ------------------------------------------------------------------
    # Test 3: Mixed conflicts — correct greedy resolution
    # ------------------------------------------------------------------

    def test_mixed_conflicts(self) -> None:
        """Two disjoint conflicting pairs plus a non-conflicting node.

        Pair (a, b): a has lower weight → a removed.
        Pair (c, d): c has lower weight → c removed.
        Node e: no conflicts → preserved.
        """
        selected = {"a", "b", "c", "d", "e"}
        edges = [("a", "b"), ("c", "d")]
        weights = {"a": 5.0, "b": 10.0, "c": 2.0, "d": 8.0, "e": 1.0}

        result = postprocess_broken_edges(selected, edges, weights)
        self.assertEqual(result, {"b", "d", "e"})

    def test_mixed_overlapping_chain(self) -> None:
        """Chain A-B-C where A-B and B-C conflict.

        Weights: A=10, B=1, C=5.
        First pass: (A,B) → B removed (lower). Then (B,C) already resolved.
        Result: {A, C} — no conflicts remain.
        """
        selected = {"a", "b", "c"}
        edges = [("a", "b"), ("b", "c")]
        weights = {"a": 10.0, "b": 1.0, "c": 5.0}

        result = postprocess_broken_edges(selected, edges, weights)
        self.assertEqual(result, {"a", "c"})

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_empty_selected(self) -> None:
        """Empty selected_ids → empty set."""
        result = postprocess_broken_edges(set(), [("a", "b")], {"a": 1.0, "b": 2.0})
        self.assertEqual(result, set())

    def test_tie_equal_weights(self) -> None:
        """Equal weights: first node in pair is removed (deterministic)."""
        selected = {"a", "b"}
        edges = [("a", "b")]
        weights = {"a": 5.0, "b": 5.0}

        result = postprocess_broken_edges(selected, edges, weights)
        # weights.get("a") <= weights.get("b") → remove "a"
        self.assertEqual(result, {"b"})

    def test_missing_weight_defaults_to_zero(self) -> None:
        """Node missing from weights dict defaults to weight 0.0 → removed."""
        selected = {"a", "b"}
        edges = [("a", "b")]
        weights = {"b": 10.0}  # "a" missing → treated as 0.0

        result = postprocess_broken_edges(selected, edges, weights)
        self.assertEqual(result, {"b"})

    # ------------------------------------------------------------------
    # Immutability contract
    # ------------------------------------------------------------------

    def test_does_not_mutate_inputs(self) -> None:
        """The function must not mutate selected_ids or weights."""
        selected = {"a", "b"}
        edges = [("a", "b")]
        weights = {"a": 1.0, "b": 10.0}

        selected_copy = set(selected)
        weights_copy = dict(weights)

        _ = postprocess_broken_edges(selected, edges, weights)
        self.assertEqual(selected, selected_copy)
        self.assertEqual(weights, weights_copy)


class TestPostprocessAHSSample(unittest.TestCase):
    """Tests for the enhanced ``postprocess_ahs_sample()`` pipeline.

    Covers the three new phases on top of the original Ebadi-style removal:
      (a) Negative-weight pruning: a selected node with weight ≤ 0 and no
          conflicts is removed.
      (b) Greedy augmentation: a non-selected node with positive weight and
          no conflicts (against the full graph) is added.
      (c) Combined scenario: conflict pair + negative-weight non-conflicting
          node + addable positive-weight node — all three behaviors compose.
    """

    # ------------------------------------------------------------------
    # Test (a): Negative-weight node gets pruned
    # ------------------------------------------------------------------

    def test_negative_weight_pruned(self) -> None:
        """A non-conflicting negative-weight selected node is pruned."""
        selected = {"a", "neg"}
        broken_edges: list[tuple[str, str]] = []
        all_edges: set[tuple[str, str]] = set()
        weights = {"a": 10.0, "neg": -5.0}

        result = postprocess_ahs_sample(
            selected, broken_edges, all_edges, weights,
            candidate_nodes=None,
        )
        self.assertEqual(result, {"a"})

    def test_negative_weight_zero_pruned(self) -> None:
        """A weight==0.0 node is also pruned (≤ 0 threshold)."""
        selected = {"a", "zero"}
        broken_edges: list[tuple[str, str]] = []
        all_edges: set[tuple[str, str]] = set()
        weights = {"a": 10.0, "zero": 0.0}

        result = postprocess_ahs_sample(
            selected, broken_edges, all_edges, weights,
            candidate_nodes=None,
        )
        self.assertEqual(result, {"a"})

    # ------------------------------------------------------------------
    # Test (b): Addable positive-weight node is augmented
    # ------------------------------------------------------------------

    def test_positive_weight_added(self) -> None:
        """A non-selected, non-conflicting node with positive weight is added."""
        selected = {"a"}
        broken_edges: list[tuple[str, str]] = []
        all_edges: set[tuple[str, str]] = {("b", "c")}  # b conflicts with c, but not with a
        weights = {"a": 10.0, "b": 8.0, "c": 3.0}
        all_nodes = {"a", "b", "c"}

        result = postprocess_ahs_sample(
            selected, broken_edges, all_edges, weights,
            candidate_nodes=all_nodes,
        )
        # b has positive weight and no conflict with a → should be added
        # c has positive weight but conflicts with b → should NOT be added
        self.assertIn("b", result)
        self.assertNotIn("c", result)
        self.assertEqual(result, {"a", "b"})

    def test_negative_weight_not_added(self) -> None:
        """A non-selected node with negative weight is NOT added."""
        selected = {"a"}
        broken_edges: list[tuple[str, str]] = []
        all_edges: set[tuple[str, str]] = set()
        weights = {"a": 10.0, "neg": -5.0}
        all_nodes = {"a", "neg"}

        result = postprocess_ahs_sample(
            selected, broken_edges, all_edges, weights,
            candidate_nodes=all_nodes,
        )
        self.assertEqual(result, {"a"})

    # ------------------------------------------------------------------
    # Test (c): Combined scenario — conflict + negative-weight + addable
    # ------------------------------------------------------------------

    def test_combined_scenario(self) -> None:
        """All three behaviors compose correctly.

        Setup:
          - (a, b) is a broken-edge conflict pair → a removed (lower weight).
          - "neg" has weight -1 but no conflicts → pruned in Phase 3.
          - "addable" has weight 8, no conflicts with surviving set → added in Phase 4.
          - "blocked" has weight 5 but conflicts with "addable" → NOT added.
        """
        selected = {"a", "b", "neg"}
        broken_edges = [("a", "b")]
        all_edges = {("a", "b"), ("addable", "blocked")}
        weights = {"a": 5.0, "b": 10.0, "neg": -1.0, "addable": 8.0, "blocked": 5.0}
        all_nodes = {"a", "b", "neg", "addable", "blocked"}

        result = postprocess_ahs_sample(
            selected, broken_edges, all_edges, weights,
            candidate_nodes=all_nodes,
        )

        # Phase 1: (a, b) → a removed → {b, neg}
        # Phase 2: no full-graph conflicts beyond (a,b) already resolved
        # Phase 3: neg has weight -1 → pruned → {b}
        # Phase 4: addable (8) > blocked (5), addable not conflicting with b → {b, addable}
        #          blocked conflicts with addable → skipped
        self.assertEqual(result, {"b", "addable"})

    def test_combined_without_candidates(self) -> None:
        """Combined scenario without candidate_nodes skips augmentation."""
        selected = {"a", "b", "neg"}
        broken_edges = [("a", "b")]
        all_edges = {("a", "b"), ("addable", "blocked")}
        weights = {"a": 5.0, "b": 10.0, "neg": -1.0, "addable": 8.0, "blocked": 5.0}

        result = postprocess_ahs_sample(
            selected, broken_edges, all_edges, weights,
            candidate_nodes=None,
        )
        # Phase 1-3 only: {b, neg} → {b} (neg pruned)
        self.assertEqual(result, {"b"})

    # ------------------------------------------------------------------
    # Immutability contract
    # ------------------------------------------------------------------

    def test_does_not_mutate_inputs(self) -> None:
        """postprocess_ahs_sample must not mutate any input collections."""
        selected = {"a", "b", "neg"}
        broken_edges = [("a", "b")]
        all_edges = {("a", "b")}
        weights = {"a": 5.0, "b": 10.0, "neg": -1.0}
        all_nodes = {"a", "b", "neg", "addable"}

        selected_copy = set(selected)
        broken_copy = list(broken_edges)
        all_edges_copy = set(all_edges)
        weights_copy = dict(weights)
        all_nodes_copy = set(all_nodes)

        _ = postprocess_ahs_sample(
            selected, broken_edges, all_edges, weights,
            candidate_nodes=all_nodes,
        )

        self.assertEqual(selected, selected_copy)
        self.assertEqual(broken_edges, broken_copy)
        self.assertEqual(all_edges, all_edges_copy)
        self.assertEqual(weights, weights_copy)
        self.assertEqual(all_nodes, all_nodes_copy)


if __name__ == "__main__":
    unittest.main()
