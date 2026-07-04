#!/usr/bin/env python3
"""TDD tests for unit_disk_layout.py — atom coordinate assignment + FOV/spacing.

Tests follow RED→GREEN discipline:
  1. Known-embeddable King-graph subgraph → edge_fraction=1.0, non-edges separated
  2. Known-non-embeddable K5 clique → edge_fraction < 1.0
  3. FOV boundary: atom at (75,76) → fits; (75.1,76) → fails
  4. Min spacing violation caught
"""

from __future__ import annotations

import math
import unittest
from typing import Any


# ── Helper: build a tiny GeometricMoveGraph directly (no import needed) ────────

def _build_mini_graph(
    cells: list[tuple[int, int, str]],  # (module, hour, move_id)
    extra_edges: list[tuple[str, str]] | None = None,
) -> Any:
    """Build a tiny GeometricMoveGraph-like object for testing.

    Only populates the fields needed by unit_disk_layout functions:
    nodes, edges, move_to_cell.
    """
    from dataclasses import dataclass, field

    @dataclass
    class MiniGraph:
        nodes: list[str] = field(default_factory=list)
        edges: list[tuple[str, str]] = field(default_factory=list)
        move_to_cell: dict[str, tuple[int, int]] = field(default_factory=dict)
        node_weights: dict[str, float] = field(default_factory=dict)

    g = MiniGraph()
    for module, hour, mid in cells:
        g.nodes.append(mid)
        g.move_to_cell[mid] = (module, hour)
        g.node_weights[mid] = 1.0

    # Build King edges (Chebyshev ≤ 1) automatically
    n = len(cells)
    for i in range(n):
        mi, hi, idi = cells[i]
        for j in range(i + 1, n):
            mj, hj, idj = cells[j]
            cheb = max(abs(mi - mj), abs(hi - hj))
            if cheb <= 1:
                g.edges.append((idi, idj))

    # Append any extra edges (for K5 test, etc.)
    if extra_edges:
        for e in extra_edges:
            if e not in g.edges:
                g.edges.append(e)

    return g


def _build_k5_graph() -> Any:
    """Build a 5-node complete graph (K5), not unit-disk-embeddable with s=5, R_b=8."""
    # Place 5 nodes in a small cluster — too close to all be >R_b from non-edges
    cells = [
        (0, 0, "a"),
        (0, 1, "b"),
        (0, 2, "c"),
        (1, 0, "d"),
        (1, 1, "e"),
    ]
    g = _build_mini_graph(cells)
    # Manually make it complete (all 10 edges)
    all_edges = [
        ("a", "b"), ("a", "c"), ("a", "d"), ("a", "e"),
        ("b", "c"), ("b", "d"), ("b", "e"),
        ("c", "d"), ("c", "e"),
        ("d", "e"),
    ]
    g.edges = all_edges
    return g


# ═══════════════════════════════════════════════════════════════════════════════
# Tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestUnitDiskEmbeddable(unittest.TestCase):
    """Known-embeddable case: a small King-graph subgraph."""

    @classmethod
    def setUpClass(cls) -> None:
        # 2×3 King grid: modules 0-1, hours 0-2
        cls.cells = [
            (0, 0, "m0_h0"),
            (0, 1, "m0_h1"),
            (0, 2, "m0_h2"),
            (1, 0, "m1_h0"),
            (1, 1, "m1_h1"),
            (1, 2, "m1_h2"),
        ]
        cls.graph = _build_mini_graph(cls.cells)

        try:
            from scripts.geometric_kernel.unit_disk_layout import (
                assign_coords,
                verify_unit_disk,
                fits_fov,
            )
            cls._impl_available = True
        except ImportError:
            cls._impl_available = False

    def _require_impl(self) -> bool:
        if not self._impl_available:
            self.skipTest("unit_disk_layout.py not yet implemented (RED phase)")
        return True

    # ── helper to import functions without self-binding ──────────────────────

    @staticmethod
    def _assign_coords(graph: Any, s: float = 5.0) -> dict:
        from scripts.geometric_kernel.unit_disk_layout import assign_coords
        return assign_coords(graph, s=s)

    @staticmethod
    def _verify_unit_disk(graph: Any, coords: dict, R_b: float = 8.0) -> dict:
        from scripts.geometric_kernel.unit_disk_layout import verify_unit_disk
        return verify_unit_disk(graph, coords, R_b=R_b)

    @staticmethod
    def _fits_fov(coords: dict, **kw: Any) -> dict:
        from scripts.geometric_kernel.unit_disk_layout import fits_fov
        return fits_fov(coords, **kw)

    # ── tests ────────────────────────────────────────────────────────────────

    def test_a_full_edge_realization(self):
        """2×3 King grid with s=5.0, R_b=8.0: all Chebyshev≤1 edges within R_b."""
        self._require_impl()
        coords = self._assign_coords(self.graph, s=5.0)
        result = self._verify_unit_disk(self.graph, coords, R_b=8.0)
        self.assertEqual(result["edge_fraction"], 1.0,
                         f"All King edges should be within R_b, got {result}")
        self.assertEqual(result["n_missing_edges"], 0)

    def test_b_non_edge_separation(self):
        """Non-King-neighbor pairs must be > R_b (no spurious conflicts)."""
        self._require_impl()
        coords = self._assign_coords(self.graph, s=5.0)
        result = self._verify_unit_disk(self.graph, coords, R_b=8.0)
        # Non-edges: pairs with Chebyshev > 1 → distance ≥ 2s = 10.0 > 8.0
        self.assertGreater(result["non_edge_separation"], 0.99,
                           f"Non-edge pairs should be properly separated, got {result}")
        self.assertEqual(result["n_spurious_edges"], 0)

    def test_c_coordinate_mapping(self):
        """coord(m, h) = (h*s, m*s)."""
        self._require_impl()
        coords = self._assign_coords(self.graph, s=5.0)
        self.assertAlmostEqual(coords["m0_h0"], (0.0, 0.0))
        self.assertAlmostEqual(coords["m1_h2"][0], 10.0)  # hour=2, s=5 → x=10
        self.assertAlmostEqual(coords["m1_h2"][1], 5.0)   # module=1, s=5 → y=5

    def test_d_fov_pass(self):
        """6 nodes at (x_max=10, y_max=5) fit easily in 75×76 FOV."""
        self._require_impl()
        coords = self._assign_coords(self.graph, s=5.0)
        fov = self._fits_fov(coords)
        self.assertTrue(fov["fov_ok"])
        self.assertTrue(fov["min_spacing"] >= 4.0)
        self.assertLessEqual(fov["n_atoms"], 64)


class TestUnitDiskNonEmbeddable(unittest.TestCase):
    """Known-non-embeddable case: K5 clique."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = _build_k5_graph()
        try:
            from scripts.geometric_kernel.unit_disk_layout import (
                assign_coords,
                verify_unit_disk,
            )
            cls._impl_available = True
        except ImportError:
            cls._impl_available = False

    def _require_impl(self) -> bool:
        if not self._impl_available:
            self.skipTest("unit_disk_layout.py not yet implemented (RED phase)")
        return True

    @staticmethod
    def _assign_coords(graph: Any, s: float = 5.0) -> dict:
        from scripts.geometric_kernel.unit_disk_layout import assign_coords
        return assign_coords(graph, s=s)

    @staticmethod
    def _verify_unit_disk(graph: Any, coords: dict, R_b: float = 8.0) -> dict:
        from scripts.geometric_kernel.unit_disk_layout import verify_unit_disk
        return verify_unit_disk(graph, coords, R_b=R_b)

    def test_k5_edge_fraction_below_one(self):
        """K5 on 2×3 grid with s=5: not all 10 edges can be realized with R_b=8."""
        self._require_impl()
        coords = self._assign_coords(self.graph, s=5.0)
        result = self._verify_unit_disk(self.graph, coords, R_b=8.0)
        self.assertLess(result["edge_fraction"], 1.0,
                        f"K5 cannot be perfectly embedded in unit disk, got {result}")
        self.assertGreater(result["n_missing_edges"], 0,
                           "K5 should have missing edges under s=5, R_b=8")


class TestFOVBoundary(unittest.TestCase):
    """FOV boundary and min-spacing checks."""

    @classmethod
    def setUpClass(cls) -> None:
        try:
            from scripts.geometric_kernel.unit_disk_layout import fits_fov
            cls._impl_available = True
        except ImportError:
            cls._impl_available = False

    def _require_impl(self) -> bool:
        if not self._impl_available:
            self.skipTest("unit_disk_layout.py not yet implemented (RED phase)")
        return True

    @staticmethod
    def _fits_fov(coords: dict, **kw: Any) -> dict:
        from scripts.geometric_kernel.unit_disk_layout import fits_fov
        return fits_fov(coords, **kw)

    def test_boundary_exact_fits(self):
        """Atom at (75, 76) exactly at FOV boundary → passes."""
        self._require_impl()
        coords = {"a": (75.0, 76.0)}
        result = self._fits_fov(coords)
        self.assertTrue(result["fov_ok"],
                        f"Atom at (75,76) should fit FOV, got {result}")

    def test_boundary_x_exceeds(self):
        """Atom at (75.1, 76) exceeds FOV x → fails."""
        self._require_impl()
        coords = {"a": (75.1, 76.0)}
        result = self._fits_fov(coords)
        self.assertFalse(result["fov_ok"],
                         f"Atom at (75.1,76) should NOT fit FOV, got {result}")

    def test_boundary_y_exceeds(self):
        """Atom at (75, 76.1) exceeds FOV y → fails."""
        self._require_impl()
        coords = {"a": (75.0, 76.1)}
        result = self._fits_fov(coords)
        self.assertFalse(result["fov_ok"],
                         f"Atom at (75,76.1) should NOT fit FOV, got {result}")

    def test_min_spacing_violation(self):
        """Two atoms at 3.5 µm apart → min_spacing fails."""
        self._require_impl()
        coords = {"a": (0.0, 0.0), "b": (3.5, 0.0)}
        result = self._fits_fov(coords, min_spacing=4.0)
        self.assertFalse(result["min_spacing_ok"],
                         f"Atoms 3.5µm apart should violate min_spacing=4.0, got {result}")
        self.assertLess(result["min_spacing"], 4.0)

    def test_atom_count_exceeds_64(self):
        """65 atoms → atom_count_ok=False."""
        self._require_impl()
        coords = {f"a{i}": (float(i), 0.0) for i in range(65)}
        result = self._fits_fov(coords)
        self.assertFalse(result["atom_count_ok"],
                         f"65 atoms should exceed MAX_ATOMS=64, got {result}")

    def test_negative_coordinate(self):
        """Atom at negative coordinate is handled (not within FOV)."""
        self._require_impl()
        # All atoms start at x≥0 (hour≥0), but if somehow a negative appears:
        coords = {"a": (-0.1, 0.0), "b": (0.0, 0.0)}
        result = self._fits_fov(coords)
        self.assertFalse(result["fov_ok"],
                         "Negative coordinate should fail FOV check")


class TestLayoutArtifact(unittest.TestCase):
    """Artifact generation: end-to-end layout for chrono114."""

    @classmethod
    def setUpClass(cls) -> None:
        try:
            from scripts.geometric_kernel.unit_disk_layout import (
                build_layout_artifact,
            )
            cls._impl_available = True
        except ImportError:
            cls._impl_available = False

    def _require_impl(self) -> bool:
        if not self._impl_available:
            self.skipTest("unit_disk_layout.py not yet implemented (RED phase)")
        return True

    @staticmethod
    def _build_layout_artifact(graph: Any, **kw: Any) -> dict:
        from scripts.geometric_kernel.unit_disk_layout import build_layout_artifact
        return build_layout_artifact(graph, **kw)

    def test_artifact_structure(self):
        """Artifact dict has all required fields."""
        self._require_impl()

        # Build a tiny graph for artifact test
        cells = [(0, 0, "a"), (0, 1, "b"), (1, 0, "c")]
        graph = _build_mini_graph(cells)

        artifact = self._build_layout_artifact(graph, s=5.0, R_b=8.0)

        # Required keys
        for key in ("coords", "edges", "unit_disk_edge_fraction",
                     "non_edge_separation", "fov_ok", "min_spacing",
                     "n_atoms", "pipeline"):
            self.assertIn(key, artifact, f"Missing key: {key}")

        self.assertEqual(artifact["pipeline"], "move-wmis-geometric")
        self.assertEqual(artifact["n_atoms"], 3)

    def test_artifact_edge_fraction_honest(self):
        """Artifact reports edge_fraction honestly (not fabricated 1.0)."""
        self._require_impl()

        graph = _build_k5_graph()
        artifact = self._build_layout_artifact(graph, s=5.0, R_b=8.0)

        # K5 is NOT perfectly embeddable → edge_fraction < 1.0
        self.assertLess(artifact["unit_disk_edge_fraction"], 1.0,
                        "K5 artifact must report honest edge_fraction < 1.0")


if __name__ == "__main__":
    unittest.main()
