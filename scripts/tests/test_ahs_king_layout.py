#!/usr/bin/env python3
"""Unit tests for ahs_king_layout.derive_king_layout() — 2-row folding layout deriver.

Covers:
  - Empty input → empty result with correct defaults
  - Single move → 1 atom, fov_ok, 0 broken edges
  - Small 2×2 grid → row splitting, coordinate layout, broken edge count
  - Coordinate normalization → x starts at 0 regardless of min_hour
  - FOV pass for a standard 6×6 grid
  - FOV fail for an oversized grid
  - Broken edges detected when hours span the fold boundary
  - Zero broken edges when all atoms are in the same row
  - Validation: fold_rows != 2 raises ValueError
  - Result schema completeness
  - Large N=50 grid (chrono_114 analog) → structural invariants
"""

from __future__ import annotations

import unittest

from scripts.quantum_kernel.ahs_king_layout import derive_king_layout


class TestDeriveKingLayout(unittest.TestCase):
    """Tests for derive_king_layout()."""

    # ------------------------------------------------------------------
    # 1. Empty input
    # ------------------------------------------------------------------

    def test_empty_moves(self) -> None:
        """Empty moves list returns empty coords, n_atoms=0, fov_ok=False."""
        result = derive_king_layout([])
        self.assertEqual(result["n_atoms"], 0)
        self.assertEqual(result["coords"], {})
        self.assertEqual(result["broken_edges"], [])
        self.assertEqual(result["broken_edge_count"], 0)
        self.assertFalse(result["fov_ok"])

    # ------------------------------------------------------------------
    # 2. Single move
    # ------------------------------------------------------------------

    def test_single_move(self) -> None:
        """One (module=0, hour=0, weight=100) → 1 atom, fov_ok, 0 broken edges.

        Single hour → median equals that hour → atom placed in Row 1.
        y = 0·s + (0+1)·s + b = 0 + 5 + 9 = 14.
        """
        moves = [(0, 0, 100.0)]
        result = derive_king_layout(moves)

        self.assertEqual(result["n_atoms"], 1)
        self.assertIn("off_m0_h0", result["coords"])
        self.assertEqual(result["coords"]["off_m0_h0"], (0.0, 14.0))
        self.assertTrue(result["fov_ok"])
        self.assertEqual(result["broken_edge_count"], 0)
        self.assertEqual(result["broken_edges"], [])
        self.assertEqual(result["x_min"], 0.0)
        self.assertEqual(result["x_max"], 0.0)
        self.assertTrue(result["atom_count_ok"])
        # Single atom has no pairwise distance → min_spacing=0, min_spacing_ok=False
        self.assertEqual(result["min_spacing"], 0.0)
        self.assertFalse(result["min_spacing_ok"])
        self.assertFalse(result["all_ok"])

    def test_single_move_on_type(self) -> None:
        """Weight ≤ 0 produces 'on_' move_id prefix."""
        moves = [(0, 0, -50.0)]
        result = derive_king_layout(moves)

        self.assertEqual(result["n_atoms"], 1)
        self.assertIn("on_m0_h0", result["coords"])
        self.assertNotIn("off_m0_h0", result["coords"])

    # ------------------------------------------------------------------
    # 3. Small 2×2 grid
    # ------------------------------------------------------------------

    def test_small_grid_2x2(self) -> None:
        """2 modules × 2 hours → 4 atoms with row splitting.

        unique_hours = [0,1] has only one possible split point (index 1):
        Row 0 = {0}, Row 1 = {1}. x is normalized PER ROW (row_min_hour),
        so both rows start their own x axis at 0 -- this is the compression
        fix: Row 1 does NOT continue Row 0's x axis at x=5.
        Row 0: hour=0 → y ∈ {0, 5}.  Row 1: hour=1 → y ∈ {19, 24}.
        All 4 Chebyshev≤1 cross-row pairs are broken edges.
        """
        moves = [
            (0, 0, 100.0),
            (1, 0, 200.0),
            (0, 1, 300.0),
            (1, 1, 400.0),
        ]
        result = derive_king_layout(moves)

        self.assertEqual(result["n_atoms"], 4)
        coords = result["coords"]

        # Row 0 (hour 0): x=0 (row-local), y = module*5
        self.assertIn("off_m0_h0", coords)
        self.assertIn("off_m1_h0", coords)
        self.assertEqual(coords["off_m0_h0"], (0.0, 0.0))
        self.assertEqual(coords["off_m1_h0"], (0.0, 5.0))

        # Row 1 (hour 1): x=0 (row-local: hour 1 IS row 1's own min hour),
        # y = module*5 + (max_module+1)*5 + 9 = module*5 + 19
        self.assertIn("off_m0_h1", coords)
        self.assertIn("off_m1_h1", coords)
        self.assertEqual(coords["off_m0_h1"], (0.0, 19.0))
        self.assertEqual(coords["off_m1_h1"], (0.0, 24.0))

        # All 4 cross-row Chebyshev≤1 pairs are broken
        self.assertEqual(result["broken_edge_count"], 4)

        # FOV well within 75×76
        self.assertTrue(result["fov_ok"])

    # ------------------------------------------------------------------
    # 4. Coordinate normalization
    # ------------------------------------------------------------------

    def test_coordinate_normalization(self) -> None:
        """x coordinates start at 0 in EACH row, independent of the other row.

        Using hours [5, 8, 12] all in module 0: candidate splits are
        i=1 (Row0={5}, Row1={8,12}: spans 0 and 20 -> worst=20) and
        i=2 (Row0={5,8}, Row1={12}: spans 15 and 0 -> worst=15). The
        worst-span-minimizing search picks i=2, so Row 0={5,8}, Row 1={12}
        (NOT a plain median-by-count split, which would have picked i=1).
        x_5 = (5-5)*5 = 0, x_8 = (8-5)*5 = 15 (both row-0-relative),
        x_12 = (12-12)*5 = 0 (row-1-relative: 12 is Row 1's own min hour).
        """
        moves = [(0, 5, 100.0), (0, 8, 100.0), (0, 12, 100.0)]
        result = derive_king_layout(moves)

        self.assertEqual(result["x_min"], 0.0)
        self.assertEqual(result["x_max"], 15.0)

        # Every row's own minimum hour maps to x=0
        coords = result["coords"]
        xs = [c[0] for c in coords.values()]
        self.assertIn(0.0, xs)
        self.assertEqual(min(xs), 0.0)

        # Verify specific coordinates (Row 0={5,8}, Row 1={12} -- see above)
        self.assertEqual(coords["off_m0_h5"], (0.0, 0.0))
        self.assertEqual(coords["off_m0_h8"], (15.0, 0.0))
        # Row 1: y = 0*5 + (0+1)*5 + 9 = 14; x = (12-12)*5 = 0 (row-local)
        self.assertEqual(coords["off_m0_h12"], (0.0, 14.0))

    # ------------------------------------------------------------------
    # 5. FOV pass
    # ------------------------------------------------------------------

    def test_fov_check_pass(self) -> None:
        """Standard 6-module × 6-hour grid fits within 75×76 µm FOV.

        Contiguous hours 0-5 split evenly at i=3 (Row0={0,1,2}, Row1={3,4,5}):
        both rows span (2-0)*5=10, so x_max = 10 (row-local normalization).
        max_module=5 -> y_max (row 1) = 5*5 + (5+1)*5 + 9 = 64.
        """
        moves = [
            (m, h, 100.0)
            for m in range(6)
            for h in range(6)
        ]
        result = derive_king_layout(moves)

        self.assertEqual(result["n_atoms"], 36)
        self.assertTrue(result["fov_ok"])
        self.assertEqual(result["x_max"], 10.0)
        self.assertEqual(result["y_max"], 64.0)
        self.assertTrue(result["min_spacing_ok"])
        self.assertTrue(result["all_ok"])

    # ------------------------------------------------------------------
    # 6. FOV fail
    # ------------------------------------------------------------------

    def test_fov_check_fail_x(self) -> None:
        """Grid exceeding x-FOV even under the best possible 2-row split.

        2 modules x 34 contiguous hours (0-33, 68 atoms, under MAX_ATOMS):
        the best achievable split (i=17) gives Row0={0..16}, Row1={17..33},
        each spanning 16*5=80 um > 75 um. A genuinely too-wide single-row
        span cannot be fixed by row-local x normalization alone -- this is
        the real FOV-failure case, unlike a 20-hour contiguous grid (which
        the worst-span-minimizing split now easily fits within 75 um).
        """
        moves = [
            (m, h, 100.0)
            for m in range(2)
            for h in range(34)
        ]
        result = derive_king_layout(moves)

        self.assertEqual(result["n_atoms"], 68)
        self.assertFalse(result["fov_ok"])
        self.assertGreater(result["x_max"], result["fov_x_um"])

    def test_fov_check_fail_y(self) -> None:
        """Grid exceeding y-FOV: 9 modules × 2 hours → y_max > 76."""
        moves = [
            (m, h, 100.0)
            for m in range(9)
            for h in range(2)
        ]
        result = derive_king_layout(moves)

        self.assertEqual(result["n_atoms"], 18)
        self.assertFalse(result["fov_ok"])
        self.assertGreater(result["y_max"], result["fov_y_um"])

    # ------------------------------------------------------------------
    # 7. Broken edge detection
    # ------------------------------------------------------------------

    def test_broken_edges_detected(self) -> None:
        """Hours spanning the median fold line → broken edges > 0.

        2 modules × 4 hours (0-3). Median of [0,1,2,3] = unique_hours[2] = 2.
        Row 0: hours 0,1.  Row 1: hours 2,3.
        Pairs crossing the 1↔2 boundary at Chebyshev≤1 become broken edges.
        """
        moves = [
            (0, 0, 100.0),
            (1, 0, 100.0),
            (0, 1, 100.0),
            (1, 1, 100.0),
            (0, 2, 100.0),
            (1, 2, 100.0),
            (0, 3, 100.0),
            (1, 3, 100.0),
        ]
        result = derive_king_layout(moves)

        self.assertEqual(result["n_atoms"], 8)
        self.assertGreater(result["broken_edge_count"], 0)

        # Every broken edge must span rows
        id_to_row = {}
        for mid, (x, y) in result["coords"].items():
            # Row 0 atoms have y < y_offset_row1 (which is (1+1)*5+9=19)
            id_to_row[mid] = 0 if y < 19.0 else 1

        for a, b in result["broken_edges"]:
            self.assertNotEqual(
                id_to_row[a], id_to_row[b],
                f"Broken edge {a}-{b} should span different rows"
            )

    # ------------------------------------------------------------------
    # 8. No broken edges in same row
    # ------------------------------------------------------------------

    def test_no_broken_edges_same_row(self) -> None:
        """All moves share the same hour → every atom in Row 1, 0 broken edges.

        unique_hours = [7], median = 7.  All hour ≥ median → Row 1.
        Chebyshev≤1 pairs within Row 1 are NOT broken (inter-row check alone).
        """
        moves = [
            (0, 7, 100.0),
            (1, 7, 100.0),
            (2, 7, 100.0),
            (0, 7, -50.0),
            (1, 7, -50.0),
        ]
        result = derive_king_layout(moves)

        self.assertEqual(result["n_atoms"], 5)
        self.assertEqual(result["broken_edge_count"], 0)
        self.assertEqual(result["broken_edges"], [])

    # ------------------------------------------------------------------
    # 9. Validation
    # ------------------------------------------------------------------

    def test_fold_rows_validation(self) -> None:
        """fold_rows != 2 raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            derive_king_layout([(0, 0, 1.0)], fold_rows=3)
        self.assertIn("2", str(ctx.exception))

    def test_fold_rows_validation_one(self) -> None:
        """fold_rows=1 also rejected."""
        with self.assertRaises(ValueError):
            derive_king_layout([(0, 0, 1.0)], fold_rows=1)

    # ------------------------------------------------------------------
    # 10. Result schema
    # ------------------------------------------------------------------

    def test_result_schema(self) -> None:
        """Return dict contains all expected keys with correct types."""
        moves = [(0, 0, 100.0), (1, 0, 200.0), (0, 1, 300.0)]
        result = derive_king_layout(moves)

        # Top-level required keys
        required_keys = [
            "coords", "broken_edges", "broken_edge_count",
            "fov_ok", "fov_x_um", "fov_y_um",
            "x_min", "x_max", "y_min", "y_max",
            "min_spacing", "min_spacing_required", "min_spacing_ok",
            "min_inter_row_distance", "no_spurious_inter_row",
            "n_atoms", "max_atoms", "atom_count_ok",
            "all_ok", "parameters",
        ]
        for key in required_keys:
            self.assertIn(key, result, f"Missing key: {key}")

        # Type checks
        self.assertIsInstance(result["coords"], dict)
        self.assertIsInstance(result["broken_edges"], list)
        self.assertIsInstance(result["broken_edge_count"], int)
        self.assertIsInstance(result["fov_ok"], bool)
        self.assertIsInstance(result["n_atoms"], int)
        self.assertIsInstance(result["parameters"], dict)

        # Parameters sub-dict
        param_keys = [
            "s_um", "b_um", "R_b_um",
            "median_hour", "min_hour", "max_module",
            "fold_rows", "y_offset_row1_um",
        ]
        for key in param_keys:
            self.assertIn(key, result["parameters"], f"Missing param key: {key}")

        # Coordinate values are (float, float) tuples
        coords = result["coords"]
        for move_id, (x, y) in coords.items():
            self.assertIsInstance(move_id, str)
            self.assertIsInstance(x, float)
            self.assertIsInstance(y, float)

    # ------------------------------------------------------------------
    # 11. Large grid — N=50 chrono_114 analog
    # ------------------------------------------------------------------

    def test_large_grid_50_atoms(self) -> None:
        """5 modules × 10 hours = 50 moves: verify structural invariants.

        Mimics chrono_114 topology without importing geometric_kernel.
        All weight > 0 → off_moves.  Covers middle-range grid integrity.
        """
        moves = [
            (m, h, float(100 + m * 10 + h))
            for m in range(5)
            for h in range(10)
        ]
        result = derive_king_layout(moves)

        self.assertEqual(result["n_atoms"], 50)
        self.assertTrue(result["fov_ok"],
                        f"Expected fov_ok=True, got x_max={result['x_max']}, y_max={result['y_max']}")

        # Coordinates: 50 unique move IDs
        coords = result["coords"]
        self.assertEqual(len(coords), 50)
        for mid in coords:
            self.assertTrue(mid.startswith("off_m"), f"Expected off_ prefix, got {mid}")

        # Row 0 vs Row 1 split (by y coordinate)
        # y_offset_row1 = (max_module+1)*s + b = (4+1)*5 + 9 = 34
        row0_ys = []
        row1_ys = []
        for mid, (x, y) in coords.items():
            if y < 34.0:
                row0_ys.append(y)
            else:
                row1_ys.append(y)

        # 5 modules × 5 hours = 25 in each row (median hour=5 splits evenly)
        self.assertEqual(len(row0_ys), 25, "Expected 25 atoms in Row 0")
        self.assertEqual(len(row1_ys), 25, "Expected 25 atoms in Row 1")

        # All Row 0 y values are module·s (0,5,10,15,20)
        self.assertEqual(set(row0_ys), {0.0, 5.0, 10.0, 15.0, 20.0})

        # Broken edges exist across the hour-4↔hour-5 fold boundary
        self.assertGreater(result["broken_edge_count"], 0)
        # Conservative upper bound: at most every cross-row pair could be broken
        self.assertLess(result["broken_edge_count"], 50 * 50)

        # Min spacing within expected range (nearest neighbors at s=5µm)
        self.assertGreaterEqual(result["min_spacing"], 4.0)
        self.assertTrue(result["min_spacing_ok"])

    # ------------------------------------------------------------------
    # 12. Regression: per-row x compression on a gapped hour distribution
    # ------------------------------------------------------------------

    def test_per_row_x_compression_regression(self) -> None:
        """Row 1 must not inherit Row 0's x range across a hour gap.

        Regression test modeled on real 2026-04-19 rolling-campaign production
        data: hours {0, 1, 17, 18, ..., 23} (6 modules each, 9 hours = 54
        atoms) used to compute x = (hour - GLOBAL min_hour) * s for both
        rows, giving x_max=115 (Row 1 continuing Row 0's x axis instead of
        starting its own). The worst-span-minimizing split now cuts at the
        16-hour gap between hour 1 and hour 17 (Row0={0,1}, Row1={17..23}),
        and each row is normalized against its OWN min hour, so x_max should
        collapse to max(5, 30) = 30, comfortably within the 75 um FOV.
        """
        hours_row0 = [0, 1]
        hours_row1 = [17, 18, 19, 20, 21, 22, 23]
        moves = [
            (m, h, 100.0)
            for h in hours_row0 + hours_row1
            for m in range(6)
        ]
        result = derive_king_layout(moves)

        self.assertEqual(result["n_atoms"], 54)
        self.assertEqual(result["parameters"]["median_hour"], 17)
        self.assertEqual(result["x_max"], 30.0)
        self.assertTrue(result["fov_ok"])

        # Row 1's own min hour (17) must map to x=0, NOT (17-0)*5=85
        self.assertEqual(result["coords"]["off_m0_h17"][0], 0.0)
        self.assertEqual(result["coords"]["off_m0_h23"][0], 30.0)

    # ------------------------------------------------------------------
    # 13. Edge case: R_b override
    # ------------------------------------------------------------------

    def test_r_b_override(self) -> None:
        """Custom R_b value is forwarded to parameters dict."""
        moves = [(0, 0, 100.0)]
        result = derive_king_layout(moves, R_b=12.0)
        self.assertEqual(result["parameters"]["R_b_um"], 12.0)

    def test_fov_override(self) -> None:
        """Custom FOV values affect fov_ok computation."""
        # A tiny FOV should fail
        moves = [(0, 0, 100.0), (1, 0, 100.0), (2, 0, 100.0)]
        result = derive_king_layout(moves, fov_x=10.0, fov_y=10.0)
        # y_max for these: all in Row 1 (single hour), y_offset = (2+1)*5+9 = 24
        self.assertFalse(result["fov_ok"])

    def test_min_spacing_override(self) -> None:
        """Custom min_spacing affects min_spacing_ok."""
        moves = [(0, 0, 100.0), (1, 0, 100.0)]
        result = derive_king_layout(moves, min_spacing=10.0)
        # Actual min spacing = 5.0 (module spacing s=5)
        self.assertEqual(result["min_spacing"], 5.0)
        self.assertFalse(result["min_spacing_ok"])


if __name__ == "__main__":
    unittest.main()
