#!/usr/bin/env python3
"""2-row folding layout deriver for King-graph MWIS — fits Aquila FOV (75×76µm).

Design:
  - Each move at (module_id, hour) is placed on a square lattice with s=5µm.
  - Hours are split into 2 fold rows at the split point that minimizes the
    WORSE of the two rows' own hour-span (max(hour) - min(hour) within that
    row) -- not a fixed statistical median. Searching all candidate splits
    naturally lands on the largest gap in the hour distribution when one
    exists, which also tends to avoid breaking Chebyshev-adjacent
    (consecutive-hour) pairs, since a split inside a gap >= 2 hours cannot
    sever an adjacency (adjacency requires |h_i - h_j| <= 1).
  - Row 0: hours < split point, y = module·s.
  - Row 1: hours >= split point, y = module·s + (max_module+1)·s + b (b=9µm gap).
  - x is normalized PER ROW: x = (hour - row_min_hour)·s, where row_min_hour
    is that row's OWN minimum hour, not the global minimum across both rows.
    This is what actually delivers 2-row folding's x-axis compression -- each
    row reuses the same x range instead of the two rows sharing one
    continuous x axis (which would defeat the purpose of folding).
  - Chebyshev ≤ 1 edges that cross rows are broken (inter-row distance >> R_b).
  - Provides FOV audit and broken-edge accounting.

Usage:
    from scripts.quantum_kernel.ahs_king_layout import derive_king_layout

    moves = [(0, 8, 150.0), (1, 8, -75.0), ...]  # (module, hour, weight)
    result = derive_king_layout(moves)
    if result["fov_ok"]:
        print(f"OK: {result['n_atoms']} atoms, {result['broken_edge_count']} broken edges")
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ── Defaults ───────────────────────────────────────────────────────────────────

S_DEFAULT: float = 5.0  # µm lattice spacing
R_B_DEFAULT: float = 8.0  # µm Rydberg blockade radius
FOV_X_DEFAULT: float = 75.0  # µm Aquila FOV width
FOV_Y_DEFAULT: float = 76.0  # µm Aquila FOV height
MIN_SPACING_DEFAULT: float = 4.0  # µm minimum atom spacing
B_DEFAULT: float = 9.0  # µm row gap (must be > R_b to avoid spurious edges)
FOLD_ROWS: int = 2  # number of fold rows

# Atom budget
# Raised from 64 -> 100 on 2026-07-03, then 100 -> 150 the same day for the
# post-fix N-scaling sweep (N=75/100/125/144 on top of the existing N=50
# rolling-campaign anchor). 144 = N_EL(6) x T_HOURS(24) is the hard ceiling
# for the current single-cell move vocabulary on a 24h reference, so 150
# leaves headroom without ever actually binding. This remains well within
# Aquila's real hardware limit of 256 sites (per QuEra device paradigm
# properties); 64/100 were self-imposed conservative defaults, not hardware
# constraints. See `.omo/notepads/ahs-paper-rolling/learnings.md`.
MAX_ATOMS: int = 150

# Artifact output
RESULTS_DIR: Path = Path(__file__).resolve().parent / "results"
PIPELINE_TAG: str = "ahs-king-layout"


# ═══════════════════════════════════════════════════════════════════════════════
# Core layout deriver
# ═══════════════════════════════════════════════════════════════════════════════


def derive_king_layout(
    moves: list[tuple[int, int, float]],
    R_b: float = R_B_DEFAULT,
    fov_x: float = FOV_X_DEFAULT,
    fov_y: float = FOV_Y_DEFAULT,
    min_spacing: float = MIN_SPACING_DEFAULT,
    fold_rows: int = FOLD_ROWS,
) -> dict[str, Any]:
    """Derive a 2-row folding atom layout from King-graph moves.

    Args:
        moves: List of (module, hour, weight) tuples. Each tuple represents one
            move: weight > 0 → off move, weight ≤ 0 → on move.
        s: Lattice spacing in µm (default 5.0).
        R_b: Rydberg blockade radius in µm (default 8.0).
        fov_x: Max x-coordinate in µm (default 75.0, Aquila).
        fov_y: Max y-coordinate in µm (default 76.0, Aquila).
        min_spacing: Minimum pairwise atom spacing in µm (default 4.0).
        fold_rows: Number of fold rows (default 2).

    Returns:
        Dict with:
            coords: {move_id: (x, y)} in µm.
            broken_edges: List of (id_a, id_b) tuples for edges broken by folding.
            broken_edge_count: Number of broken edges.
            fov_ok: True if all atoms fit within FOV and spacing constraints.
            n_atoms: Number of atoms.
            ...plus diagnostic fields.
    """
    # Validate
    s: float = 5.0  # lattice spacing (fixed for this layout)
    b: float = 9.0  # row gap (fixed)

    if fold_rows != 2:
        raise ValueError("Only fold_rows=2 is supported")

    if not moves:
        return {
            "coords": {},
            "broken_edges": [],
            "broken_edge_count": 0,
            "fov_ok": False,
            "n_atoms": 0,
        }

    # ── Step 1: Collect unique hours and find the best 2-row split ─────────
    unique_hours: list[int] = sorted({hour for _, hour, _ in moves})
    min_hour: int = unique_hours[0]
    max_module: int = max(module for module, _, _ in moves)

    # Search all candidate split points and keep the one that minimizes the
    # WORSE of the two rows' own hour-span. A fixed split-by-count (statistical
    # median) can land inside a tight cluster of consecutive hours while
    # leaving a large natural gap entirely inside one row -- this search finds
    # the split that actually minimizes each row's physical x-footprint.
    # `median_hour` is kept as the output/schema name for the chosen boundary
    # (row 0 = hours < median_hour, row 1 = hours >= median_hour), consistent
    # with its existing role even though it is no longer always the
    # statistical median once a wider natural gap is available.
    if len(unique_hours) <= 1:
        median_hour = unique_hours[0]
    else:
        median_hour = unique_hours[1]
        best_worst_span: float | None = None
        for i in range(1, len(unique_hours)):
            row0_span = (unique_hours[i - 1] - unique_hours[0]) * s
            row1_span = (unique_hours[-1] - unique_hours[i]) * s
            worst_span = max(row0_span, row1_span)
            if best_worst_span is None or worst_span < best_worst_span:
                best_worst_span = worst_span
                median_hour = unique_hours[i]

    # Row assignment
    row_of_hour: dict[int, int] = {}
    for h in unique_hours:
        row_of_hour[h] = 0 if h < median_hour else 1

    # Per-row minimum hour, used to normalize each row's x independently
    # (this is what actually delivers 2-row folding's x-compression -- see
    # module docstring). Falls back to the global min_hour for a row with no
    # members (degenerate single-hour input, entirely in row 1).
    row0_hours_sorted = [h for h in unique_hours if row_of_hour[h] == 0]
    row1_hours_sorted = [h for h in unique_hours if row_of_hour[h] == 1]
    row_min_hour: dict[int, int] = {
        0: row0_hours_sorted[0] if row0_hours_sorted else min_hour,
        1: row1_hours_sorted[0] if row1_hours_sorted else min_hour,
    }

    # ── Step 2: Generate move IDs ─────────────────────────────────────────
    move_ids: list[str] = []
    move_data: list[tuple[str, int, int, float, int]] = []  # (move_id, module, hour, weight, row)

    for module, hour, weight in moves:
        if weight > 0:
            move_id = f"off_m{module}_h{hour}"
        else:
            move_id = f"on_m{module}_h{hour}"
        row = row_of_hour[hour]
        move_data.append((move_id, module, hour, weight, row))
        move_ids.append(move_id)

    # ── Step 3: Assign coordinates ────────────────────────────────────────
    # Row 1 y-offset: place Row 1 below Row 0 with a b=9µm gap
    y_offset_row1: float = (max_module + 1) * s + b

    coords: dict[str, tuple[float, float]] = {}
    for move_id, module, hour, weight, row in move_data:
        # Normalize x against THIS row's own min hour (row_min_hour), not the
        # global min_hour -- see module docstring for why this is required.
        x: float = (hour - row_min_hour[row]) * s
        y: float = float(module) * s
        if row == 1:
            y += y_offset_row1
        coords[move_id] = (x, y)

    # ── Step 4: Identify broken edges ─────────────────────────────────────
    # Build move_id → row lookup
    id_to_row: dict[str, int] = {mid: row for mid, _, _, _, row in move_data}
    # Build move_id → (module, hour) lookup for Chebyshev computation
    id_to_cell: dict[str, tuple[int, int]] = {mid: (mod, hr) for mid, mod, hr, _, _ in move_data}

    broken_edges: list[tuple[str, str]] = []
    n = len(move_data)
    for i in range(n):
        idi, mi, hi, _, rowi = move_data[i]
        for j in range(i + 1, n):
            idj, mj, hj, _, rowj = move_data[j]

            # Chebyshev distance on King graph
            chebyshev: int = max(abs(mi - mj), abs(hi - hj))
            if chebyshev > 1:
                continue

            # Edge is broken if atoms are in different rows
            if rowi != rowj:
                broken_edges.append((idi, idj))

    # ── Step 5: FOV audit ─────────────────────────────────────────────────
    xs: list[float] = [c[0] for c in coords.values()]
    ys: list[float] = [c[1] for c in coords.values()]
    x_max: float = max(xs) if xs else 0.0
    y_max: float = max(ys) if ys else 0.0
    x_min: float = min(xs) if xs else 0.0
    y_min: float = min(ys) if ys else 0.0

    # FOV bounds check
    fov_ok: bool = (
        x_min >= 0.0 and y_min >= 0.0 and x_max <= fov_x and y_max <= fov_y
    )

    # Min pairwise spacing
    min_d: float = float("inf")
    values: list[tuple[float, float]] = list(coords.values())
    for i in range(len(values)):
        xi, yi = values[i]
        for j in range(i + 1, len(values)):
            xj, yj = values[j]
            d: float = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)
            if d < min_d:
                min_d = d
    min_d = min_d if min_d != float("inf") else 0.0
    min_spacing_ok: bool = min_d >= min_spacing

    # Spurious inter-row edge check (none should exist)
    min_inter_row_distance: float = float("inf")
    for i in range(len(values)):
        xi, yi = values[i]
        idi = list(coords.keys())[i]
        row_i = id_to_row[idi]
        for j in range(i + 1, len(values)):
            xj, yj = values[j]
            idj = list(coords.keys())[j]
            row_j = id_to_row[idj]
            if row_i != row_j:
                d = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)
                if d < min_inter_row_distance:
                    min_inter_row_distance = d
    no_spurious_inter_row: bool = min_inter_row_distance > R_b

    atom_count_ok: bool = n <= MAX_ATOMS

    return {
        "coords": coords,
        "broken_edges": broken_edges,
        "broken_edge_count": len(broken_edges),
        "fov_ok": fov_ok,
        "fov_x_um": fov_x,
        "fov_y_um": fov_y,
        "x_min": round(x_min, 4),
        "x_max": round(x_max, 4),
        "y_min": round(y_min, 4),
        "y_max": round(y_max, 4),
        "min_spacing": round(min_d, 4),
        "min_spacing_required": min_spacing,
        "min_spacing_ok": min_spacing_ok,
        "min_inter_row_distance": round(min_inter_row_distance, 4),
        "no_spurious_inter_row": no_spurious_inter_row,
        "n_atoms": n,
        "max_atoms": MAX_ATOMS,
        "atom_count_ok": atom_count_ok,
        "all_ok": fov_ok and min_spacing_ok and no_spurious_inter_row and atom_count_ok,
        "parameters": {
            "s_um": s,
            "b_um": b,
            "R_b_um": R_b,
            "median_hour": median_hour,
            "min_hour": min_hour,
            "max_module": max_module,
            "fold_rows": fold_rows,
            "y_offset_row1_um": y_offset_row1,
        },
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Artifact builder
# ═══════════════════════════════════════════════════════════════════════════════


def build_ahs_layout_artifact(
    moves: list[tuple[int, int, float]],
    R_b: float = R_B_DEFAULT,
    *,
    prefix: str = "ahs_layout_chrono114",
) -> dict[str, Any]:
    """End-to-end AHS layout artifact: derive layout + serialize to JSON.

    Args:
        moves: List of (module, hour, weight) tuples.
        R_b: Rydberg blockade radius in µm.
        prefix: Basename for the JSON artifact file (without .json).

    Returns:
        Dict with all layout fields ready for JSON serialization.
    """
    result = derive_king_layout(moves, R_b=R_b)

    # Repackage coords as list for JSON
    coords_list: list[dict[str, Any]] = []
    for move_id, (x, y) in result["coords"].items():
        # Extract module and hour from move_id
        parts = move_id.split("_")
        # Format: off_m{module}_h{hour} or on_m{module}_h{hour}
        hour_part = parts[-1]
        module_part = parts[-2]
        module_val = int(module_part[1:])  # strip 'm'
        hour_val = int(hour_part[1:])  # strip 'h'
        direction = "off" if move_id.startswith("off") else "on"
        coords_list.append({
            "move_id": move_id,
            "x_um": x,
            "y_um": y,
            "module": module_val,
            "hour": hour_val,
            "direction": direction,
        })

    artifact: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pipeline": PIPELINE_TAG,
        "parameters": {
            "s_um": result["parameters"]["s_um"],
            "b_um": result["parameters"]["b_um"],
            "R_b_um": result["parameters"]["R_b_um"],
            "fov_x_um": result["fov_x_um"],
            "fov_y_um": result["fov_y_um"],
            "min_spacing_um": result["min_spacing_required"],
            "max_atoms": MAX_ATOMS,
            "median_hour": result["parameters"]["median_hour"],
            "min_hour": result["parameters"]["min_hour"],
            "max_module": result["parameters"]["max_module"],
            "fold_rows": result["parameters"]["fold_rows"],
            "y_offset_row1_um": result["parameters"]["y_offset_row1_um"],
        },
        "n_atoms": result["n_atoms"],
        "n_broken_edges": result["broken_edge_count"],
        "coords": coords_list,
        "broken_edges": [[a, b] for a, b in result["broken_edges"]],
        "fov_ok": result["fov_ok"],
        "fov_x_max_um": result["x_max"],
        "fov_y_max_um": result["y_max"],
        "min_spacing": result["min_spacing"],
        "min_spacing_ok": result["min_spacing_ok"],
        "min_inter_row_distance_um": result["min_inter_row_distance"],
        "no_spurious_inter_row": result["no_spurious_inter_row"],
        "atom_count_ok": result["atom_count_ok"],
        "all_ok": result["all_ok"],
    }

    # Write artifact to disk
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    n = result["n_atoms"]
    artifact_path: Path = RESULTS_DIR / f"{prefix}_n{n}.json"
    with open(artifact_path, "w") as f:
        json.dump(artifact, f, indent=2, default=str)
    artifact["_artifact_path"] = str(artifact_path)

    return artifact


# ═══════════════════════════════════════════════════════════════════════════════
# Verification: chrono_114 50-move test
# ═══════════════════════════════════════════════════════════════════════════════


def _extract_moves_from_graph(graph) -> list[tuple[int, int, float]]:
    """Extract (module, hour, weight) triples from a GeometricMoveGraph."""
    moves: list[tuple[int, int, float]] = []
    for move_id in graph.nodes:
        module, hour = graph.move_to_cell[move_id]
        weight = graph.node_weights[move_id]
        moves.append((module, hour, weight))
    return moves


if __name__ == "__main__":
    from scripts.geometric_kernel.geometric_moves import (
        build_geometric_move_graph,
    )
    from scripts.quantum_kernel.effective_kernel import (
        build_reference_sample,
        load_prices_for_day,
    )

    # ── Build chrono_114 50-move graph (same as unit_disk_layout.py) ──────
    prices = load_prices_for_day("2026-04-09")
    reference = build_reference_sample("chronological_fill", prices, target_on_hours=114)

    graph = build_geometric_move_graph(
        reference=reference,
        prices=prices,
        top_k=50,
    )

    moves_list = _extract_moves_from_graph(graph)
    print(f"Extracted {len(moves_list)} moves from GeometricMoveGraph")

    # ── Derive layout ─────────────────────────────────────────────────────
    result = derive_king_layout(moves_list, R_b=R_B_DEFAULT)
    print(f"\n=== AHS King Layout (chrono_114, n={result['n_atoms']}) ===")
    print(f"  FOV ok:          {result['fov_ok']}")
    print(f"  x_max:           {result['x_max']} µm (limit {result['fov_x_um']} µm)")
    print(f"  y_max:           {result['y_max']} µm (limit {result['fov_y_um']} µm)")
    print(f"  min_spacing:     {result['min_spacing']} µm")
    print(f"  min_spacing_ok:  {result['min_spacing_ok']}")
    print(f"  broken_edges:    {result['broken_edge_count']}")
    print(f"  min_inter_row:   {result['min_inter_row_distance']} µm")
    print(f"  no_spurious:     {result['no_spurious_inter_row']}")
    print(f"  parameters:      {result['parameters']}")
    print(f"  all_ok:          {result['all_ok']}")

    # Assertions
    assert result["fov_ok"], f"FOV check failed: x_max={result['x_max']}, y_max={result['y_max']}"
    assert result["min_spacing_ok"], (
        f"Min spacing violated: {result['min_spacing']} < {result['min_spacing_required']}"
    )
    assert result["no_spurious_inter_row"], (
        f"Spurious inter-row edges: min_dist={result['min_inter_row_distance']} ≤ R_b={R_B_DEFAULT}"
    )
    assert result["atom_count_ok"], (
        f"Too many atoms: {result['n_atoms']} > {result['max_atoms']}"
    )
    # The worst-span-minimizing split (see module docstring) typically lands
    # on a natural hour-distribution gap, which often drops broken edges to
    # 0 -- unlike a fixed median-count split, 0 is expected and desired here,
    # not a sign of a missed fold.
    assert 0 <= result["broken_edge_count"] <= 20, (
        f"Unexpected broken edge count: {result['broken_edge_count']} "
        f"(expected 0-20)"
    )
    print("\n✅ All assertions passed!")

    # ── Write artifact ────────────────────────────────────────────────────
    artifact = build_ahs_layout_artifact(moves_list, R_b=R_B_DEFAULT)
    print(f"\nArtifact written to: {artifact['_artifact_path']}")
    print(f"  n_atoms={artifact['n_atoms']}")
    print(f"  n_broken_edges={artifact['n_broken_edges']}")
    print(f"  fov_ok={artifact['fov_ok']}")
    print(f"  all_ok={artifact['all_ok']}")
