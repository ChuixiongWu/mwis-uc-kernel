#!/usr/bin/env python3
"""Unit-disk atom layout for GeometricMoveGraph — coordinate assignment + verification.

Design (from EMBEDDING_LIT.md T7 + reformulation.py:288):
  - Each move at (module_id, hour) maps to physical coordinate (x, y) = (h·s, m·s).
  - Lattice spacing s = 5.0 µm, Rydberg blockade radius R_b = 8.0 µm.
  - Chebyshev=1 neighbors: distance ≤ s·√2 ≈ 7.07 µm < R_b → conflict realized.
  - Chebyshev>1 neighbors: distance ≥ 2s = 10.0 µm > R_b → no spurious conflicts.
  - Aquila FOV: 75×76 µm, min atom spacing: 4.0 µm, max atoms: 64.

Provides:
  - ``assign_coords()`` — maps GeometricMoveGraph nodes to 2D coordinates.
  - ``verify_unit_disk()`` — edge-fraction + non-edge separation audit.
  - ``fits_fov()`` — FOV/spacing/atom-count hardware-compliance check.
  - ``build_layout_artifact()`` — end-to-end artifact generator.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ── Hardware constants ────────────────────────────────────────────────────────

FOV_X_DEFAULT: float = 75.0  # µm (Aquila)
FOV_Y_DEFAULT: float = 76.0  # µm
MIN_SPACING_DEFAULT: float = 4.0  # µm
R_B_DEFAULT: float = 8.0  # µm
S_DEFAULT: float = 5.0  # µm (lattice spacing: R_b/√2 ≈ 5.66, R_b/2 = 4.0 → s=5 works)
MAX_ATOMS: int = 64  # Aquila practical limit (hardware supports 256 but we cap at 64)

# ── Artifact output directory ─────────────────────────────────────────────────

RESULTS_DIR: Path = Path(__file__).resolve().parent / "results"
PIPELINE_TAG: str = "move-wmis-geometric"


# ═══════════════════════════════════════════════════════════════════════════════
# Coordinate assignment
# ═══════════════════════════════════════════════════════════════════════════════


def assign_coords(
    graph: Any,
    s: float = S_DEFAULT,
) -> dict[str, tuple[float, float]]:
    """Map each move to a 2D physical coordinate (µm) on the King lattice.

    Coordinate mapping: (module_id, hour) → (x=hour·s, y=module_id·s).

    Args:
        graph: GeometricMoveGraph (or compatible) with ``move_to_cell`` dict.
        s: Lattice spacing in µm (default 5.0).

    Returns:
        Dict mapping move_id → (x, y) in µm.
    """
    coords: dict[str, tuple[float, float]] = {}
    for move_id, (module, hour) in graph.move_to_cell.items():
        coords[move_id] = (float(hour) * s, float(module) * s)
    return coords


# ═══════════════════════════════════════════════════════════════════════════════
# Unit-disk verification
# ═══════════════════════════════════════════════════════════════════════════════


def _euclidean(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def verify_unit_disk(
    graph: Any,
    coords: dict[str, tuple[float, float]],
    R_b: float = R_B_DEFAULT,
) -> dict:
    """Audit how well the coordinate assignment realizes the graph as a unit-disk graph.

    For every pair of nodes:
      - If edge in graph → check distance ≤ R_b (edge must be realized).
      - If no edge in graph → check distance > R_b (no spurious conflict).

    Returns:
        Dict with:
        - ``n_total_edges``: number of edges in the target graph
        - ``n_missing_edges``: edges whose atoms are too far (> R_b)
        - ``edge_fraction``: fraction of edges realized (0.0–1.0)
        - ``n_total_non_edges``: number of non-edge pairs
        - ``n_spurious_edges``: non-edge pairs too close (≤ R_b)
        - ``non_edge_separation``: fraction of non-edges properly separated
    """
    nodes = list(graph.nodes)
    edge_set = set(graph.edges)
    edge_set.update({(v, u) for (u, v) in graph.edges})  # symmetric

    total_edges = len(graph.edges)
    missing_edges = 0
    total_non_edges = 0
    spurious_edges = 0

    for i in range(len(nodes)):
        n1 = nodes[i]
        if n1 not in coords:
            continue
        for j in range(i + 1, len(nodes)):
            n2 = nodes[j]
            if n2 not in coords:
                continue
            d = _euclidean(coords[n1], coords[n2])
            is_edge = (n1, n2) in edge_set

            if is_edge:
                if d > R_b:
                    missing_edges += 1
            else:
                total_non_edges += 1
                if d <= R_b:
                    spurious_edges += 1

    edge_fraction = 1.0 if total_edges == 0 else (total_edges - missing_edges) / total_edges
    non_edge_separation = 1.0 if total_non_edges == 0 else (total_non_edges - spurious_edges) / total_non_edges

    return {
        "n_total_edges": total_edges,
        "n_missing_edges": missing_edges,
        "edge_fraction": round(edge_fraction, 6),
        "n_total_non_edges": total_non_edges,
        "n_spurious_edges": spurious_edges,
        "non_edge_separation": round(non_edge_separation, 6),
        "R_b_um": R_b,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# FOV / spacing check
# ═══════════════════════════════════════════════════════════════════════════════


def fits_fov(
    coords: dict[str, tuple[float, float]],
    fov_x: float = FOV_X_DEFAULT,
    fov_y: float = FOV_Y_DEFAULT,
    min_spacing: float = MIN_SPACING_DEFAULT,
) -> dict:
    """Check hardware-compliance: FOV bounds, min atom spacing, atom count.

    Args:
        coords: Dict mapping atom ID → (x, y) in µm.
        fov_x: Max x-coordinate (µm). Default 75.0 (Aquila).
        fov_y: Max y-coordinate (µm). Default 76.0 (Aquila).
        min_spacing: Minimum pairwise atom spacing (µm). Default 4.0.

    Returns:
        Dict with ``fov_ok``, ``min_spacing_ok``, ``atom_count_ok``, plus
        summary boolean ``all_ok`` and detailed values.
    """
    n_atoms = len(coords)
    xs = [c[0] for c in coords.values()]
    ys = [c[1] for c in coords.values()]

    # FOV check: all coordinates must be within [0, fov_x] × [0, fov_y]
    x_max = max(xs) if xs else 0.0
    y_max = max(ys) if ys else 0.0
    x_min = min(xs) if xs else 0.0
    y_min = min(ys) if ys else 0.0
    fov_ok = (x_min >= 0.0 and y_min >= 0.0 and
              x_max <= fov_x and y_max <= fov_y)

    # Min pairwise spacing
    min_d = float("inf")
    values = list(coords.values())
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            d = _euclidean(values[i], values[j])
            if d < min_d:
                min_d = d
    if min_d == float("inf"):
        min_d = 0.0
    min_spacing_ok = min_d >= min_spacing

    atom_count_ok = n_atoms <= MAX_ATOMS

    return {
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
        "n_atoms": n_atoms,
        "max_atoms": MAX_ATOMS,
        "atom_count_ok": atom_count_ok,
        "all_ok": fov_ok and min_spacing_ok and atom_count_ok,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Artifact generator
# ═══════════════════════════════════════════════════════════════════════════════


def build_layout_artifact(
    graph: Any,
    s: float = S_DEFAULT,
    R_b: float = R_B_DEFAULT,
    *,
    prefix: str = "layout_chrono114",
) -> dict:
    """End-to-end layout artifact: assign coords, verify, check FOV.

    Args:
        graph: GeometricMoveGraph from geometric_moves.py.
        s: Lattice spacing in µm.
        R_b: Rydberg blockade radius in µm.
        prefix: Basename for the JSON artifact file (without .json).

    Returns:
        Dict with all layout fields ready for JSON serialization.
    """
    coords = assign_coords(graph, s=s)
    ud_result = verify_unit_disk(graph, coords, R_b=R_b)
    fov_result = fits_fov(coords)

    # Convert coords to JSON-serializable form
    coords_list: list[dict] = []
    for move_id in graph.nodes:
        x, y = coords.get(move_id, (0.0, 0.0))
        coords_list.append({
            "move_id": move_id,
            "x_um": x,
            "y_um": y,
            "module": graph.move_to_cell.get(move_id, (-1, -1))[0],
            "hour": graph.move_to_cell.get(move_id, (-1, -1))[1],
        })

    artifact: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pipeline": PIPELINE_TAG,
        "parameters": {
            "s_um": s,
            "R_b_um": R_b,
            "fov_x_um": FOV_X_DEFAULT,
            "fov_y_um": FOV_Y_DEFAULT,
            "min_spacing_um": MIN_SPACING_DEFAULT,
            "max_atoms": MAX_ATOMS,
        },
        "n_atoms": len(graph.nodes),
        "n_edges": len(graph.edges),
        "coords": coords_list,
        "edges": graph.edges,
        "unit_disk_edge_fraction": ud_result["edge_fraction"],
        "n_missing_edges": ud_result["n_missing_edges"],
        "non_edge_separation": ud_result["non_edge_separation"],
        "n_spurious_edges": ud_result["n_spurious_edges"],
        "fov_ok": fov_result["fov_ok"],
        "min_spacing": fov_result["min_spacing"],
        "min_spacing_ok": fov_result["min_spacing_ok"],
        "atom_count_ok": fov_result["atom_count_ok"],
        "all_ok": fov_result["all_ok"],
    }

    # Write artifact to disk
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    n = len(graph.nodes)
    artifact_path = RESULTS_DIR / f"{prefix}_n{n}.json"
    with open(artifact_path, "w") as f:
        json.dump(artifact, f, indent=2, default=str)
    artifact["_artifact_path"] = str(artifact_path)

    return artifact


# ═══════════════════════════════════════════════════════════════════════════════
# Main: generate chrono114 layout artifact
# ═══════════════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    from scripts.geometric_kernel.geometric_moves import (
        build_geometric_move_graph,
    )
    from scripts.quantum_kernel.effective_kernel import (
        build_reference_sample,
        load_prices_for_day,
    )

    # Use the same chrono_114 reference as warmstart_harness (T1 golden snapshot)
    prices = load_prices_for_day("2026-04-09")
    reference = build_reference_sample("chronological_fill", prices, target_on_hours=114)

    graph = build_geometric_move_graph(
        reference=reference,
        prices=prices,
        top_k=50,
    )

    artifact = build_layout_artifact(graph, s=S_DEFAULT, R_b=R_B_DEFAULT)
    print(f"Artifact written to: {artifact['_artifact_path']}")
    print(f"  n_atoms={artifact['n_atoms']}")
    print(f"  n_edges={artifact['n_edges']}")
    print(f"  unit_disk_edge_fraction={artifact['unit_disk_edge_fraction']}")
    print(f"  non_edge_separation={artifact['non_edge_separation']}")
    print(f"  fov_ok={artifact['fov_ok']}")
    print(f"  min_spacing={artifact['min_spacing']} µm")
    print(f"  all_ok={artifact['all_ok']}")
