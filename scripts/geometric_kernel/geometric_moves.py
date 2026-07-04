#!/usr/bin/env python3
"""Geometry-native move vocabulary — one move per atom, King-graph conflicts.

Design principle (from EMBEDDING_LIT.md T7 recommendation):
  - Each move maps to exactly ONE lattice cell: (module_id, hour).
  - Conflict = Chebyshev distance ≤ 1 on the module × hour grid (King graph).
  - Multi-cell Hybrid moves (pair_swap, dc_ls1, k_exchange) are excluded
    and documented in the exclusion log.
  - Target ≤ 64 atoms total (Aquila practical limit).

Provides:
  - ``GeometricMoveGraph`` — dataclass with nodes, edges, move→cell map,
    weights, and exclusion log.
  - ``build_geometric_move_graph()`` — main entry point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from scripts.quantum_kernel.effective_kernel import (
    EL_POWER_MW,
)

# Default dimensions (matching effective_kernel.py constants)
DEFAULT_N_EL: int = 6
DEFAULT_T_HOURS: int = 24

# ---------------------------------------------------------------------------
# Atom budget (Aquila practical limit)
# ---------------------------------------------------------------------------

# Raised from 64 -> 100 on 2026-07-03, then 100 -> 150 the same day for the
# post-fix N-scaling sweep (N=75/100/125/144 on top of the existing N=50
# rolling-campaign anchor). 144 = N_EL(6) x T_HOURS(24) is the hard ceiling
# for the current single-cell move vocabulary on a 24h reference, so 150
# leaves headroom without ever actually binding. This remains well within
# Aquila's real hardware limit of 256 sites (per QuEra device paradigm
# properties); 64/100 were self-imposed conservative defaults, not hardware
# constraints. Kept in sync with
# `scripts/quantum_kernel/ahs_king_layout.py`'s MAX_ATOMS.
MAX_ATOMS: int = 150

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class GeometricMoveGraph:
    """Complete output of ``build_geometric_move_graph()``.

    Attributes:
        nodes: Move IDs in the graph (pruned to top_k, ≤ MAX_ATOMS).
        edges: Conflict edges as (move_id_a, move_id_b) tuples.
        move_to_cell: Map from move_id to (module, hour) lattice cell.
        node_weights: Map from move_id to numeric weight (higher = better).
        exclusion_log: List of dicts documenting excluded Hybrid move types
            with keys ``move_type``, ``reason``, and optional ``n_candidates``.
    """

    nodes: list[str] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)
    move_to_cell: dict[str, tuple[int, int]] = field(default_factory=dict)
    node_weights: dict[str, float] = field(default_factory=dict)
    exclusion_log: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_geometric_move_graph(
    reference: dict[str, int],
    prices: list[float],
    top_k: int = 50,
    *,
    max_on_per_hour: int | None = None,
) -> GeometricMoveGraph:
    """Build a geometry-native move graph from a reference commitment.

    Each move is a single-cell geometric primitive:
      - **off** at (module, hour): turn the slot OFF (avoided electricity cost).
      - **on** at (module, hour): turn the slot ON (incurred electricity cost).

    Conflicts follow the King-graph rule: two moves conflict iff their
    (module, hour) cells are within Chebyshev distance ≤ 1.

    Args:
        reference: Commitment sample dict keyed by ``u_EL_{module}_{hour}``.
        prices: Hourly electricity prices (length T_HOURS).
        top_k: Maximum number of moves to retain after weight pruning.
        max_on_per_hour: Optional cap on ON count per hour (filters ON moves).

    Returns:
        ``GeometricMoveGraph`` with nodes, edges, cell mapping, weights,
        and an exclusion log documenting which Hybrid move types were dropped
        due to multi-cell geometry.
    """
    # Derive dimensions from inputs (not hardcoded constants)
    n_hours = len(prices)
    module_ids: set[int] = set()
    for key in reference:
        if key.startswith("u_EL_"):
            parts = key.split("_")
            if len(parts) >= 4:
                module_ids.add(int(parts[2]))
    n_modules = max(module_ids) + 1 if module_ids else DEFAULT_N_EL

    # ── Phase 1: Generate single-cell moves ────────────────────────────
    moves: list[dict[str, Any]] = []

    for module in range(n_modules):
        for hour in range(n_hours):
            is_on = int(reference.get(f"u_EL_{module}_{hour}", 0))

            if is_on:
                weight = EL_POWER_MW * float(prices[hour])
                moves.append({
                    "move_id": f"off_m{module}_h{hour}",
                    "module": module,
                    "hour": hour,
                    "direction": "off",
                    "weight": weight,
                })
            else:
                if max_on_per_hour is not None:
                    on_count = sum(
                        1 for m2 in range(n_modules)
                        if int(reference.get(f"u_EL_{m2}_{hour}", 0))
                    )
                    if on_count >= max_on_per_hour:
                        continue
                weight = -EL_POWER_MW * float(prices[hour])
                moves.append({
                    "move_id": f"on_m{module}_h{hour}",
                    "module": module,
                    "hour": hour,
                    "direction": "on",
                    "weight": weight,
                })

    # ── Phase 2: Prune to top_k by absolute weight ─────────────────────
    moves.sort(key=lambda m: abs(m["weight"]), reverse=True)
    cap = min(top_k, MAX_ATOMS)
    moves = moves[:cap]

    # ── Phase 3: Build conflict edges (Chebyshev ≤ 1) ──────────────────
    move_to_cell: dict[str, tuple[int, int]] = {
        m["move_id"]: (m["module"], m["hour"]) for m in moves
    }
    node_weights: dict[str, float] = {
        m["move_id"]: m["weight"] for m in moves
    }
    nodes = [m["move_id"] for m in moves]

    edges: list[tuple[str, str]] = []
    n = len(moves)
    for i in range(n):
        mi, hi = moves[i]["module"], moves[i]["hour"]
        idi = moves[i]["move_id"]
        for j in range(i + 1, n):
            mj, hj = moves[j]["module"], moves[j]["hour"]
            idj = moves[j]["move_id"]
            chebyshev = max(abs(mi - mj), abs(hi - hj))
            if chebyshev <= 1:
                edges.append((idi, idj))

    # ── Phase 4: Build exclusion log ───────────────────────────────────
    exclusion_log: list[dict[str, Any]] = [
        {
            "move_type": "pair_swap",
            "reason": (
                "Touches two distinct (module, hour) cells: off_slot (i,t) + "
                "on_slot (j,t) for i≠j. Cannot be represented as a single "
                "atom on the geometry lattice. Decompose into separate "
                "off/on primitives."
            ),
        },
        {
            "move_type": "dc_ls1",
            "reason": (
                "De-commits T_down=4 consecutive hours on the same module, "
                "spanning cells (m, h) through (m, h+3). Four distinct "
                "lattice cells — cannot be a single atom. Use individual "
                "dc_ls2 (single-hour) primitives instead."
            ),
        },
        {
            "move_type": "k_exchange",
            "reason": (
                "Exchanges k=2 expensive modules for k=2 cheap modules at "
                "the same hour, touching up to 4 distinct (module, hour) "
                "cells. Multi-atom geometry — excluded. Decompose into "
                "separate off/on primitives per module-hour."
            ),
        },
    ]

    return GeometricMoveGraph(
        nodes=nodes,
        edges=edges,
        move_to_cell=move_to_cell,
        node_weights=node_weights,
        exclusion_log=exclusion_log,
    )
