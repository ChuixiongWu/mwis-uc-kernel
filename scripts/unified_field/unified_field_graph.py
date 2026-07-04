#!/usr/bin/env python3
"""Unified-field graph builder for kept excitations with node weights, conflicts,
coefficient ranges, and optional QUBO/Ising representation.

Consumes ``GeneratorResult`` (Task 13) and produces ``GraphResult`` with full
graph metrics, compatibility assessments, and dry-run/preflight metadata only.
Hardware submission is explicitly ``False`` — this module performs no device
interaction.

Provides:
  - ``GraphResult`` — dataclass with node/edge counts, density, max degree,
    component count, coefficient range, and compatibility notes.
  - ``build_unified_graph()`` — builds the conflict graph from GeneratorResult.
  - ``compute_graph_metrics()`` — computes metrics from adjacency + weights.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# GraphResult dataclass
# ---------------------------------------------------------------------------


@dataclass
class GraphResult:
    """Complete output of ``build_unified_graph()``.

    Attributes:
        n_nodes: Number of nodes (kept excitations).
        n_edges: Number of conflicting node pairs.
        density: Graph density = n_edges / (n_nodes × (n_nodes − 1) / 2).
        max_degree: Maximum number of conflicts per node.
        components: Number of connected components in the conflict graph.
        coefficient_range: Dict with QUBO diagonal range and U penalty.
            Keys: ``min``, ``max``, ``U_penalty``, ``dynamic_range``.
        hardware_submission: Always ``False`` (dry-run/preflight only).
        scaling_spec_id: Frozen scaling spec identifier (``"UFS-v1.0.0"``).
        compatibility_notes: MWIS/QUBO/AHS dry-run assessment string.
        node_weights: Per-node unified-field weight totals.
        adjacency: Sparse adjacency list (list of lists of neighbour indices).
        tsp_edge_count: Number of edges added due to TSP (Terminal Scarcity
            Penalty) same-hour resource contention (0 when TSP is disabled).
    """

    n_nodes: int
    n_edges: int
    density: float
    max_degree: int
    components: int
    coefficient_range: dict[str, float]
    hardware_submission: bool = False
    scaling_spec_id: str = "UFS-v1.0.0"
    compatibility_notes: str = ""
    node_weights: list[float] = field(default_factory=list)
    adjacency: list[list[int]] = field(default_factory=list)
    tsp_edge_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict for artifact export."""
        return {
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "density": round(self.density, 6),
            "max_degree": self.max_degree,
            "components": self.components,
            "coefficient_range": dict(self.coefficient_range),
            "hardware_submission": self.hardware_submission,
            "scaling_spec_id": self.scaling_spec_id,
            "compatibility_notes": self.compatibility_notes,
            "node_weights": [float(w) for w in self.node_weights],
            "adjacency": self.adjacency,
            "tsp_edge_count": self.tsp_edge_count,
        }

    def to_json(self) -> str:
        """Serialise to a JSON string."""
        return json.dumps(self.to_dict(), indent=2)


# ---------------------------------------------------------------------------
# ResourceConstraint dataclass — Layer 2 of the three-layer architecture
# ---------------------------------------------------------------------------


@dataclass
class ResourceConstraint:
    """A single linear resource constraint for MILP-based MWIS solving.

    Three-layer architecture (UFS-v2):
      Layer 1 — physical conflicts → graph edges (``build_conflict_graph``)
      Layer 2 — resource constraints → MILP linear (this dataclass, solved in T5)
      Layer 3 — unified-field scoring → MILP objective coefficients

    Attributes:
        name: Human-readable identifier, e.g. ``"tsp_late_hour_20"``,
            ``"contract_floor"``.
        sense: Constraint direction, ``"<="`` (max) or ``">="`` (min).
        coefficients: Mapping from ``move_id`` strings to float coefficients.
            A move not in this dict is assumed to have coefficient 0.
        rhs: Right-hand side of the constraint (the bound value).
        per_hour: If ``True``, this constraint is instantiated once per hour
            (used for per-hour aggregate constraints like TSP).
    """

    name: str
    sense: str
    coefficients: dict[str, float]
    rhs: float
    per_hour: bool = False


# ---------------------------------------------------------------------------
# Excitation conflict detection
# ---------------------------------------------------------------------------


def _excitations_conflict(
    exc_a: Any, exc_b: Any, touched_modules_a: set[int] | None = None
) -> bool:
    """Return True when two excitations cannot be applied together.

    Two excitations conflict if they touch:
      1. The same slot-hour (same module AND same hour), or
      2. The same module (any hour).

    Args:
        exc_a: First excitation (must have ``off_slots`` / ``on_slots``
            tuples of ``Slot`` objects, or a ``touched_slots`` property).
        exc_b: Second excitation.
        touched_modules_a: Pre-computed set of modules touched by *exc_a*
            (optional optimisation for bulk checks).
    """
    # Resolve touched-slots for both excitations
    if hasattr(exc_a, "touched_slots"):
        touched_a: set = exc_a.touched_slots
    else:
        off_a = getattr(exc_a, "off_slots", ())
        on_a = getattr(exc_a, "on_slots", ())
        touched_a = set(off_a) | set(on_a)

    if hasattr(exc_b, "touched_slots"):
        touched_b: set = exc_b.touched_slots
    else:
        off_b = getattr(exc_b, "off_slots", ())
        on_b = getattr(exc_b, "on_slots", ())
        touched_b = set(off_b) | set(on_b)

    # Rule 1: same slot-hour
    if touched_a & touched_b:
        return True

    # Rule 2: same module (any hour)
    if touched_modules_a is None:
        modules_a = {s.module for s in touched_a}
    else:
        modules_a = touched_modules_a
    modules_b = {s.module for s in touched_b}

    if modules_a & modules_b:
        return True

    return False


# ---------------------------------------------------------------------------
# TSP (Terminal Scarcity Penalty) overlap computation
# ---------------------------------------------------------------------------

# Default late hours for TSP: terminal hours where physical tank/delivery
# constraints bind, causing resource contention.
_DEFAULT_TSP_LATE_HOURS: tuple[int, ...] = (20, 21, 22, 23)


def _extract_on_hours(exc: Any) -> set[int]:
    """Extract ON-slot hours from an excitation object or move_id string.

    Args:
        exc: An excitation object with an ``on_slots`` attribute (tuple of
            ``Slot`` objects, each with a ``.hour`` integer), an object with
            a ``move_id`` string attribute, or a plain string move_id.

    Returns:
        Set of integer hours where the excitation turns a module ON.
    """
    if isinstance(exc, str):
        return _parse_on_hours_from_move_id(exc)
    hours: set[int] = set()
    if hasattr(exc, "on_slots"):
        for s in exc.on_slots:
            hours.add(int(s.hour))
    elif hasattr(exc, "move_id") and isinstance(exc.move_id, str):
        return _parse_on_hours_from_move_id(exc.move_id)
    return hours


def _parse_on_hours_from_move_id(move_id: str) -> set[int]:
    """Extract ON-hour values from a move_id string.

    Move IDs generated by the unified-field generators follow the pattern::

        rr_block_m0_off0_1_2_3_on20_21_22_23

    The ``_on`` section lists the ON-slot hours separated by underscores.

    Args:
        move_id: The move identifier string.

    Returns:
        Set of integer ON hours.  Empty if no ``_on`` section found.
    """
    import re

    m = re.search(r"_on_?(\d+(?:_\d+)*)", move_id)
    if not m:
        return set()
    return {int(h) for h in m.group(1).split("_")}


def compute_tsp_overlap(
    selected_moves: list,
    late_hours: set[int] | None = None,
) -> dict[tuple, int]:
    """Compute ON-hour intersection for late hours between move pairs.

    For each pair of moves (i, j), computes the cardinality of the
    intersection of their ON hours restricted to *late_hours*::

        overlap(i, j) = |on_hours(i) ∩ on_hours(j) ∩ late_hours|

    This is the core quantity for the Terminal Scarcity Penalty: moves
    that share scarce late-hour ON slots compete for limited physical
    terminal tank capacity.

    Args:
        selected_moves: List of excitation objects (with ``on_slots``) or
            move_id strings (parsed for ON hours).
        late_hours: Set of hour integers considered "late" for terminal
            scarcity.  Defaults to ``{20, 21, 22, 23}``.

    Returns:
        Dict mapping ``(move_id_i, move_id_j)`` → overlap_count (int).
        Only pairs with overlap > 0 are included.  Keys are sorted
        lexicographically to avoid duplicates.
    """
    if late_hours is None:
        late_hours = set(_DEFAULT_TSP_LATE_HOURS)

    # Build move_id → late ON hours mapping
    move_on_hours: list[tuple[str, set[int]]] = []
    for move in selected_moves:
        mid = move.move_id if hasattr(move, "move_id") else str(move)
        all_on = _extract_on_hours(move)
        late_on = all_on & late_hours
        move_on_hours.append((mid, late_on))

    result: dict[tuple, int] = {}
    n = len(move_on_hours)
    for i in range(n):
        mid_i, late_i = move_on_hours[i]
        if not late_i:
            continue
        for j in range(i + 1, n):
            mid_j, late_j = move_on_hours[j]
            if not late_j:
                continue
            overlap = len(late_i & late_j)
            if overlap > 0:
                # Canonical key: lexicographically ordered pair
                key = (mid_i, mid_j) if mid_i < mid_j else (mid_j, mid_i)
                result[key] = overlap

    return result


# ---------------------------------------------------------------------------
# Graph metrics computation
# ---------------------------------------------------------------------------


def compute_graph_metrics(adjacency: list[list[int]], weights: list[float]) -> dict:
    """Compute standard graph metrics from an adjacency list and node weights.

    Args:
        adjacency: Sparse adjacency as list-of-lists.  ``adjacency[i]`` contains
            the indices of all nodes conflicting with node ``i``.
        weights: Per-node weight values (arbitrary sign).

    Returns:
        Dict with keys: ``n_nodes``, ``n_edges``, ``density``, ``max_degree``,
        ``components``, ``coefficient_range``.

        *coefficient_range* is the QUBO diagonal range plus the conflict
        penalty ``U`` per UFS-v1.0.0 §5.2.
    """
    n_nodes = len(adjacency)

    if n_nodes == 0:
        return {
            "n_nodes": 0,
            "n_edges": 0,
            "density": 0.0,
            "max_degree": 0,
            "components": 0,
            "coefficient_range": {"min": 0.0, "max": 0.0, "U_penalty": 100.0},
        }

    # -- edges and degrees ---------------------------------------------------
    n_edges = 0
    max_degree = 0
    for neighbors in adjacency:
        deg = len(neighbors)
        n_edges += deg
        if deg > max_degree:
            max_degree = deg
    n_edges //= 2  # each edge counted twice in undirected graph

    # -- density -------------------------------------------------------------
    if n_nodes > 1:
        max_possible = n_nodes * (n_nodes - 1) // 2
        density = n_edges / max_possible
    else:
        density = 0.0

    # -- connected components (BFS) ------------------------------------------
    visited = [False] * n_nodes
    components = 0
    for start in range(n_nodes):
        if visited[start]:
            continue
        components += 1
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            u = queue.popleft()
            for v in adjacency[u]:
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)

    # -- coefficient range (QUBO diagonal) -----------------------------------
    abs_weights = [abs(w) for w in weights] if weights else [0.0]
    max_abs_w = float(max(abs_weights))
    U_penalty = 2.0 * max_abs_w + 100.0  # UFS-v1.0.0 §5.2

    min_diag = -max_abs_w
    max_diag = -min(abs_weights) if weights else 0.0
    # QUBO diagonal: Q_{i,i} = -weight_i
    # Min diagonal: most negative = -max(|weight|) when weights are positive
    # Max diagonal: least negative = -min(|weight|) — actually the largest value
    # We need [min(Q_{i,i}), max(Q_{i,i})] across all i
    diag_vals = [-float(w) for w in weights]
    min_diag = float(min(diag_vals))
    max_diag = float(max(diag_vals))

    return {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "density": density,
        "max_degree": max_degree,
        "components": components,
        "coefficient_range": {
            "min": min_diag,
            "max": max_diag,
            "U_penalty": U_penalty,
            "dynamic_range": max_diag - min_diag,
        },
    }


# ---------------------------------------------------------------------------
# Main graph builder
# ---------------------------------------------------------------------------


def build_unified_graph(
    generator_result: Any,
    *,
    tsp_enabled: bool = False,
    tsp_P: float = 0.0,
    tsp_late_hours: tuple[int, ...] = _DEFAULT_TSP_LATE_HOURS,
) -> GraphResult:
    """Build an MWIS/QUBO conflict graph from a ``GeneratorResult``.

    .. deprecated-preferred::
        Use ``build_conflict_graph()`` for physical conflict edges only, then
        layer resource constraints and TSP on top via ``solve_constrained_mwis()``.
        This function conflates Layer 1 (physical edges) with Layer 2 (TSP edges
        as hard conflicts), which is architecturally incorrect.

    Uses only post-pruning kept excitations.  Node weights are the
    unified-field totals.  Conflicts follow the two-rule criterion:
    same slot-hour OR same module.

    When TSP (Terminal Scarcity Penalty) is enabled, additional conflict
    edges are added between excitation pairs that share ON hours within
    the late-hour window.  These hard-conflict edges encode physical
    resource competition: moves that target the same scarce late hour
    compete for limited terminal tank capacity and become mutually
    exclusive in the MWIS solution.

    QUBO representation (UFS-v1.0.0 §7.2):
      - ``Q_{i,i} = -weight_i``  (maximisation → minimisation)
      - ``Q_{i,j} = U`` for conflicting pairs
      - ``U = 2 × max(|weights|) + 100``

    Args:
        generator_result: ``GeneratorResult`` from
            ``generate_unified_excitations()``.  Must have non-null
            ``pruning_result`` with a ``kept`` attribute.
        tsp_enabled: When ``True`` and ``tsp_P > 0``, add TSP conflict
            edges for same-hour late-hour overlap.  Default ``False``.
        tsp_P: TSP penalty coefficient.  When > 0 (and ``tsp_enabled``),
            pairs sharing late ON hours receive hard-conflict edges.
            Default ``0.0`` (TSP disabled).
        tsp_late_hours: Hours considered "late" for terminal scarcity.
            Default ``(20, 21, 22, 23)``.

    Returns:
        ``GraphResult`` with full graph statistics, coefficient range,
        compatibility assessment, dry-run metadata, and TSP edge count.
        Hardware submission is always ``False``.

    Raises:
        ValueError: If generator_result has no pruning result or
            pruning_result is None.
    """
    pruning_result = generator_result.pruning_result
    if pruning_result is None:
        raise ValueError(
            "GeneratorResult.pruning_result is None — cannot build graph "
            "without post-pruning excitations"
        )

    kept_excitations = list(pruning_result.kept)
    n_nodes = len(kept_excitations)

    # Build excitation → weight lookup
    exc_to_weight: dict[int, float] = {}
    for exc, w_res in zip(generator_result.excitations, generator_result.weights):
        exc_to_weight[id(exc)] = w_res.total

    node_weights = [exc_to_weight.get(id(exc), getattr(exc, "weight", 0.0)) for exc in kept_excitations]

    # Pre-compute touched modules for Rule 2 optimisation
    touched_modules: list[set[int]] = []
    for exc in kept_excitations:
        if hasattr(exc, "touched_slots"):
            touched = exc.touched_slots
        else:
            touched = set(getattr(exc, "off_slots", ())) | set(getattr(exc, "on_slots", ()))
        touched_modules.append({s.module for s in touched})

    # Build adjacency list
    adjacency: list[list[int]] = [[] for _ in range(n_nodes)]
    # Track which pairs already have edges (to avoid double-counting TSP edges)
    existing_edges: set[tuple[int, int]] = set()

    for i in range(n_nodes):
        exc_i = kept_excitations[i]
        mods_i = touched_modules[i]
        for j in range(i + 1, n_nodes):
            exc_j = kept_excitations[j]
            # Fast pre-check: module overlap
            if mods_i & touched_modules[j]:
                # Check full conflict (slot-hour may also trigger)
                if _excitations_conflict(exc_i, exc_j, mods_i):
                    adjacency[i].append(j)
                    adjacency[j].append(i)
                    existing_edges.add((i, j))

    # ── TSP (Terminal Scarcity Penalty) additional conflict edges ──────────
    tsp_edge_count = 0
    if tsp_enabled and tsp_P > 0:
        late_hours_set = set(tsp_late_hours)
        # Pre-compute late ON hours for each excitation
        late_on_hours: list[set[int]] = []
        for exc in kept_excitations:
            late_on_hours.append(_extract_on_hours(exc) & late_hours_set)

        for i in range(n_nodes):
            late_i = late_on_hours[i]
            if not late_i:
                continue
            for j in range(i + 1, n_nodes):
                if (i, j) in existing_edges:
                    continue  # already have a hard-conflict edge
                late_j = late_on_hours[j]
                if not late_j:
                    continue
                overlap = late_i & late_j
                if overlap:
                    adjacency[i].append(j)
                    adjacency[j].append(i)
                    tsp_edge_count += 1

    # Compute metrics
    metrics = compute_graph_metrics(adjacency, node_weights)

    # Build coefficient range dict
    coeff_range = metrics["coefficient_range"]
    coeff_range["U_penalty"] = coeff_range.get("U_penalty", 0.0)

    # Compatibility assessment
    compatibility = _assess_compatibility(
        n_nodes=metrics["n_nodes"],
        n_edges=metrics["n_edges"],
        coefficient_range=coeff_range,
        max_degree=metrics["max_degree"],
    )

    return GraphResult(
        n_nodes=metrics["n_nodes"],
        n_edges=metrics["n_edges"],
        density=metrics["density"],
        max_degree=metrics["max_degree"],
        components=metrics["components"],
        coefficient_range=coeff_range,
        hardware_submission=False,
        scaling_spec_id="UFS-v1.0.0",
        compatibility_notes=compatibility,
        node_weights=node_weights,
        adjacency=adjacency,
        tsp_edge_count=tsp_edge_count,
    )


# ---------------------------------------------------------------------------
# build_conflict_graph — physical conflicts only (Layer 1)
# ---------------------------------------------------------------------------


def build_conflict_graph(generator_result: Any) -> GraphResult:
    """Build a conflict graph with ONLY physical pairwise conflicts.

    Physical conflicts only.  No resource constraints, no TSP edges.

    This is Layer 1 of the three-layer UFS-v2 architecture:
      Layer 1 — physical conflicts → graph edges (this function)
      Layer 2 — resource constraints → MILP linear (``ResourceConstraint``)
      Layer 3 — unified-field scoring → MILP objective coefficients

    Produces a ``GraphResult`` with ``tsp_edge_count=0``.  For backward
    compatibility, this is equivalent to ``build_unified_graph(tsp_enabled=False)``
    but has a cleaner interface with no TSP parameters.

    Args:
        generator_result: ``GeneratorResult`` from
            ``generate_unified_excitations()``.  Must have non-null
            ``pruning_result`` with a ``kept`` attribute.

    Returns:
        ``GraphResult`` with physical-conflict-only graph, ``tsp_edge_count=0``.
        Hardware submission is always ``False``.

    Raises:
        ValueError: If generator_result has no pruning result or
            pruning_result is None.
    """
    pruning_result = generator_result.pruning_result
    if pruning_result is None:
        raise ValueError(
            "GeneratorResult.pruning_result is None — cannot build graph "
            "without post-pruning excitations"
        )

    kept_excitations = list(pruning_result.kept)
    n_nodes = len(kept_excitations)

    # Build excitation → weight lookup
    exc_to_weight: dict[int, float] = {}
    for exc, w_res in zip(generator_result.excitations, generator_result.weights):
        exc_to_weight[id(exc)] = w_res.total

    node_weights = [exc_to_weight.get(id(exc), getattr(exc, "weight", 0.0)) for exc in kept_excitations]

    # Pre-compute touched modules for Rule 2 optimisation
    touched_modules: list[set[int]] = []
    for exc in kept_excitations:
        if hasattr(exc, "touched_slots"):
            touched = exc.touched_slots
        else:
            touched = set(getattr(exc, "off_slots", ())) | set(getattr(exc, "on_slots", ()))
        touched_modules.append({s.module for s in touched})

    # Build adjacency list — physical conflicts only (same slot-hour OR same module)
    adjacency: list[list[int]] = [[] for _ in range(n_nodes)]

    for i in range(n_nodes):
        exc_i = kept_excitations[i]
        mods_i = touched_modules[i]
        for j in range(i + 1, n_nodes):
            exc_j = kept_excitations[j]
            if mods_i & touched_modules[j]:
                if _excitations_conflict(exc_i, exc_j, mods_i):
                    adjacency[i].append(j)
                    adjacency[j].append(i)

    # Compute metrics
    metrics = compute_graph_metrics(adjacency, node_weights)

    # Build coefficient range dict
    coeff_range = metrics["coefficient_range"]
    coeff_range["U_penalty"] = coeff_range.get("U_penalty", 0.0)

    # Compatibility assessment
    compatibility = _assess_compatibility(
        n_nodes=metrics["n_nodes"],
        n_edges=metrics["n_edges"],
        coefficient_range=coeff_range,
        max_degree=metrics["max_degree"],
    )

    return GraphResult(
        n_nodes=metrics["n_nodes"],
        n_edges=metrics["n_edges"],
        density=metrics["density"],
        max_degree=metrics["max_degree"],
        components=metrics["components"],
        coefficient_range=coeff_range,
        hardware_submission=False,
        scaling_spec_id="UFS-v1.0.0",
        compatibility_notes=compatibility,
        node_weights=node_weights,
        adjacency=adjacency,
        tsp_edge_count=0,
    )


# ---------------------------------------------------------------------------
# solve_constrained_mwis — MILP interface (Layer 2 + Layer 3)
# ---------------------------------------------------------------------------


def solve_constrained_mwis(
    graph: Any,
    weights: dict[str, float],
    resource_constraints: list[ResourceConstraint],
    *,
    time_limit_s: float = 120.0,
) -> dict:
    """Solve MWIS subject to resource constraints. IMPLEMENTATION IN T5.

    Args:
        graph: A ``networkx.Graph`` or ``GraphResult`` with conflict edges.
        weights: Mapping from ``move_id`` to objective weight (Layer 3).
        resource_constraints: List of ``ResourceConstraint`` objects (Layer 2).
        time_limit_s: Solver time budget in seconds.

    Returns:
        Dict with keys: ``status``, ``objective``, ``selected_moves``,
        ``n_selected``, ``constraint_slacks``.

    Raises:
        NotImplementedError: Always — implementation deferred to T5.
    """
    raise NotImplementedError("T5")


# ---------------------------------------------------------------------------
# Compatibility assessment
# ---------------------------------------------------------------------------


def _assess_compatibility(
    n_nodes: int,
    n_edges: int,
    coefficient_range: dict[str, float],
    max_degree: int,
) -> str:
    """Assess MWIS, QUBO, and AHS compatibility for dry-run reporting.

    Args:
        n_nodes: Number of kept-excitation nodes.
        n_edges: Number of conflicting node pairs.
        coefficient_range: QUBO diagonal range and U penalty dict.
        max_degree: Maximum conflicts per node.

    Returns:
        Multi-line assessment string.
    """
    lines: list[str] = []

    # ── MWIS exact solver fit ────────────────────────────────────────────
    mwis_nodes_ok = n_nodes < 200
    mwis_edges_ok = n_edges < 5000
    if mwis_nodes_ok and mwis_edges_ok:
        lines.append("MWIS: exact (fits HiGHS MILP budget — nodes < 200, edges < 5000).")
    elif mwis_nodes_ok:
        lines.append(
            "MWIS: marginal — nodes OK but edges exceed 5000; exact solve may be slow."
        )
    elif mwis_edges_ok:
        lines.append(
            "MWIS: marginal — edges OK but nodes exceed 200; exact solve may be slow."
        )
    else:
        lines.append(
            "MWIS: large graph — both node and edge counts exceed exact-solver "
            "budgets; consider greedy or heuristic solver."
        )

    # ── QUBO dynamic range ───────────────────────────────────────────────
    dynamic_range = coefficient_range.get("dynamic_range", 0.0)
    # D-Wave Advantage coupler range ≈ 2^15 ≈ 32768 distinct levels
    dwave_bits = 15
    dwave_max_range = 2**dwave_bits  # 32768
    if dynamic_range <= dwave_max_range:
        lines.append(
            f"QUBO: coefficient range {dynamic_range:.1f} fits {dwave_bits}-bit "
            f"dynamic range ({dwave_max_range}); no rescaling required."
        )
    else:
        lines.append(
            f"QUBO: coefficient range {dynamic_range:.1f} exceeds {dwave_bits}-bit "
            f"hardware range ({dwave_max_range}); linear rescaling would be needed "
            "before embedding (UFS-v1.0.0 §7.4)."
        )

    # ── AHS unit-disk embedding ──────────────────────────────────────────
    # AHS (analogue Hamiltonian simulation) requires a unit-disk graph
    # embedding.  Our conflict graph is defined by combinatorial rules
    # (slot-hour + module), not by geometric distances.
    lines.append(
        "AHS: dry-run only — conflict graph is combinatorial (slot-hour + module "
        "rules), not a unit-disk embedding.  No geometric coordinates defined.  "
        "AHS embeddability cannot be asserted without a spatial embedding scheme."
    )

    # ── Summary ──────────────────────────────────────────────────────────
    lines.append(
        "Hardware submission: FALSE — this is a preflight/dry-run artifact.  "
        "No device interaction performed."
    )

    return "\n".join(lines)
