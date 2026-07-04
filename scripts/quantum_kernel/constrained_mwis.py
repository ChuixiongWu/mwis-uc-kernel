#!/usr/bin/env python3
"""Constrained MWIS solver via HiGHS MILP with resource constraints (T5).

Three-layer UFS-v2 architecture:
  Layer 1 — physical conflicts → graph edges (``build_conflict_graph``)
  Layer 2 — resource constraints → MILP linear (``ResourceConstraint``)
  Layer 3 — unified-field scoring → MILP objective coefficients

This module implements Layer 2 + Layer 3: MILP solve with both pairwise
conflict constraints AND linear resource constraints.

See Also:
    - ``scripts/quantum_kernel/unified_field_graph.py`` — ResourceConstraint,
      GraphResult, build_conflict_graph
    - ``scripts/quantum_kernel/effective_kernel.py`` — solve_exact_mwis_graph
      (unconstrained MILP pattern)
    - ``scripts/mwis/classical_baselines.py`` — solve_exact_mwis (ILP reference)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from scripts.quantum_kernel.kernel_field_bridge import GraphResult, ResourceConstraint


# ═══════════════════════════════════════════════════════════════════════════════
# solve_constrained_mwis
# ═══════════════════════════════════════════════════════════════════════════════


def solve_constrained_mwis(
    graph: Any,
    weights: dict[str, float],
    resource_constraints: list[ResourceConstraint],
    *,
    time_limit_s: float = 120.0,
) -> dict:
    """Solve MWIS subject to resource constraints via HiGHS MILP.

    Formulation::

        max  Σ w_i · x_i
        s.t.  x_u + x_v ≤ 1                     ∀ (u, v) ∈ E    (pairwise)
              Σ ᵢ coeffᵢ · x_i ≤ (≥) rhs        ∀ c ∈ C         (resource)
              x_i ∈ {0, 1}

    where *E* is the conflict-graph edge set, *C* is the list of
    ``ResourceConstraint`` objects, and *w_i* are the unified-field
    objective weights.

    Accepts both ``networkx.Graph`` and ``GraphResult`` as input so that
    the caller can use whichever representation is convenient.  For
    ``GraphResult``, node identities are derived from the *weights* dict
    keys (sorted); the adjacency list is used directly.

    Over-constrained problems (infeasible MILP) are handled gracefully:
    the return dict has ``status="over_constrained"`` rather than raising
    an exception.

    Args:
        graph: A ``networkx.Graph`` whose nodes are *move_id* strings,
            **or** a ``GraphResult`` produced by
            ``build_conflict_graph()``.  When the graph has a
            ``node_weights`` attribute the ``GraphResult`` code-path is
            used; otherwise the ``nx.Graph`` path is taken.
        weights: Mapping from *move_id* → unified-field weight
            (Layer 3 objective coefficient).
        resource_constraints: Linear resource constraints (Layer 2).
            Each ``ResourceConstraint`` contributes one row to the
            MILP constraint matrix.
        time_limit_s: HiGHS solver time budget in seconds.  Default 120.

    Returns:
        dict with keys:
            - **status** (``str``) —
              ``"optimal"``, ``"feasible"``, ``"empty"``,
              ``"over_constrained"``, ``"timeout"``, or ``"error"``.
            - **objective** (``float | None``) — total weight of selected
              moves, or ``None`` when no feasible solution was found.
            - **selected_move_ids** (``list[str]``) — move_ids with
              x_i == 1 in the solution.
            - **n_selected** (``int``) — cardinality of the selected set.
            - **n_nodes** (``int``) — total number of nodes in the graph.
            - **n_resource_constraints** (``int``) — length of
              *resource_constraints*.
            - **runtime_s** (``float``) — wall-clock solve time.
            - **solver_message** (``str``) — raw HiGHS termination message.
    """
    t0 = time.time()
    n_constraints = len(resource_constraints)

    # ── 1.  Extract node list, weight vector, and edge list ─────────────────
    if hasattr(graph, "node_weights"):
        # ── GraphResult path ────────────────────────────────────────────
        # Derive move_ids from the weights dict (sorted for determinism).
        move_ids = sorted(weights.keys())
        n = len(move_ids)
        node_weights = np.array([weights.get(mid, 0.0) for mid in move_ids], dtype=float)

        # Build undirected edge list from the index-based adjacency.
        # adjacency[i] is a list of neighbour *indices*.
        edges: list[tuple[str, str]] = []
        adj = graph.adjacency  # list[list[int]]
        for i in range(min(n, len(adj))):
            for j in adj[i]:
                if i < j < n:  # upper triangle only
                    edges.append((move_ids[i], move_ids[j]))
    else:
        # ── nx.Graph path ───────────────────────────────────────────────
        move_ids = list(graph.nodes())
        n = len(move_ids)
        # Weight priority: explicit *weights* dict > node attribute "weight"
        node_weights = np.array(
            [
                weights.get(mid, float(graph.nodes[mid].get("weight", 0.0)))
                for mid in move_ids
            ],
            dtype=float,
        )
        edges = list(graph.edges())  # list[tuple[str, str]]

    # ── Empty-graph fast path ────────────────────────────────────────────────
    if n == 0:
        return {
            "status": "empty",
            "objective": 0.0,
            "selected_move_ids": [],
            "n_selected": 0,
            "n_nodes": 0,
            "n_resource_constraints": n_constraints,
            "runtime_s": time.time() - t0,
            "solver_message": "Empty graph — no nodes to select.",
        }

    # ── 2.  Build node → index mapping ──────────────────────────────────────
    idx: dict[str, int] = {mid: i for i, mid in enumerate(move_ids)}

    # ── 3.  Construct MILP matrices ─────────────────────────────────────────
    # Objective:  maximise  Σ w_i x_i  →  minimise  -Σ w_i x_i
    c = -node_weights

    # Constraint matrix in COO format (rows, cols, data).
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    lb: list[float] = []  # lower bounds
    ub: list[float] = []  # upper bounds

    # ── 3a.  Pairwise conflict constraints:  x_u + x_v ≤ 1 ──────────────────
    for row, (u, v) in enumerate(edges):
        iu = idx.get(u)
        iv = idx.get(v)
        if iu is None or iv is None:
            continue  # edge references a node not in *weights*
        rows.extend([row, row])
        cols.extend([iu, iv])
        data.extend([1.0, 1.0])
        lb.append(-np.inf)
        ub.append(1.0)

    # ── 3b.  Resource constraints:  Σ coeff[mid] · x[mid] ≤ (≥) rhs ─────────
    for rc in resource_constraints:
        # Resolve coefficients → (col_index, coefficient) pairs for moves
        # that actually appear in this graph.
        rc_pairs: list[tuple[int, float]] = []
        for mid, coeff in rc.coefficients.items():
            i = idx.get(mid)
            if i is not None:
                rc_pairs.append((i, coeff))

        # Trivially satisfied constraints:  0 ≤ rhs  (rhs ≥ 0)  or
        #                                   0 ≥ rhs  (rhs ≤ 0)
        if not rc_pairs and (
            (rc.sense == "<=" and rc.rhs >= 0)
            or (rc.sense == ">=" and rc.rhs <= 0)
        ):
            continue  # no variables involved AND the bound is already met

        # Add one matrix row for this constraint.
        row = len(lb)
        for col_i, coeff in rc_pairs:
            rows.append(row)
            cols.append(col_i)
            data.append(coeff)

        if rc.sense == "<=":
            lb.append(-np.inf)
            ub.append(rc.rhs)
        elif rc.sense == ">=":
            lb.append(rc.rhs)
            ub.append(np.inf)
        else:
            raise ValueError(
                f"Unknown constraint sense {rc.sense!r} in "
                f"ResourceConstraint(name={rc.name!r}); expected '<=' or '>='."
            )

    # ── 4.  Assemble linear-constraint object ───────────────────────────────
    n_rows = len(lb)
    if n_rows > 0:
        A = coo_matrix((data, (rows, cols)), shape=(n_rows, n)).tocsr()
        constraints = LinearConstraint(A, np.array(lb), np.array(ub))
    else:
        constraints = None

    # Variable bounds: 0 ≤ x_i ≤ 1, integer (binary)
    bounds = Bounds(np.zeros(n), np.ones(n))
    integrality = np.ones(n)

    # ── 5.  Call HiGHS via scipy ────────────────────────────────────────────
    kwargs: dict[str, Any] = {
        "c": c,
        "bounds": bounds,
        "integrality": integrality,
        "options": {"time_limit": time_limit_s},
    }
    if constraints is not None:
        kwargs["constraints"] = constraints

    result = milp(**kwargs)
    elapsed = time.time() - t0

    # ── 6.  Interpret solver output ─────────────────────────────────────────
    msg = str(result.message) if hasattr(result, "message") else ""

    if result.x is None:
        # No primal solution returned — classify the failure.
        msg_lower = msg.lower()
        # HiGHS status codes: 2 = kInfeasible, 1 = kTimeLimit
        status_code = getattr(result, "status", -1)

        if "infeasible" in msg_lower or status_code == 2:
            return {
                "status": "over_constrained",
                "objective": None,
                "selected_move_ids": [],
                "n_selected": 0,
                "n_nodes": n,
                "n_resource_constraints": n_constraints,
                "runtime_s": elapsed,
                "solver_message": msg or "Infeasible — resource constraints cannot be satisfied.",
            }
        if "time" in msg_lower or "limit" in msg_lower or status_code == 1:
            return {
                "status": "timeout",
                "objective": None,
                "selected_move_ids": [],
                "n_selected": 0,
                "n_nodes": n,
                "n_resource_constraints": n_constraints,
                "runtime_s": elapsed,
                "solver_message": msg or "Solver timed out.",
            }
        return {
            "status": "error",
            "objective": None,
            "selected_move_ids": [],
            "n_selected": 0,
            "n_nodes": n,
            "n_resource_constraints": n_constraints,
            "runtime_s": elapsed,
            "solver_message": msg,
        }

    # Extract solution
    x = np.round(result.x).astype(int)
    selected_indices = [i for i, val in enumerate(x) if val == 1]
    selected_moves = [move_ids[i] for i in selected_indices]
    objective = float(np.dot(node_weights, x))

    status = "optimal" if result.success else "feasible"

    return {
        "status": status,
        "objective": objective,
        "selected_move_ids": selected_moves,
        "n_selected": len(selected_moves),
        "n_nodes": n,
        "n_resource_constraints": n_constraints,
        "runtime_s": elapsed,
        "solver_message": msg,
    }
