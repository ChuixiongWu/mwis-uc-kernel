#!/usr/bin/env python3
"""Named solver adapter that consumes KernelSpec and produces SampleSet.

This module provides a canonical ``solve_exact_mwis`` function — a formal
stand-alone adapter that wraps the exact MWIS ILP solver as a component
consumable by the harness registry.  It includes independent-set validity
validation and exposes a public :func:`is_valid_independent_set` helper.

Usage
-----
    from scripts.quantum_kernel.solvers import solve_exact_mwis

    # Accepts a KernelSpec dataclass or a dict
    sample_set = solve_exact_mwis(kernel_spec)

    # The result is a SampleSet dataclass; call .to_dict() for serialization
    print(sample_set.to_json(indent=2))
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import networkx as nx

THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
for path in (ROOT, OUR_WORK, OUR_WORK / "mwis"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.mwis.reformulation import solve_exact  # noqa: E402
from scripts.quantum_kernel.contracts import KernelSpec, SampleSet  # noqa: E402


# ── helpers ──────────────────────────────────────────────────────────────────


def _reconstruct_graph(spec: KernelSpec) -> nx.Graph:
    """Rebuild a NetworkX graph from a KernelSpec's serialised data.

    Node labels are ``"x_{module}_{hour}"`` (matching the convention in
    ``reformulation.build_king_graph``).  Edge indices reference positions
    in ``spec.nodes``.
    """
    G = nx.Graph()
    node_labels = [f"x_{m}_{h}" for m, h in spec.nodes]
    for label, (m, h) in zip(node_labels, spec.nodes):
        G.add_node(label, weight=spec.weights.get(label, 0.0), module=m, hour=h)
    for i, j in spec.king_graph_edges:
        G.add_edge(node_labels[i], node_labels[j])
    return G


# ── public validation ────────────────────────────────────────────────────────


def is_valid_independent_set(graph: nx.Graph, selected_nodes: list) -> bool:
    """Return ``True`` iff no edge exists between any two selected nodes.

    This is the fundamental feasibility check for a maximum-weight
    independent set: a set of vertices is *independent* if no two
    share an edge.  The check is O(k²) in the size of the selected set.
    """
    # Fast path: fewer than 2 nodes is always valid
    if len(selected_nodes) < 2:
        return True

    selected_set = set(selected_nodes)
    for u in selected_nodes:
        # Only check neighbours that are also in the selected set
        for v in graph.neighbors(u):
            if v in selected_set:
                # u and v are adjacent AND both selected → violation
                return False
    return True


# ── main adapter ─────────────────────────────────────────────────────────────


def solve_exact_mwis(kernel_spec: KernelSpec | dict[str, Any]) -> SampleSet:
    """Exact MWIS solver adapter.

    Parameters
    ----------
    kernel_spec :
        A :class:`KernelSpec` dataclass instance **or** a dict that can
        be deserialised via ``KernelSpec.from_dict()``.

    Returns
    -------
    SampleSet
        A :class:`SampleSet` with exactly one solution (the unique exact
        optimum), ``valid_rate=1.0``, ``best_ratio=1.0``, and wall-clock
        time.

    Raises
    ------
    ValueError
        If the solved solution fails the independent-set validity check.
    RuntimeError
        If the ILP solver did not return a successful status.
    """
    # 1. Normalise input ------------------------------------------------
    if isinstance(kernel_spec, dict):
        spec = KernelSpec.from_dict(kernel_spec)
    else:
        spec = kernel_spec

    # 2. Reconstruct graph ----------------------------------------------
    graph = _reconstruct_graph(spec)

    # 3. Solve exact MWIS via HiGHS ILP ---------------------------------
    t0 = time.perf_counter()
    result = solve_exact(graph)
    wall_time = time.perf_counter() - t0

    selected: list = result.get("selected", [])
    value: float | None = result.get("value")

    if value is None:
        raise RuntimeError(
            f"Exact MWIS solver did not return a solution. "
            f"Solver result: {result}"
        )

    objective = float(value)

    # 4. Validate independent set ----------------------------------------
    if not is_valid_independent_set(graph, selected):
        raise ValueError(
            f"Solved solution is NOT a valid independent set: "
            f"{len(selected)} nodes selected, but at least one edge "
            f"exists between selected nodes."
        )

    # 5. Build and return SampleSet -------------------------------------
    return SampleSet(
        solutions=[{"selected_nodes": selected, "objective": objective}],
        valid_rate=1.0,
        best_ratio=1.0,  # exact solver always finds the optimum
        shots=1,
        wall_time_s=wall_time,
    )
