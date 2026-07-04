#!/usr/bin/env python3
"""Deterministic seeded random/control kernel generators for fair G3 comparison.

Provides:
  - :func:`generate_random_kernel` — seeded random King-graph kernel
  - :func:`select_cheapest_window` — cheapest-price consecutive window control

Usage::

    from scripts.quantum_kernel.selectors import generate_random_kernel

    spec = generate_random_kernel("mid", n_mod=6, t_window=7, seed=42)
    print(spec.to_json(indent=2))
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# path bootstrap (same pattern as prototype.py)
# ---------------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
for _p in (ROOT, OUR_WORK, OUR_WORK / "mwis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.mwis.graph_build import (  # noqa: E402
    load_prices,
    node_weight_per_module,
    select_representative_days,
)
from scripts.mwis.reformulation import (  # noqa: E402
    RB_DEFAULT,
    build_king_graph,
    solve_exact,
    treewidth_ub,
)
from scripts.quantum_kernel.contracts import KernelSpec  # noqa: E402

# Re-use the KernelSelection dataclass from prototype (no circular import)
from scripts.quantum_kernel.prototype import KernelSelection  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _resolve_day(day_arg: str) -> str:
    """Normalise ``'low'`` | ``'mid'`` | ``'high'`` to a YYYY-MM-DD string."""
    reps = select_representative_days()
    if day_arg in {"low", "mid", "high"}:
        return reps[day_arg]
    return day_arg


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def generate_random_kernel(
    day: str,
    n_mod: int,
    t_window: int,
    seed: int,
) -> KernelSpec:
    """Deterministic random kernel using seeded RNG.

    Picks a **random** ``start_hour`` within the valid range, builds the
    King graph for that window, solves exact MWIS, and returns a
    :class:`KernelSpec` populated with all fields.

    Parameters
    ----------
    day:
        Date string ``"YYYY-MM-DD"`` or short-hand ``"low"`` / ``"mid"`` /
        ``"high"``.
    n_mod:
        Number of modules (rows in the King grid).
    t_window:
        Time window length in hours (columns in the King grid).
    seed:
        RNG seed — guarantees identical outputs for the same seed.

    Returns
    -------
    KernelSpec
        A fully populated kernel specification.

    Raises
    ------
    ValueError
        If ``t_window`` exceeds the number of price observations (24).
    RuntimeError
        If the King graph cannot be built for the selected window.
    """
    rng = random.Random(seed)
    resolved_day = _resolve_day(day)
    prices = load_prices(resolved_day)

    max_start = len(prices) - t_window
    if max_start < 0:
        raise ValueError(
            f"t_window={t_window} exceeds available hours ({len(prices)})"
        )

    start_hour = rng.randint(0, max_start)
    hours = list(range(start_hour, start_hour + t_window))

    window_prices = prices[start_hour : start_hour + t_window]
    graph, positions_um, info = build_king_graph(
        window_prices, N_mod=n_mod, T=t_window, R_b=RB_DEFAULT,
    )
    if graph is None or positions_um is None:
        raise RuntimeError(f"King graph build failed: {info}")

    exact = solve_exact(graph)

    # --- build KernelSpec fields ---
    node_list = list(graph.nodes())
    node_index: dict[Any, int] = {nd: i for i, nd in enumerate(node_list)}

    nodes: list[tuple[int, int]] = []
    for nd in node_list:
        mod = graph.nodes[nd].get("module", 0)
        hr = graph.nodes[nd].get("hour", 0)
        nodes.append((mod, hr))

    king_graph_edges: list[tuple[int, int]] = [
        (node_index[u], node_index[v]) for u, v in graph.edges()
    ]

    weights: dict[str, float] = {
        str(nd): float(graph.nodes[nd].get("weight", 0.0))
        for nd in node_list
    }

    positions: dict[str, tuple[float, float]] = {
        str(nd): (float(positions_um[nd][0]), float(positions_um[nd][1]))
        for nd in node_list
        if nd in positions_um
    }

    tw = int(treewidth_ub(graph))
    score = float(exact.get("value", 0.0) if exact.get("value") is not None else 0.0)
    mapping_physical_compatible = n_mod <= 6

    window_margins = [round(float(node_weight_per_module(float(p))), 6) for p in window_prices]

    return KernelSpec(
        day=resolved_day,
        selector="random",
        n_mod=n_mod,
        t_window=t_window,
        start_hour=start_hour,
        hours=hours,
        score=score,
        nodes=nodes,
        king_graph_edges=king_graph_edges,
        weights=weights,
        positions=positions,
        tw_bound=tw,
        diagnostics={
            "seed": seed,
            "mapping_physical_compatible": mapping_physical_compatible,
            "exact_success": exact.get("value") is not None,
            "exact_optimal_value": exact.get("value"),
            "exact_n_selected": exact.get("n_sel"),
            "exact_runtime_s": exact.get("time_s"),
            "n_atoms": graph.number_of_nodes(),
            "n_edges": graph.number_of_edges(),
            "window_prices": window_prices.round(6).tolist(),
            "window_margins": window_margins,
        },
    )


def select_cheapest_window(prices: np.ndarray, t_window: int) -> KernelSelection:
    """Select the ``t_window`` consecutive hours with the lowest average price.

    This is a simple negative control: it picks the economically most
    attractive window with zero algorithmic sophistication.

    Parameters
    ----------
    prices:
        Array of 24 hourly day-ahead prices (GBP/MWh).
    t_window:
        Number of consecutive hours to select.

    Returns
    -------
    KernelSelection
        A selection dataclass describing the cheapest window.
    """
    if t_window <= 0 or t_window > len(prices):
        raise ValueError("t_window must be between 1 and len(prices)")

    best: tuple[float, int] | None = None  # (avg_price, -start_hour)
    for start in range(len(prices) - t_window + 1):
        avg = float(np.mean(prices[start: start + t_window]))
        cand = (avg, -start)
        if best is None or cand[0] < best[0]:
            best = cand

    assert best is not None
    start_hour = -best[1]
    avg_price = best[0]
    window_prices = prices[start_hour: start_hour + t_window]
    margins = [round(float(node_weight_per_module(float(p))), 6) for p in window_prices]

    return KernelSelection(
        selector="cheapest",
        reason="cheapest_window",
        start_hour=start_hour,
        t_window=t_window,
        hours=list(range(start_hour, start_hour + t_window)),
        score=-avg_price,  # negated so higher score ≙ cheaper
        diagnostics={
            "avg_price_gbp_per_mwh": round(avg_price, 4),
            "window_prices": window_prices.round(6).tolist(),
            "window_margins": margins,
        },
    )
