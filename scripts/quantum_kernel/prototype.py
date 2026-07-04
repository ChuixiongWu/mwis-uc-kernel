#!/usr/bin/env python3
"""First-pass A/C quantum-kernel prototype.

This intentionally stops before hardware submission and before partial-MILP
repair.  It selects a compact King-graph MWIS kernel, solves it exactly, and
writes a JSON summary that can later be fed into repair experiments.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
for path in (ROOT, OUR_WORK, OUR_WORK / "mwis"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.mwis.graph_build import (  # noqa: E402
    BREAKEVEN_PRICE,
    load_prices,
    node_weight_per_module,
    select_representative_days,
)
from scripts.mwis.reformulation import (  # noqa: E402
    RB_DEFAULT,
    build_king_graph,
    solve_exact,
    solve_greedy,
    treewidth_ub,
    verify_embedding,
)


@dataclass(frozen=True)
class KernelSelection:
    selector: str
    reason: str
    start_hour: int
    t_window: int
    hours: list[int]
    score: float
    diagnostics: dict[str, Any]


def _margins(prices: np.ndarray) -> np.ndarray:
    return np.array([float(node_weight_per_module(float(price))) for price in prices])


def select_price_window(prices: np.ndarray, t_window: int) -> KernelSelection:
    """C selector: choose a King-compatible active window from price margins."""

    if t_window <= 0 or t_window > len(prices):
        raise ValueError("t_window must be between 1 and len(prices)")

    margins = _margins(prices)
    best: tuple[float, float, float, int] | None = None
    for start in range(len(prices) - t_window + 1):
        window = margins[start : start + t_window]
        signs = np.sign(window)
        sign_changes = sum(int(signs[idx] != signs[idx + 1]) for idx in range(t_window - 1))
        near_breakeven = float(np.sum(1.0 / (1.0 + np.abs(window))))
        positive_mass = float(np.sum(np.clip(window, 0.0, None)))
        score = sign_changes * 1000.0 + near_breakeven * 100.0 + positive_mass
        candidate = (score, float(sign_changes), positive_mass, -start)
        if best is None or candidate > best:
            best = candidate

    assert best is not None
    start_hour = -best[3]
    return KernelSelection(
        selector="price",
        reason="price_breakeven_window",
        start_hour=start_hour,
        t_window=t_window,
        hours=list(range(start_hour, start_hour + t_window)),
        score=float(best[0]),
        diagnostics={
            "breakeven_price_gbp_per_mwh": float(BREAKEVEN_PRICE),
            "window_margins": margins[start_hour : start_hour + t_window].round(6).tolist(),
            "window_prices": prices[start_hour : start_hour + t_window].round(6).tolist(),
            "sign_changes": int(best[1]),
            "positive_margin_mass": float(best[2]),
        },
    )


def select_lp_fractional_window(prices: np.ndarray, n_mod: int, t_window: int) -> KernelSelection:
    """A selector proxy: LP-relax the King MWIS and pick fractional/ambiguous hours.

    This is not yet the full UC LP-relaxation selector.  It is the smallest useful
    A-style proxy: relax the candidate King MWIS kernel, score hours by fractional
    mass, and fall back to the price selector if the relaxation is integral.
    """

    if t_window <= 0 or t_window > len(prices):
        raise ValueError("t_window must be between 1 and len(prices)")

    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csr_matrix
    except Exception:
        return select_price_window(prices, t_window)

    full_graph, _, _ = build_king_graph(prices, N_mod=n_mod, T=len(prices), R_b=RB_DEFAULT)
    nodes = list(full_graph.nodes())
    node_idx = {node: idx for idx, node in enumerate(nodes)}
    weights = np.array([float(full_graph.nodes[node].get("weight", 0.0)) for node in nodes])
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for row, (u, v) in enumerate(full_graph.edges()):
        rows.extend([row, row])
        cols.extend([node_idx[u], node_idx[v]])
        data.extend([1.0, 1.0])
    constraints = LinearConstraint(csr_matrix((data, (rows, cols)), shape=(len(full_graph.edges()), len(nodes))), ub=np.ones(len(full_graph.edges())))
    result = milp(-weights, constraints=constraints, bounds=Bounds(np.zeros(len(nodes)), np.ones(len(nodes))), options={"time_limit": 30.0})

    if not result.success or result.x is None:
        return select_price_window(prices, t_window)

    x = np.asarray(result.x, dtype=float)
    hour_score = np.zeros(len(prices), dtype=float)
    for node, value in zip(nodes, x):
        hour = int(full_graph.nodes[node]["hour"])
        hour_score[hour] += min(value, 1.0 - value)

    if float(hour_score.max()) <= 1e-8:
        fallback = select_price_window(prices, t_window)
        return KernelSelection(
            selector="lp_fractional",
            reason="price_fallback",
            start_hour=fallback.start_hour,
            t_window=t_window,
            hours=fallback.hours,
            score=fallback.score,
            diagnostics={**fallback.diagnostics, "lp_fractional_mass_by_hour": hour_score.round(6).tolist()},
        )

    best: tuple[float, int] | None = None
    for start in range(len(prices) - t_window + 1):
        score = float(np.sum(hour_score[start : start + t_window]))
        candidate = (score, -start)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    start_hour = -best[1]
    return KernelSelection(
        selector="lp_fractional",
        reason="lp_fractional",
        start_hour=start_hour,
        t_window=t_window,
        hours=list(range(start_hour, start_hour + t_window)),
        score=float(best[0]),
        diagnostics={"lp_fractional_mass_by_hour": hour_score.round(6).tolist()},
    )


def build_kernel_summary(
    prices: np.ndarray,
    selector: str,
    n_mod: int,
    t_window: int,
) -> dict[str, Any]:
    if selector == "price":
        selection = select_price_window(prices, t_window)
    elif selector in {"lp", "lp_fractional"}:
        selection = select_lp_fractional_window(prices, n_mod=n_mod, t_window=t_window)
    else:
        raise ValueError(f"unknown selector: {selector}")

    window_prices = prices[selection.start_hour : selection.start_hour + t_window]
    graph, positions_um, info = build_king_graph(window_prices, N_mod=n_mod, T=t_window, R_b=RB_DEFAULT)
    if graph is None or positions_um is None:
        raise RuntimeError(f"King graph build failed: {info}")

    exact = solve_exact(graph)
    exact_payload = {
        "success": exact.get("value") is not None,
        "optimal_value": exact.get("value"),
        "n_selected": exact.get("n_sel"),
        "selected_nodes": exact.get("selected"),
        "runtime_s": exact.get("time_s"),
    }
    greedy = solve_greedy(graph)
    embedding = verify_embedding(graph, positions_um, RB_DEFAULT)

    return {
        "selection": asdict(selection),
        "kernel": {
            **info,
            "n_atoms": graph.number_of_nodes(),
            "n_edges": graph.number_of_edges(),
            "treewidth_upper_bound": int(treewidth_ub(graph)),
        },
        "embedding": embedding,
        "exact": exact_payload,
        "greedy": {
            "value": greedy.get("value"),
            "n_selected": greedy.get("n_sel"),
            "selected_nodes": greedy.get("selected"),
        },
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _resolve_day(day_arg: str) -> str:
    reps = select_representative_days()
    if day_arg in {"low", "mid", "high"}:
        return reps[day_arg]
    return day_arg


def main() -> int:
    parser = argparse.ArgumentParser(description="Prototype A/C quantum-kernel selector.")
    parser.add_argument("--day", default="mid", help="low/mid/high or YYYY-MM-DD")
    parser.add_argument("--selector", choices=["price", "lp", "lp_fractional"], default="price")
    parser.add_argument("--n-mod", type=int, default=8)
    parser.add_argument("--t-window", type=int, default=7)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    day = _resolve_day(args.day)
    prices = load_prices(day)
    payload = build_kernel_summary(prices, selector=args.selector, n_mod=args.n_mod, t_window=args.t_window)
    payload["day"] = day

    if args.output:
        output = Path(args.output)
    else:
        output = THIS_DIR / "results" / f"kernel_{day}_{args.selector}_{args.n_mod}x{args.t_window}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    print(f"wrote {output}")
    print(json.dumps({"day": day, "selection": payload["selection"], "kernel": payload["kernel"], "exact": payload["exact"]}, indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
