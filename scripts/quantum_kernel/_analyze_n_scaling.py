#!/usr/bin/env python3
"""Full Table-1-style analysis of the N=75/100/125/144 hardware sweep.

`_run_n_scaling_sweep.py` already saved each N's post-processed objective to
`scripts/results/n_scaling_hw/n{N}.json`, but not the raw (pre-post-processing)
objective, nor an exact-MWIS/greedy comparison -- both needed to report this
sweep with the same rigor as the 15-day rolling campaign's Table 1. Since each
AWS task is already COMPLETED, re-fetching its result via
`AwsQuantumTask(arn).result()` costs zero additional money (same technique as
`_recover_9days_results.py`). N=50 on this same day (2026-04-09) is not
re-fetched: it is already fully characterised in Table 1 of the paper
(AHS-post ratio 0.915, exact MWIS £6,972.90, greedy £6,972.90, valid rate
0.720) and is reused here as-is for the anchor point of the scaling curve.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import networkx as nx

from scripts.quantum_kernel.effective_kernel import (
    load_prices_for_day,
    build_reference_sample,
    solve_exact_mwis_graph,
)
from scripts.mwis.classical_baselines import solve_greedy_mwis
from scripts.geometric_kernel.geometric_moves import build_geometric_move_graph
from scripts.quantum_kernel.ahs_king_layout import derive_king_layout
from scripts.quantum_kernel.ahs_mwis_solver import _extract_moves_from_graph, _decode_shots

DAY = "2026-04-09"
TARGET_ON_HOURS = 114
N_VALUES = [75, 100, 125, 144]
HW_DIR = ROOT / "scripts" / "results" / "n_scaling_hw"
OUTPUT = ROOT / "scripts" / "results" / "n_scaling_analysis.json"

# Already established in paper Table 1 (2026-04-09, N=50) -- reused as the
# anchor point, not re-fetched.
N50_ANCHOR = {
    "n_requested": 50,
    "n_atoms_actual": 50,
    "ahs_raw_objective": 5975.70,
    "ahs_post_objective": 6378.15,
    "ahs_post_ratio": 0.915,
    "exact_mwis_objective": 6972.90,
    "greedy_objective": 6972.90,
    "valid_rate": 0.720,
    "broken_edge_count": 0,
    "x_max": 35.0,
    "source": "paper Table 1 / rolling_15day_v2_postprocess_fix.json, reused (same day, no re-fetch needed)",
}


def analyze_n(n: int) -> dict:
    from braket.aws import AwsQuantumTask

    hw_path = HW_DIR / f"n{n}.json"
    hw_record = json.loads(hw_path.read_text())
    arn = hw_record["arn"]

    prices = load_prices_for_day(DAY)
    reference = build_reference_sample("chronological_fill", prices, target_on_hours=TARGET_ON_HOURS)
    gm = build_geometric_move_graph(reference=reference, prices=prices, top_k=n)

    moves, node_ids, weights_by_layout_id, node_to_layout, layout_to_nodes = _extract_moves_from_graph(gm)
    layout = derive_king_layout(moves)
    broken_edges = layout["broken_edges"]
    pos_ids = list(layout["coords"].keys())

    id_to_cell = {}
    for mid in pos_ids:
        parts = mid.split("_")
        id_to_cell[mid] = (int(parts[-2][1:]), int(parts[-1][1:]))
    all_edges = set()
    for i in range(len(pos_ids)):
        idi = pos_ids[i]
        mi, hi = id_to_cell[idi]
        for j in range(i + 1, len(pos_ids)):
            idj = pos_ids[j]
            mj, hj = id_to_cell[idj]
            if max(abs(mi - mj), abs(hi - hj)) <= 1:
                all_edges.add((idi, idj))

    # Zero additional cost: task is already COMPLETED.
    task = AwsQuantumTask(arn)
    braket_result = task.result()
    counts = Counter(dict(braket_result.get_counts()))
    total_shots = sum(counts.values())

    decoded = _decode_shots(
        counts, pos_ids, broken_edges, weights_by_layout_id,
        all_edges=all_edges, candidate_nodes=set(pos_ids),
    )

    raw_selected_nodes = set()
    for mid in decoded["raw_selected"]:
        if mid in layout_to_nodes:
            raw_selected_nodes.update(layout_to_nodes[mid])
        else:
            raw_selected_nodes.add(mid)
    post_selected_nodes = sorted({
        nd for mid in decoded["post_selected"] if mid in layout_to_nodes
        for nd in layout_to_nodes[mid]
    })

    raw_objective = sum(float(gm.node_weights.get(nd, 0.0)) for nd in raw_selected_nodes)
    post_objective = sum(float(gm.node_weights.get(nd, 0.0)) for nd in post_selected_nodes)

    G_exact = nx.Graph()
    for move_id in gm.nodes:
        G_exact.add_node(move_id, weight=gm.node_weights[move_id])
    for u, v in gm.edges:
        G_exact.add_edge(u, v)

    exact = solve_exact_mwis_graph(G_exact, time_limit_s=30.0)
    greedy = solve_greedy_mwis(G_exact)

    exact_obj = exact["objective"]
    raw_ratio = raw_objective / exact_obj if exact_obj > 0 else 0.0
    post_ratio = post_objective / exact_obj if exact_obj > 0 else 0.0

    return {
        "n_requested": n,
        "n_atoms_actual": len(gm.nodes),
        "date": DAY,
        "arn": arn,
        "total_shots": total_shots,
        "n_valid_shots": decoded["n_valid_shots"],
        "n_atom_loss": decoded["n_atom_loss"],
        "valid_rate": decoded["n_valid_shots"] / total_shots if total_shots else None,
        "ahs_raw_objective": round(raw_objective, 2),
        "ahs_post_objective": round(post_objective, 2),
        "ahs_post_objective_from_solver_record": hw_record.get("objective"),
        "ahs_raw_ratio": round(raw_ratio, 4),
        "ahs_post_ratio": round(post_ratio, 4),
        "exact_mwis_objective": round(exact_obj, 2),
        "exact_mwis_n_selected": exact["n_selected"],
        "greedy_objective": round(greedy["value"], 2),
        "greedy_n_selected": greedy["n_selected"],
        "broken_edge_count": layout["broken_edge_count"],
        "x_max": layout["x_max"],
        "y_max": layout["y_max"],
        "fov_ok": layout["fov_ok"],
        "total_edges": len(gm.edges),
    }


def main():
    results = {"n50_anchor": N50_ANCHOR, "by_n": {}}
    print(f"{'N':>5} {'atoms':>6} {'valid':>7} {'raw_obj':>10} {'post_obj':>10} {'exact':>10} {'greedy':>10} {'post_ratio':>10} {'broken':>7}")
    n50 = N50_ANCHOR
    print(f"{50:>5} {n50['n_atoms_actual']:>6} {n50['valid_rate']:>7.3f} {n50['ahs_raw_objective']:>10.2f} "
          f"{n50['ahs_post_objective']:>10.2f} {n50['exact_mwis_objective']:>10.2f} {n50['greedy_objective']:>10.2f} "
          f"{n50['ahs_post_ratio']:>10.3f} {n50['broken_edge_count']:>7}  (anchor, reused)")

    for n in N_VALUES:
        print(f"\n=== Analyzing N={n} ===")
        r = analyze_n(n)
        results["by_n"][str(n)] = r
        print(f"{n:>5} {r['n_atoms_actual']:>6} {r['valid_rate']:>7.3f} {r['ahs_raw_objective']:>10.2f} "
              f"{r['ahs_post_objective']:>10.2f} {r['exact_mwis_objective']:>10.2f} {r['greedy_objective']:>10.2f} "
              f"{r['ahs_post_ratio']:>10.3f} {r['broken_edge_count']:>7}")
        # Sanity check against the already-saved solver record.
        delta = abs(r["ahs_post_objective"] - (r["ahs_post_objective_from_solver_record"] or 0))
        if delta > 0.01:
            print(f"  WARNING: recomputed post objective {r['ahs_post_objective']} != "
                  f"solver-record objective {r['ahs_post_objective_from_solver_record']} (delta={delta})")
        else:
            print(f"  Sanity check OK: recomputed post objective matches solver record exactly.")

    OUTPUT.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
