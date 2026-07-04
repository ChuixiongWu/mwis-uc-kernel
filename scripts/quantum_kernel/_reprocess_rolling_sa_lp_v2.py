#!/usr/bin/env python3
"""Reprocess 12-day rolling AHS results with FIXED post-processing (v2) — PARALLEL.

Uses the enhanced ``postprocess_ahs_sample()`` from ``ahs_broken_edge_post.py``
(negative-weight pruning + greedy maximality augmentation).

Parallelizes across days via ProcessPoolExecutor.  HiGHS solvers are capped to
2 threads per solve (via ``threads=2`` in their options dicts, set in the source
files ``effective_kernel.py`` and ``lp_repair.py``).  Belt-and-suspenders env
vars (OMP_NUM_THREADS etc.) are set before any scipy import.

Usage::

    python -u scripts/quantum_kernel/_reprocess_rolling_sa_lp_v2.py [--day 2026-04-09] [--workers N]

Without --day, processes all 12 completed days.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Belt-and-suspenders thread caps: set BEFORE any scipy/numpy import.
# The primary mechanism is ``threads=2`` in the HiGHS options dicts
# (effective_kernel.py and lp_repair.py).  These env vars are a second
# layer of defence in case HiGHS uses OpenMP internally.
LP_THREADS = 2
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = str(LP_THREADS)

import numpy as np

# Line-buffered stdout so log tail shows progress live
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.quantum_kernel.effective_kernel import (
    build_reference_sample,
    load_prices_for_day,
    solve_exact_mwis_graph,
    evaluate_sample_with_lp,
)
from scripts.quantum_kernel.ahs_king_layout import derive_king_layout
from scripts.quantum_kernel.ahs_broken_edge_post import postprocess_ahs_sample
from scripts.quantum_kernel.move_space_sa import MoveSpaceSA
from scripts.geometric_kernel.geometric_moves import build_geometric_move_graph

TARGET_ON_HOURS = 114
TOP_K = 50

SA_ITERS = 10000
SA_INITIAL_TEMP = 100.0
SA_COOLING_RATE = 0.999
SA_MIN_TEMP = 0.001
SA_RANDOM_SEED = 42

HW_RESULTS_DIR = ROOT / "scripts" / "results" / "rolling_hw_results"
DEFAULT_OUTPUT = ROOT / "scripts" / "results" / "rolling_15day_v2_postprocess_fix.json"

# All 15 days now have real hardware results: 2026-04-14/15/16 were
# resubmitted 2026-07-03 after the derive_king_layout() per-row
# x-compression fix and succeeded (previously the only 3 without data).
COMPLETED_DATES = [
    "2026-04-09", "2026-04-10", "2026-04-11", "2026-04-12", "2026-04-13",
    "2026-04-14", "2026-04-15", "2026-04-16", "2026-04-17", "2026-04-18",
    "2026-04-19", "2026-04-20", "2026-04-21", "2026-04-22", "2026-04-23",
]
FAILED_DATES: list[str] = []


@dataclass(frozen=True)
class _MoveWrapper:
    move_id: str


def _build_all_king_edges(moves):
    move_id_by_pos = {}
    for module, hour, weight in moves:
        move_id = f"{'off' if weight > 0 else 'on'}_m{module}_h{hour}"
        move_id_by_pos[(module, hour)] = move_id
    edges = set()
    positions = sorted(move_id_by_pos.keys())
    n = len(positions)
    for i in range(n):
        mi, hi = positions[i]
        idi = move_id_by_pos[(mi, hi)]
        for j in range(i + 1, n):
            mj, hj = positions[j]
            if max(abs(mi - mj), abs(hi - hj)) <= 1:
                idj = move_id_by_pos[(mj, hj)]
                edges.add((idi, idj) if idi < idj else (idj, idi))
    return edges


def _sa_warmstart_via_movespace(initial_selected, all_nodes, weights, conflict_edges):
    conflict_graph = {n: set() for n in all_nodes}
    for i, j in conflict_edges:
        conflict_graph.setdefault(i, set()).add(j)
        conflict_graph.setdefault(j, set()).add(i)

    excitations = [_MoveWrapper(move_id=n) for n in all_nodes]

    sa = MoveSpaceSA(
        excitations=excitations,
        weights=weights,
        conflict_graph=conflict_graph,
        initial_state=list(initial_selected) if initial_selected else None,
        initial_temp=SA_INITIAL_TEMP,
        cooling_rate=SA_COOLING_RATE,
        min_temp=SA_MIN_TEMP,
        steps_per_temp=1,
        max_iterations=SA_ITERS,
        random_seed=SA_RANDOM_SEED,
    )

    best_state, best_energy, _history = sa.run()
    best_set = set(best_state)
    best_weight_sum = sum(weights.get(mid, 0.0) for mid in best_set)
    return best_set, best_weight_sum


def _apply_off_moves_to_reference(ref_sample, selected_off_ids):
    candidate = dict(ref_sample)
    for mid in selected_off_ids:
        if mid.startswith("off_m"):
            rest = mid[4:]
            parts = rest.split("_h")
            if len(parts) == 2:
                try:
                    module = int(parts[0][1:])
                    hour = int(parts[1])
                    key = f"u_EL_{module}_{hour}"
                    if key in candidate:
                        candidate[key] = 0
                except (ValueError, IndexError):
                    pass
    return candidate


def _lp_repair_sample(day, candidate):
    lp_result = evaluate_sample_with_lp(day, candidate)
    lp_status = lp_result.get("lp_status", "unknown")
    lp_summary = lp_result.get("lp_summary", {})
    lp_margin = float(lp_summary.get("dispatch_gross_margin_gbp", 0.0) or 0.0)
    return {
        "lp_status": lp_status,
        "lp_margin": lp_margin,
        "lp_summary": lp_summary,
        "wall_time_s": lp_result.get("wall_time_s", 0.0),
    }


def process_day(date_str):
    started = time.perf_counter()
    print(f"\n{'='*60}", flush=True)
    print(f"Processing: {date_str}", flush=True)
    print(f"{'='*60}", flush=True)

    hw_path = HW_RESULTS_DIR / f"{date_str}.json"
    if not hw_path.exists():
        return {"date": date_str, "status": "ERROR", "error": f"No HW data: {hw_path}"}

    with open(hw_path) as f:
        raw = json.load(f)

    counts = Counter(raw.get("counts", {}))
    n_shots = sum(counts.values())
    print(f"  Loaded {n_shots} shots, {len(counts)} unique bitstrings", flush=True)

    prices = load_prices_for_day(date_str)
    reference = build_reference_sample("chronological_fill", prices, target_on_hours=TARGET_ON_HOURS)
    gm = build_geometric_move_graph(reference=reference, prices=prices, top_k=TOP_K)
    n_nodes = len(gm.nodes)
    n_edges = len(gm.edges)
    weights_vals = list(gm.node_weights.values())
    print(f"  Graph: {n_nodes} nodes, {n_edges} edges, "
          f"weight range [{min(weights_vals):.1f}, {max(weights_vals):.1f}]", flush=True)

    moves = []
    for move_id in gm.nodes:
        module, hour = gm.move_to_cell[move_id]
        weight = gm.node_weights[move_id]
        moves.append((module, hour, weight))

    layout = derive_king_layout(moves)
    coords = layout["coords"]
    broken_edges = layout["broken_edges"]
    pos_ids = list(coords.keys())
    print(f"  Layout: {layout['n_atoms']} atoms, {layout['broken_edge_count']} broken edges", flush=True)

    weights_by_layout_id = {}
    for move_id in gm.nodes:
        module, hour = gm.move_to_cell[move_id]
        weight = gm.node_weights[move_id]
        layout_id = f"{'off' if weight > 0 else 'on'}_m{module}_h{hour}"
        weights_by_layout_id[layout_id] = weight

    n = len(pos_ids)
    valid_counts = Counter()
    n_atom_loss = 0

    for bitstring, count in counts.items():
        raw_set = set()
        has_loss = False
        for i, ch in enumerate(bitstring):
            if ch == "e":
                has_loss = True
                break
            if ch == "r" and i < n:
                raw_set.add(pos_ids[i])
        if has_loss:
            n_atom_loss += count
            continue
        valid_counts[frozenset(raw_set)] += count

    n_valid_shots = sum(valid_counts.values())
    valid_rate = n_valid_shots / n_shots if n_shots > 0 else 0.0
    print(f"  Valid shots: {n_valid_shots}/{n_shots} ({valid_rate:.1%}), atom_loss={n_atom_loss}", flush=True)

    if not valid_counts:
        ahs_raw_objective = 0.0
        ahs_raw_n_selected = 0
        ahs_post_objective = 0.0
        ahs_post_n_selected = 0
        ahs_post_selected_set = set()
        print(f"  WARNING: No valid shots", flush=True)
    else:
        best_raw_frozenset, best_count = valid_counts.most_common(1)[0]
        best_raw = set(best_raw_frozenset)
        print(f"  Best shot frequency: {best_count}/{n_valid_shots}", flush=True)

        ahs_raw_n_selected = len(best_raw)
        ahs_raw_objective = sum(weights_by_layout_id.get(mid, 0.0) for mid in best_raw)

        all_king_edges = _build_all_king_edges(moves)
        all_layout_nodes = set(weights_by_layout_id.keys())

        ahs_post_selected_set = postprocess_ahs_sample(
            selected_ids=best_raw,
            broken_edges=broken_edges,
            all_edges=all_king_edges,
            weights=weights_by_layout_id,
            candidate_nodes=all_layout_nodes,
        )
        ahs_post_n_selected = len(ahs_post_selected_set)
        ahs_post_objective = sum(weights_by_layout_id.get(mid, 0.0) for mid in ahs_post_selected_set)
        print(f"  Post-processed (v2 enhanced): {ahs_post_n_selected} selected", flush=True)

    import networkx as nx
    G_exact = nx.Graph()
    for move_id in gm.nodes:
        G_exact.add_node(move_id, weight=gm.node_weights[move_id])
    for u, v in gm.edges:
        G_exact.add_edge(u, v)

    exact = solve_exact_mwis_graph(G_exact, time_limit_s=30.0)
    exact_objective = exact["objective"]
    exact_n_selected = exact["n_selected"]
    exact_selected = set(exact["selected_moves"])
    print(f"  Exact MWIS: objective={exact_objective:.1f}, n_selected={exact_n_selected}", flush=True)

    ahs_raw_ratio = ahs_raw_objective / exact_objective if exact_objective > 0 else 0.0
    ahs_post_ratio = ahs_post_objective / exact_objective if exact_objective > 0 else 0.0
    print(f"  AHS raw: obj={ahs_raw_objective:.1f}, ratio={ahs_raw_ratio:.3f}", flush=True)
    print(f"  AHS post (v2): obj={ahs_post_objective:.1f}, ratio={ahs_post_ratio:.3f}", flush=True)

    all_node_ids = list(gm.nodes)
    conflict_edges_for_sa = set()
    for u, v in gm.edges:
        if u < v:
            conflict_edges_for_sa.add((u, v))
        else:
            conflict_edges_for_sa.add((v, u))

    layout_to_graph = {}
    for move_id in gm.nodes:
        module, hour = gm.move_to_cell[move_id]
        weight = gm.node_weights[move_id]
        layout_id = f"{'off' if weight > 0 else 'on'}_m{module}_h{hour}"
        layout_to_graph[layout_id] = move_id

    ahs_graph_selected = set()
    for lid in (ahs_post_selected_set if ahs_post_selected_set else set()):
        gid = layout_to_graph.get(lid)
        if gid:
            ahs_graph_selected.add(gid)

    graph_weights = dict(gm.node_weights)

    print(f"\n  --- SA warm-start (MoveSpaceSA) ---", flush=True)
    sa_selected, sa_best_energy = _sa_warmstart_via_movespace(
        initial_selected=ahs_graph_selected,
        all_nodes=all_node_ids,
        weights=graph_weights,
        conflict_edges=conflict_edges_for_sa,
    )
    sa_n_selected = len(sa_selected)
    sa_ratio = sa_best_energy / exact_objective if exact_objective > 0 else 0.0
    print(f"  SA warm-start: {sa_n_selected} selected, "
          f"energy={sa_best_energy:.1f}, ratio={sa_ratio:.3f} "
          f"(AHS v2 was {ahs_post_ratio:.3f})", flush=True)

    print(f"\n  --- LP Dispatch Margins ---", flush=True)

    ahs_candidate = _apply_off_moves_to_reference(reference, ahs_graph_selected)
    ahs_lp = _lp_repair_sample(date_str, ahs_candidate)
    ahs_lp_status = ahs_lp["lp_status"]
    ahs_lp_margin = ahs_lp["lp_margin"]
    print(f"  AHS-post LP:     status={ahs_lp_status}, margin=£{ahs_lp_margin:.2f}", flush=True)

    sa_candidate = _apply_off_moves_to_reference(reference, sa_selected)
    sa_lp = _lp_repair_sample(date_str, sa_candidate)
    sa_lp_status = sa_lp["lp_status"]
    sa_lp_margin = sa_lp["lp_margin"]
    print(f"  SA-refined LP:   status={sa_lp_status}, margin=£{sa_lp_margin:.2f}", flush=True)

    exact_candidate = _apply_off_moves_to_reference(reference, exact_selected)
    exact_lp = _lp_repair_sample(date_str, exact_candidate)
    exact_lp_status = exact_lp["lp_status"]
    exact_lp_margin = exact_lp["lp_margin"]
    print(f"  Exact MWIS LP:   status={exact_lp_status}, margin=£{exact_lp_margin:.2f}", flush=True)

    ref_lp = _lp_repair_sample(date_str, reference)
    ref_lp_status = ref_lp["lp_status"]
    ref_lp_margin = ref_lp["lp_margin"]
    print(f"  Reference LP:    status={ref_lp_status}, margin=£{ref_lp_margin:.2f}", flush=True)

    margin_ratio = sa_lp_margin / exact_lp_margin if exact_lp_margin != 0 else 0.0
    print(f"  Margin ratio (SA/exact): {margin_ratio:.4f}", flush=True)

    elapsed = time.perf_counter() - started
    print(f"  Runtime: {elapsed:.1f}s", flush=True)

    return {
        "date": date_str,
        "status": "OK",
        "runtime_s": round(elapsed, 1),
        "post_processing": "v2_enhanced",
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "weight_min": float(min(weights_vals)),
        "weight_max": float(max(weights_vals)),
        "weight_mean": float(np.mean(weights_vals)),
        "exact_mwis_objective": exact_objective,
        "exact_mwis_n_selected": exact_n_selected,
        "exact_mwis_status": exact["status"],
        "ahs_raw_objective": ahs_raw_objective,
        "ahs_raw_ratio": round(ahs_raw_ratio, 6),
        "ahs_raw_n_selected": ahs_raw_n_selected,
        "ahs_post_objective": ahs_post_objective,
        "ahs_post_ratio": round(ahs_post_ratio, 6),
        "ahs_post_n_selected": ahs_post_n_selected,
        "ahs_valid_rate": round(valid_rate, 4),
        "ahs_atom_loss": n_atom_loss,
        "ahs_n_valid_shots": n_valid_shots,
        "ahs_total_shots": n_shots,
        "sa_best_energy": sa_best_energy,
        "sa_n_selected": sa_n_selected,
        "sa_ratio": round(sa_ratio, 6),
        "sa_params": {
            "iters": SA_ITERS,
            "initial_temp": SA_INITIAL_TEMP,
            "cooling_rate": SA_COOLING_RATE,
            "min_temp": SA_MIN_TEMP,
            "seed": SA_RANDOM_SEED,
            "engine": "MoveSpaceSA",
        },
        "ahs_lp_margin": round(ahs_lp_margin, 2),
        "ahs_lp_status": ahs_lp_status,
        "sa_lp_margin": round(sa_lp_margin, 2),
        "sa_lp_status": sa_lp_status,
        "exact_lp_margin": round(exact_lp_margin, 2),
        "exact_lp_status": exact_lp_status,
        "ref_lp_margin": round(ref_lp_margin, 2),
        "ref_lp_status": ref_lp_status,
        "margin_ratio_sa_vs_exact": round(margin_ratio, 6),
        "n_broken_edges": layout["broken_edge_count"],
        "layout_fov_ok": layout["fov_ok"],
    }


def main():
    import argparse
    import statistics as stats

    parser = argparse.ArgumentParser(description="Reprocess rolling AHS results v2 (parallel)")
    parser.add_argument("--day", type=str, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    if args.day:
        dates = [args.day]
    else:
        dates = list(COMPLETED_DATES)

    print(f"Processing {len(dates)} days with {args.workers} workers, "
          f"HiGHS threads={LP_THREADS}", flush=True)

    per_day = []
    errors = []

    if args.workers == 1 or len(dates) == 1:
        for date_str in dates:
            try:
                result = process_day(date_str)
                per_day.append(result)
                if result["status"] == "ERROR":
                    errors.append(date_str)
            except Exception as exc:
                print(f"[{date_str}] ERROR: {exc}", flush=True)
                traceback.print_exc()
                per_day.append({"date": date_str, "status": "ERROR", "error": str(exc)})
                errors.append(date_str)
    else:
        t_parallel_start = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            future_to_date = {executor.submit(process_day, d): d for d in dates}
            for future in as_completed(future_to_date):
                date_str = future_to_date[future]
                try:
                    result = future.result()
                    per_day.append(result)
                    if result["status"] == "ERROR":
                        errors.append(date_str)
                    else:
                        print(f"  [{date_str}] done in {result.get('runtime_s', '?')}s", flush=True)
                except Exception as exc:
                    print(f"[{date_str}] EXCEPTION: {exc}", flush=True)
                    traceback.print_exc()
                    per_day.append({"date": date_str, "status": "ERROR", "error": str(exc)})
                    errors.append(date_str)
        t_parallel_elapsed = time.perf_counter() - t_parallel_start
        print(f"\nParallel wall-clock: {t_parallel_elapsed:.1f}s "
              f"({t_parallel_elapsed/60:.1f} min)", flush=True)

    per_day.sort(key=lambda d: d["date"])

    ok_days = [d for d in per_day if d.get("status") == "OK"]
    n_ok = len(ok_days)
    n_err = len(errors)

    if n_ok > 0:
        ahs_post_ratios = [d["ahs_post_ratio"] for d in ok_days]
        sa_ratios = [d["sa_ratio"] for d in ok_days]
        ahs_lp_margins = [d["ahs_lp_margin"] for d in ok_days]
        sa_lp_margins = [d["sa_lp_margin"] for d in ok_days]
        exact_lp_margins = [d["exact_lp_margin"] for d in ok_days]
        ref_lp_margins = [d["ref_lp_margin"] for d in ok_days]

        aggregate = {
            "n_days": n_ok, "n_errors": n_err,
            "ahs_post_ratio_mean": stats.mean(ahs_post_ratios),
            "ahs_post_ratio_median": stats.median(ahs_post_ratios),
            "ahs_post_ratio_min": min(ahs_post_ratios),
            "ahs_post_ratio_max": max(ahs_post_ratios),
            "sa_ratio_mean": stats.mean(sa_ratios),
            "sa_ratio_median": stats.median(sa_ratios),
            "sa_ratio_min": min(sa_ratios), "sa_ratio_max": max(sa_ratios),
            "ahs_lp_margin_mean": round(stats.mean(ahs_lp_margins), 2),
            "ahs_lp_margin_median": round(stats.median(ahs_lp_margins), 2),
            "sa_lp_margin_mean": round(stats.mean(sa_lp_margins), 2),
            "sa_lp_margin_median": round(stats.median(sa_lp_margins), 2),
            "exact_lp_margin_mean": round(stats.mean(exact_lp_margins), 2),
            "exact_lp_margin_median": round(stats.median(exact_lp_margins), 2),
            "ref_lp_margin_mean": round(stats.mean(ref_lp_margins), 2),
            "ref_lp_margin_median": round(stats.median(ref_lp_margins), 2),
        }
    else:
        aggregate = {"n_days": 0, "n_errors": n_err, "error": "No OK days"}

    total_cpu_s = round(sum(d.get("runtime_s", 0) for d in per_day), 1)
    artifact = {
        "description": "15-day N=50 AHS rolling — v2 ENHANCED post-processing + SA + LP margins",
        "pipeline_version": "reprocess_rolling_sa_lp_v2_parallel",
        "post_processing_version": "v2_enhanced",
        "post_processing_phases": [
            "broken_edge_conflict_resolution", "full_king_is_enforcement",
            "negative_weight_pruning", "greedy_positive_augmentation",
        ],
        "performance": {
            "n_workers": args.workers,
            "hiGHS_threads_per_solve": LP_THREADS,
            "total_cpu_seconds": total_cpu_s,
        },
        "window": "2026-04-09 to 2026-04-23",
        "days_completed": n_ok, "days_failed_hardware": len(FAILED_DATES),
        "failed_hardware_dates": FAILED_DATES, "days_with_errors": errors,
        "sa_params": {"iters": SA_ITERS, "initial_temp": SA_INITIAL_TEMP,
                      "cooling_rate": SA_COOLING_RATE, "min_temp": SA_MIN_TEMP,
                      "seed": SA_RANDOM_SEED, "engine": "MoveSpaceSA"},
        "graph_params": {"reference_policy": "chronological_fill",
                         "target_on_hours": TARGET_ON_HOURS, "top_k": TOP_K},
        "per_day": per_day, "aggregate": aggregate,
        "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nOutput: {output_path}  ({n_ok} OK, {n_err} errors)", flush=True)

    if n_ok > 0:
        a = aggregate
        print(f"AHS-post ratio: mean={a['ahs_post_ratio_mean']:.4f} median={a['ahs_post_ratio_median']:.4f}", flush=True)
        print(f"SA ratio:       mean={a['sa_ratio_mean']:.4f} median={a['sa_ratio_median']:.4f}", flush=True)
        print(f"AHS LP: mean=£{a['ahs_lp_margin_mean']:.2f}  SA LP: mean=£{a['sa_lp_margin_mean']:.2f}", flush=True)

    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())