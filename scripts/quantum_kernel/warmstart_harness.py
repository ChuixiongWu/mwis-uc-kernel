#!/usr/bin/env python3
"""Warm-start pipeline harness — single CLI entry point.

Pipeline:
  1. Resolve reference sample from name (chrono_114, cheapest_80, artifact path)
  2. Generate all 6 UC neighbourhood excitation types (total ~300-400 moves)
  3. Score all moves (LP delta by default, unified-field with --scoring unified)
  4. Diversity-prune to top-K (default 50)
  5. Build MWIS conflict graph → solve exact MWIS
  6. Build conflict graph for all K excitations
  7. Warm-start SA: MoveSpaceSA(initial_state=MWIS_ids)
  8. Cold-start SA: MoveSpaceSA(initial_state=None)
  9. Collect ConvergenceMetrics, compute speedup via compare_convergence()
  10. Write artifacts: MWIS result, SA comparison, full pipeline results

CLI:
    python warmstart_harness.py --reference chrono_114 --top-k 50 --sa-iters 10000
    python warmstart_harness.py --reference chrono_114 --scoring unified  # A/B comparison
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
PACKAGE = ROOT / "q100_green_h2_commitment_v1"
for _p in (ROOT, OUR_WORK, PACKAGE / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import networkx as nx

from scripts.quantum_kernel.effective_kernel import (
    N_EL,
    T_HOURS,
    build_reference_sample,
    load_prices_for_day,
    reference_summary,
    solve_exact_mwis_graph,
    greedy_move_solution,
)

try:
    from scripts.quantum_kernel.ahs_mwis_solver import solve_ahs_mwis
except ImportError:
    solve_ahs_mwis = None  # type: ignore[assignment]

try:
    from scripts.geometric_kernel.geometric_moves import build_geometric_move_graph
except ImportError:
    build_geometric_move_graph = None  # type: ignore[assignment]
from scripts.quantum_kernel.lp_scoring import score_moves_with_lp  # kept for reference, not used in fast path
from scripts.quantum_kernel.dispatch_step import restore_feasibility
from scripts.quantum_kernel.repair import DATA_Q192
from scripts.quantum_kernel.diversity_pruning import diversity_prune_excitations
from scripts.quantum_kernel.move_space_sa import (
    MoveSpaceSA,
    compare_convergence,
    build_conflict_graph_from_excitations,
)
from scripts.quantum_kernel.kernel_field_bridge import (
    _excitations_conflict,
    _extract_on_hours,
    _DEFAULT_TSP_LATE_HOURS,
    _build_metric_unified_field,
)
from scripts.quantum_kernel.uc_neighborhood_generators import (
    generate_cross_module_swap_moves,
    generate_dc_ls1_moves,
    generate_dc_ls2_moves,
    generate_k_exchange_moves,
    generate_delete_insert_moves,
    generate_clustered_integer_moves,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_DAY = "2026-04-09"
DEFAULT_TOP_K = 50
DEFAULT_SA_ITERS = 10000
DEFAULT_OUTPUT_BASE = THIS_DIR / "results"
DEFAULT_TARGET_ON_HOURS = 80
DEFAULT_CONTRACT_KG = 4500.0

TSP_LATE_HOURS: set[int] = set(_DEFAULT_TSP_LATE_HOURS)

# Default SA parameters (matching run_step_7)
DEFAULT_SA_PARAMS: dict[str, Any] = {
    "initial_temp": 1000.0,
    "cooling_rate": 0.995,
    "min_temp": 0.01,
    "steps_per_temp": 100,
    "random_seed": 42,
}

# ---------------------------------------------------------------------------
# Reference name resolution
# ---------------------------------------------------------------------------

_POLICY_PREFIXES: dict[str, str] = {
    "chrono": "chronological_fill",
    "cheapest": "cheapest_fill",
    "threshold": "price_threshold_fill",
}


def _resolve_reference_name(reference: str) -> tuple[str, int, str | None]:
    """Parse a reference name into (policy, target_on_hours, artifact_path).

    Supported names:
        - ``chrono_114``  → chronological_fill, 114 on-hours
        - ``cheapest_80`` → cheapest_fill, 80 on-hours
        - ``threshold_80`` → price_threshold_fill, 80 on-hours
        - A file path ending in .json → artifact mode with that path
        - ``artifact:path/to/file.json`` → artifact mode (explicit)
        - Plain number ``114`` → chronological_fill with 114 on-hours

    Returns (policy, target_on_hours, artifact_path_or_None).
    """
    # Explicit artifact prefix
    if reference.startswith("artifact:"):
        return ("artifact", DEFAULT_TARGET_ON_HOURS, reference[len("artifact:"):])

    # File path that exists
    candidate = Path(reference)
    if candidate.suffix == ".json" and candidate.exists():
        return ("artifact", DEFAULT_TARGET_ON_HOURS, str(candidate))

    # Named pattern: prefix_number
    for prefix, policy in _POLICY_PREFIXES.items():
        if reference.startswith(prefix + "_"):
            try:
                target = int(reference[len(prefix) + 1:])
                return (policy, target, None)
            except ValueError:
                pass

    # Bare number → chronological
    try:
        target = int(reference)
        return ("chronological_fill", target, None)
    except ValueError:
        pass

    # Fallback: treat as artifact path
    fallback = Path(reference)
    if fallback.exists():
        return ("artifact", DEFAULT_TARGET_ON_HOURS, str(fallback))

    raise ValueError(
        f"Cannot resolve reference name '{reference}'. "
        f"Use 'chrono_N', 'cheapest_N', 'threshold_N', 'artifact:path', or a file path."
    )


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _to_serializable(obj: Any) -> Any:
    """Recursively convert numpy types to native Python for JSON."""
    import numpy as np

    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(x) for x in obj]
    if isinstance(obj, set):
        return sorted(obj)
    return obj


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# MWIS graph builder (with _excitations_conflict + TSP edges)
# ---------------------------------------------------------------------------


def _build_mwis_graph(
    excitations: list,
    weights_map: dict[str, float],
    tsp_late_hours: set[int] | None = None,
) -> nx.Graph:
    """Build an MWIS conflict graph for a list of excitations.

    Nodes carry 'weight' and 'move' attributes.  Edges encode:
      - Base conflicts via ``_excitations_conflict()``
      - TSP edges for pairs sharing ON hours in *tsp_late_hours*
    """
    tsp_set = tsp_late_hours or TSP_LATE_HOURS
    n = len(excitations)
    G = nx.Graph()

    for exc in excitations:
        mid = str(exc.move_id)
        G.add_node(mid, weight=weights_map.get(mid, 0.0), move=exc)

    # Base conflicts
    for i in range(n):
        exc_i = excitations[i]
        mid_i = str(exc_i.move_id)
        for j in range(i + 1, n):
            exc_j = excitations[j]
            if _excitations_conflict(exc_i, exc_j):
                G.add_edge(mid_i, str(exc_j.move_id))

    # TSP edges
    tsp_edge_count = 0
    for i in range(n):
        on_i = _extract_on_hours(excitations[i]) & tsp_set
        if not on_i:
            continue
        mid_i = str(excitations[i].move_id)
        for j in range(i + 1, n):
            on_j = _extract_on_hours(excitations[j]) & tsp_set
            if not on_j:
                continue
            mid_j = str(excitations[j].move_id)
            if (on_i & on_j) and not G.has_edge(mid_i, mid_j):
                G.add_edge(mid_i, mid_j)
                tsp_edge_count += 1

    G.graph["tsp_edge_count"] = tsp_edge_count
    G.graph["moves_by_id"] = {str(e.move_id): e for e in excitations}
    return G


def _build_conflict_dict(
    excitations: list,
    tsp_late_hours: set[int] | None = None,
) -> dict[str, set[str]]:
    """Build conflict-adjacency dict for SA consumption.

    Combines ``_excitations_conflict`` + TSP edges (same as _build_mwis_graph).
    """
    tsp_set = tsp_late_hours or TSP_LATE_HOURS
    n = len(excitations)
    graph: dict[str, set[str]] = {
        str(exc.move_id): set() for exc in excitations
    }

    for i in range(n):
        exc_i = excitations[i]
        mid_i = str(exc_i.move_id)
        for j in range(i + 1, n):
            exc_j = excitations[j]
            mid_j = str(exc_j.move_id)
            if _excitations_conflict(exc_i, exc_j):
                graph[mid_i].add(mid_j)
                graph[mid_j].add(mid_i)

    for i in range(n):
        on_i = _extract_on_hours(excitations[i]) & tsp_set
        if not on_i:
            continue
        mid_i = str(excitations[i].move_id)
        for j in range(i + 1, n):
            on_j = _extract_on_hours(excitations[j]) & tsp_set
            if not on_j:
                continue
            mid_j = str(excitations[j].move_id)
            if on_i & on_j and mid_j not in graph[mid_i]:
                graph[mid_i].add(mid_j)
                graph[mid_j].add(mid_i)

    return graph


def _score_moves_via_lp_duals(
    moves: list,
    ref_sample: dict[str, int],
    day: str,
    *,
    lp_budget_tracker: dict[str, int] | None = None,
) -> dict[str, float]:
    from scripts.quantum_kernel.lp_sensitivity_capture import extract_duals
    from scripts.quantum_kernel.repair import lp_repair, setup_case_for_day
    from quantum_energy.io import load_case
    import shutil

    EL_POWER_MW = 5.0
    ETA_EL = 18.5  # kg/MWh
    H2_COEFF = ETA_EL * EL_POWER_MW  # 92.5 kg/h per module

    PRICES_DIR = PACKAGE / "april_quantum_handoff" / "prices"
    DATA_COMMON = PACKAGE / "data" / "common"
    STABLE = PACKAGE / "april_quantum_handoff" / "stable_proxy_daily"

    if lp_budget_tracker is not None:
        lp_budget_tracker["lp_solves"] = lp_budget_tracker.get("lp_solves", 0) + 1

    shutil.copy2(PRICES_DIR / f"prices_n2ex_{day}.csv", DATA_Q192 / "prices.csv")
    build_meta_path = STABLE / day / "build_meta.json"
    build_meta = json.loads(build_meta_path.read_text(encoding="utf-8"))
    soc = float(build_meta["initial_soc_mwh"])
    h2 = float(build_meta["initial_h2_kg"])
    (DATA_COMMON / "initial_state.csv").write_text(
        "parameter,value,unit\n"
        f"battery_soc_initial_mwh,{soc},MWh\n"
        f"battery_soc_terminal_mwh,{soc},MWh\n"
        f"h2_tank_initial_kg,{h2},kg\n"
        f"h2_tank_terminal_kg,{h2},kg\n",
        encoding="utf-8",
    )

    lp_raw = lp_repair(DATA_Q192, ref_sample, fix_terminal_state=False)
    lp_status = lp_raw.get("status", "unknown")

    if lp_status != "optimal":
        print(f"  [LP-dual] Reference LP status={lp_status} — falling back to zero weights", flush=True)
        return {}

    case_data = load_case(DATA_Q192)
    pi = case_data.pi

    dualfield = extract_duals(lp_raw, pi)
    if dualfield.c5 is None:
        print(f"  [LP-dual] Sensitivity unavailable — falling back to zero weights", flush=True)
        return {}

    c5 = dualfield.c5
    c7 = dualfield.c7

    weights: dict[str, float] = {}
    for move in moves:
        mid = str(move.move_id)
        score = 0.0
        for slot in getattr(move, "off_slots", ()):
            h = int(slot.hour)
            score -= EL_POWER_MW * float(c5[h]) + H2_COEFF * float(c7[h])
        for slot in getattr(move, "on_slots", ()):
            h = int(slot.hour)
            score += EL_POWER_MW * float(c5[h]) + H2_COEFF * float(c7[h])
        weights[mid] = float(score)

    n_pos = sum(1 for v in weights.values() if v > 0)
    n_neg = sum(1 for v in weights.values() if v < 0)
    n_zero = sum(1 for v in weights.values() if abs(v) < 1e-12)
    print(f"  [LP-dual] LP margin={lp_raw.get('objective_repaired', {}).get('dispatch_gross_margin_gbp', '?'):.2f} GBP, "
          f"c5=[{float(c5[0]):.2f},...,{float(c5[-1]):.2f}], "
          f"c7=[{float(c7[0]):.4f},...,{float(c7[-1]):.4f}]", flush=True)
    print(f"  [LP-dual] Scored {len(weights)} moves: {n_pos}+, {n_neg}-, {n_zero} zero", flush=True)

    return weights


def _dispatch_response_excitations(
    move_set: list,
    ref_sample: dict[str, int],
    day: str,
    method: str = "partial_milp",
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Dispatch after MIS selection for ResponseExcitation moves.

    Applies MIS-selected moves, extracts ON slots, fixes them in a partial
    MILP, and returns the optimised sample with margin info.
    """
    from scripts.quantum_kernel.dispatch_step import _run_partial_milp_fixed, _safe_margin
    from scripts.quantum_kernel.effective_kernel import evaluate_sample_with_lp
    from scripts.quantum_kernel.resource_response import apply_response_excitations

    candidate = apply_response_excitations(ref_sample, move_set)

    on_slots: set[tuple[int, int]] = set()
    for move in move_set:
        for slot in getattr(move, "on_slots", ()):
            on_slots.add((int(slot.module), int(slot.hour)))

    ref_lp = evaluate_sample_with_lp(day, ref_sample)
    ref_margin = _safe_margin(ref_lp)

    cand_lp = evaluate_sample_with_lp(day, candidate)
    cand_status = cand_lp.get("lp_status", "unknown")

    if cand_status == "optimal":
        cand_margin = _safe_margin(cand_lp)
        return {
            "sample": candidate,
            "was_infeasible": False,
            "method": "none_needed",
            "margin_delta": cand_margin - ref_margin,
            "reference_margin_gbp": ref_margin,
            "candidate_margin_gbp": cand_margin,
            "lp_validation_status": cand_status,
        }

    milp_result = _run_partial_milp_fixed(
        fixed_slots=on_slots, day=day, timeout_s=timeout_s,
    )
    optimized_sample = milp_result.get("sample", candidate)
    opt_lp = evaluate_sample_with_lp(day, optimized_sample)
    opt_margin = _safe_margin(opt_lp)

    return {
        "sample": optimized_sample,
        "was_infeasible": True,
        "method": method,
        "margin_delta": opt_margin - ref_margin,
        "reference_margin_gbp": ref_margin,
        "optimized_margin_gbp": opt_margin,
        "milp_solver_status": milp_result.get("solver_status"),
        "milp_dispatch_margin_gbp": milp_result.get("dispatch_gross_margin_gbp"),
        "milp_total_el_on_hours": milp_result.get("total_el_on_hours"),
        "lp_validation_status": opt_lp.get("lp_status"),
        "n_mis_on_slots": len(on_slots),
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_warmstart_pipeline(
    reference_sample: dict[str, int],
    prices: list[float],
    budgets: dict[str, Any],
    *,
    top_k: int = DEFAULT_TOP_K,
    tsp_enabled: bool = True,
    tsp_late_hours: set[int] | None = None,
    sa_params: dict[str, Any] | None = None,
    scoring: str = "lp",
    day: str = DEFAULT_DAY,
    dispatch: str = "none",
    price_cap: float | None = None,
    dispatch_timeout: float = 300.0,
    solver: str = "exact_milp",
    use_hardware: bool = False,
    n_shots: int = 100,
) -> dict[str, Any]:
    """Run the complete warm-start pipeline and return a results dict.

    Steps:
      1. Build metric UnifiedField.
      2. Generate all 6 UC neighbourhood excitation types.
      3. Score moves (LP delta when scoring='lp', unified-field when scoring='unified').
      4. Diversity-prune to *top_k*.
      5. Build weight map.
      6. Build MWIS graph + solve exact MWIS.
      7. Build conflict dict for SA.
      8. Warm-start SA from MWIS solution.
      9. Cold-start SA (no initial state).
      10. Compare convergence.
      11. Dispatch (restore_feasibility) after MIS → SA selection.

    solver : str
        MWIS solver: ``"exact_milp"`` (HiGHS MILP, default) or ``"ahs"``
        (neutral-atom sampler via Braket LocalSimulator).

    Returns a dict with keys:
      - ``reference_summary``
      - ``generation``
      - ``pruning``
      - ``mwis`` (or ``mwis_error`` if infeasible)
      - ``sa_warm`` (or ``sa_warm_error``)
      - ``sa_cold`` (or ``sa_cold_error``)
      - ``sa_comparison``
      - ``dispatch`` (or None if dispatch='none')
      - ``scoring_method``
      - ``solver``
      - ``runtime_s``
      - ``status``
    """
    started = time.perf_counter()
    tsp_set = tsp_late_hours if tsp_enabled else set()

    # ── AHS fast-path: use geometric move graph, skip excitation pipeline ──
    if solver == "ahs" and build_geometric_move_graph is not None:
        gm = build_geometric_move_graph(
            reference=reference_sample, prices=prices, top_k=top_k,
        )
        mwis_graph = nx.Graph()
        for move_id in gm.nodes:
            module, hour = gm.move_to_cell[move_id]
            weight = gm.node_weights[move_id]
            mwis_graph.add_node(move_id, weight=weight, module=module, hour=hour)
        for u, v in gm.edges:
            mwis_graph.add_edge(u, v)

        # Solve MWIS with AHS (hardware or simulator)
        mwis_result: dict[str, Any] = {}
        mwis_ids: list[str] = []
        mwis_objective: float = 0.0
        mwis_status: str = "unknown"

        try:
            if solve_ahs_mwis is not None:
                mwis_solution = solve_ahs_mwis(gm, n_shots=n_shots, use_hardware=use_hardware)
                mwis_ids = list(mwis_solution.get("selected_moves", []))
                mwis_objective = float(mwis_solution.get("objective", 0.0))
                mwis_status = mwis_solution.get("status", "unknown")
            else:
                mwis_status = "error"
                mwis_result = {"error": "solve_ahs_mwis not available", "mwis_status": "error"}
        except Exception as exc:
            mwis_result = {"error": str(exc), "mwis_status": "infeasible"}

        mwis_success = mwis_status not in ("error", "infeasible", "unknown", "hardware_failed") and len(mwis_ids) > 0

        # Apply selected moves to reference sample
        dispatch_outcome: dict[str, Any] | None = None
        if dispatch != "none" and mwis_success and mwis_ids:
            candidate = dict(reference_sample)
            for mid in mwis_ids:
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
                elif mid.startswith("on_m"):
                    rest = mid[3:]
                    parts = rest.split("_h")
                    if len(parts) == 2:
                        try:
                            module = int(parts[0][1:])
                            hour = int(parts[1])
                            key = f"u_EL_{module}_{hour}"
                            if key in candidate:
                                candidate[key] = 1
                        except (ValueError, IndexError):
                            pass
            dispatch_outcome = {
                "sample": candidate,
                "method": "ahs_direct",
                "was_infeasible": False,
                "n_mis_selected": len(mwis_ids),
            }

        ref_summary = reference_summary(reference_sample)

        return {
            "status": "ok" if mwis_success else "hw_blocked",
            "timestamp": _utc_timestamp(),
            "reference": ref_summary,
            "generation": {"total": 0, "by_type": {}, "errors": None},
            "pruning": {"total_input": 0, "total_selected": 0, "k_target": top_k},
            "mwis": {
                "n_nodes": mwis_graph.number_of_nodes(),
                "n_edges": mwis_graph.number_of_edges(),
                "n_selected": len(mwis_ids),
                "objective": mwis_objective,
                "selected_move_ids": sorted(mwis_ids),
                "mwis_status": mwis_status,
                "solver": "ahs",
                "ahs_raw_objective": mwis_solution.get("ahs_raw_objective") if 'mwis_solution' in dir() else None,
                "ahs_raw_n_selected": mwis_solution.get("ahs_raw_n_selected") if 'mwis_solution' in dir() else None,
                "ahs_post_objective": mwis_objective,
                "ahs_post_n_selected": len(mwis_ids),
                "ahs_post_ratio": mwis_solution.get("ahs_post_ratio") if 'mwis_solution' in dir() else None,
                "ahs_valid_rate": mwis_solution.get("ahs_valid_rate") if 'mwis_solution' in dir() else None,
                "ahs_atom_loss": mwis_solution.get("ahs_atom_loss") if 'mwis_solution' in dir() else None,
                "ahs_arn": mwis_solution.get("ahs_arn") if 'mwis_solution' in dir() else "simulator",
                "ahs_task_status": mwis_solution.get("ahs_task_status") if 'mwis_solution' in dir() else None,
                "preflight": mwis_solution.get("preflight") if 'mwis_solution' in dir() else None,
                "ahs_params": mwis_solution.get("ahs_params") if 'mwis_solution' in dir() else None,
                "ahs_layout": mwis_solution.get("ahs_layout") if 'mwis_solution' in dir() else None,
            },
            "sa_warm": {"error": "AHS mode — SA skipped"},
            "sa_cold": {"error": "AHS mode — SA skipped"},
            "sa_comparison": None,
            "dispatch": dispatch_outcome,
            "scoring_method": "geom_king",
            "scoring_effective": "geom_king",
            "solver": solver,
            "runtime_s": round(time.perf_counter() - started, 4),
        }

    # ── Classical pipeline (exact_milp or fallback) ──────────────────────
    metric_uf = _build_metric_unified_field(reference_sample, budgets)

    # ── 2. Generate all 6 UC neighbourhood excitation types ───────────────
    generators: list[tuple[str, Any]] = [
        ("cross_module_swap", generate_cross_module_swap_moves),
        ("dc_ls1", generate_dc_ls1_moves),
        ("dc_ls2", generate_dc_ls2_moves),
        ("k_exchange", generate_k_exchange_moves),
        ("delete_insert", generate_delete_insert_moves),
        ("clustered_integer", generate_clustered_integer_moves),
    ]

    all_excitations: list = []
    all_weights: list[float] = []
    gen_counts: dict[str, int] = {}
    gen_errors: dict[str, str] = {}

    for gen_name, gen_fn in generators:
        try:
            excs, w_res_list = gen_fn(reference_sample, prices, metric_uf, budgets)
        except Exception as exc:
            gen_errors[gen_name] = str(exc)
            excs, w_res_list = [], []
        gen_counts[gen_name] = len(excs)
        all_excitations.extend(excs)
        for w_res in w_res_list:
            all_weights.append(float(w_res.total))

    total_generated = len(all_excitations)

    if total_generated == 0:
        return {
            "status": "no_excitations",
            "error": "No excitations generated",
            "runtime_s": round(time.perf_counter() - started, 4),
        }

    # ── 3. Compute weights: LP duals (fast, 1 LP solve) or unified field ──
    lp_weights: dict[str, float] = {}
    lp_solve_count: int = 0
    if scoring == "lp":
        print(f"  Scoring via LP duals (1 reference LP solve)...", flush=True)
        lp_budget: dict[str, int] = {}
        lp_weights = _score_moves_via_lp_duals(
            all_excitations, reference_sample, day, lp_budget_tracker=lp_budget
        )
        lp_solve_count = lp_budget.get("lp_solves", 0)
        all_weights = [lp_weights.get(str(exc.move_id), 0.0) for exc in all_excitations]
        if not lp_weights:
            print(f"  LP-dual scoring failed — using unified field weights as fallback", flush=True)
            scoring_effective = "unified_fallback"
        else:
            scoring_effective = "lp_dual"
    else:
        scoring_effective = scoring

    # ── 4. Diversity-prune to top-K ──────────────────────────────────────
    selected_excs, pruning_report = diversity_prune_excitations(
        all_excitations, weights=all_weights, k=top_k, diversity_first=True
    )
    n_selected = len(selected_excs)

    if n_selected == 0:
        return {
            "status": "pruning_failed",
            "error": "No excitations survived diversity pruning",
            "generated": total_generated,
            "gen_counts": gen_counts,
            "runtime_s": round(time.perf_counter() - started, 4),
        }

    # ── 5. Build weight map ──────────────────────────────────────────────
    weight_map: dict[str, float] = {}
    for exc in selected_excs:
        mid = str(exc.move_id)
        if scoring == "lp":
            weight_map[mid] = lp_weights.get(mid, 0.0)
        else:
            weight_map[mid] = float(getattr(exc, "weight", 0.0))

    # ── 6. MWIS graph + solve ────────────────────────────────────────────
    # When solver=ahs, use geometric move graph (FOV-compatible, 1 node per cell)
    if solver == "ahs" and build_geometric_move_graph is not None:
        gm = build_geometric_move_graph(
            reference=reference_sample, prices=prices, top_k=top_k,
        )
        mwis_graph = nx.Graph()
        for move_id in gm.nodes:
            module, hour = gm.move_to_cell[move_id]
            weight = gm.node_weights[move_id]
            mwis_graph.add_node(move_id, weight=weight, module=module, hour=hour)
        for u, v in gm.edges:
            mwis_graph.add_edge(u, v)
        tsp_edges = 0  # Geometric moves use King-graph conflicts, not TSP
        base_edges = mwis_graph.number_of_edges()
    else:
        mwis_graph = _build_mwis_graph(selected_excs, weight_map, tsp_set)
        tsp_edges = mwis_graph.graph.get("tsp_edge_count", 0)
        base_edges = mwis_graph.number_of_edges() - tsp_edges

    mwis_result: dict[str, Any] = {}
    mwis_ids: list[str] = []
    mwis_objective: float = 0.0
    mwis_status: str = "unknown"

    try:
        if solver == "ahs" and solve_ahs_mwis is not None:
            mwis_solution = solve_ahs_mwis(gm, n_shots=n_shots, use_hardware=use_hardware)
            mwis_ids = list(mwis_solution.get("selected_moves", []))
            mwis_objective = float(mwis_solution.get("objective", 0.0))
            mwis_status = mwis_solution.get("status", "unknown")
            mwis_n_selected = len(mwis_ids)

            # ── Compute raw-objective (before broken-edge post-processing) ──
            raw_selected = mwis_solution.get("raw_selected", [])
            raw_obj = sum(
                float(mwis_graph.nodes[n].get("weight", 0.0)) for n in raw_selected
                if n in mwis_graph
            )
            raw_n = mwis_solution.get("n_valid_shots", 0)
            post_n = len(mwis_solution.get("post_selected", []))
            n_shots_total = n_shots
            valid_rate = (
                mwis_solution.get("n_valid_shots", 0) / n_shots_total
                if n_shots_total > 0 else 0.0
            )
            atom_loss = mwis_solution.get("n_atom_loss", 0)
            post_ratio = (post_n / max(raw_n, 1)) if raw_n > 0 else 0.0
            ahs_params = mwis_solution.get("ahs_params", {})
            ahs_layout = mwis_solution.get("ahs_layout", {})

            # Greedy baseline for comparison
            greedy_result = greedy_move_solution(mwis_graph)
            greedy_obj = float(greedy_result["objective"])
            greedy_n = greedy_result["n_selected"]
            greedy_ids = greedy_result["selected_moves"]
            mwis_beats_greedy = (
                mwis_objective > greedy_obj if abs(greedy_obj) > 1e-12 else None
            )

            mwis_result = {
                "n_nodes": mwis_graph.number_of_nodes(),
                "n_edges": mwis_graph.number_of_edges(),
                "tsp_edges": tsp_edges,
                "n_selected": mwis_n_selected,
                "objective": mwis_objective,
                "selected_move_ids": sorted(mwis_ids),
                "mwis_status": mwis_status,
                "greedy_baseline_objective": greedy_obj,
                "greedy_baseline_n_selected": greedy_n,
                "greedy_baseline_ids": sorted(greedy_ids),
                "mwis_beats_greedy": mwis_beats_greedy,
                # ── AHS-specific fields ──
                "solver": "ahs",
                "ahs_raw_objective": raw_obj,
                "ahs_raw_n_selected": len(raw_selected),
                "ahs_post_objective": mwis_objective,
                "ahs_post_n_selected": post_n,
                "ahs_post_ratio": round(post_ratio, 6),
                "ahs_valid_rate": round(valid_rate, 6),
                "ahs_atom_loss": int(atom_loss),
                "ahs_raw_selected_ids": sorted(raw_selected) if raw_selected else [],
                "ahs_arn": mwis_solution.get("ahs_arn", "simulator"),
                "ahs_task_status": mwis_solution.get("ahs_task_status"),
                "preflight": mwis_solution.get("preflight"),
                "ahs_params": ahs_params,
                "ahs_layout": ahs_layout,
            }
        else:
            mwis_solution = solve_exact_mwis_graph(mwis_graph)
            mwis_ids = list(mwis_solution.get("selected_moves", []))
            mwis_objective = float(mwis_solution.get("objective", 0.0))
            mwis_status = mwis_solution.get("status", "unknown")
            mwis_n_selected = len(mwis_ids)

            greedy_result = greedy_move_solution(mwis_graph)
            greedy_obj = float(greedy_result["objective"])
            greedy_n = greedy_result["n_selected"]
            greedy_ids = greedy_result["selected_moves"]
            mwis_beats_greedy = (
                mwis_objective > greedy_obj if abs(greedy_obj) > 1e-12 else None
            )

            mwis_result = {
                "n_nodes": mwis_graph.number_of_nodes(),
                "n_edges": mwis_graph.number_of_edges(),
                "tsp_edges": tsp_edges,
                "n_selected": mwis_n_selected,
                "objective": mwis_objective,
                "selected_move_ids": sorted(mwis_ids),
                "mwis_status": mwis_status,
                "greedy_baseline_objective": greedy_obj,
                "greedy_baseline_n_selected": greedy_n,
                "greedy_baseline_ids": sorted(greedy_ids),
                "mwis_beats_greedy": mwis_beats_greedy,
                "solver": "exact_milp",
            }
    except Exception as exc:
        mwis_result = {"error": str(exc), "mwis_status": "infeasible"}

    mwis_success = mwis_status not in ("error", "infeasible", "unknown") and len(mwis_ids) > 0

    # ── 7-8. SA runs (skipped for AHS mode — geometric moves applied directly)
    warm_metrics: Any = None
    cold_metrics: Any = None
    warm_runtime: float | None = None
    cold_runtime: float | None = None
    warm_error: str | None = None
    cold_error: str | None = None
    conv_comparison: dict[str, Any] | None = None

    if solver != "ahs":
        # ── 7. Conflict dict for SA ──────────────────────────────────────────
        conflict_dict = _build_conflict_dict(selected_excs, tsp_set)

        _sp = dict(sa_params) if sa_params else dict(DEFAULT_SA_PARAMS)
        sa_max_iters = int(_sp.pop("max_iterations", DEFAULT_SA_ITERS))

        # Warm-start SA
        if mwis_success:
            try:
                sa_warm = MoveSpaceSA(
                    excitations=selected_excs,
                    weights=weight_map,
                    conflict_graph=conflict_dict,
                    initial_state=mwis_ids,
                    initial_temp=_sp.get("initial_temp", 1000.0),
                    cooling_rate=_sp.get("cooling_rate", 0.995),
                    min_temp=_sp.get("min_temp", 0.01),
                    steps_per_temp=_sp.get("steps_per_temp", 100),
                    max_iterations=sa_max_iters,
                    random_seed=_sp.get("random_seed", 42),
                )
                t0 = time.perf_counter()
                warm_metrics = sa_warm.run_and_return_metrics()
                warm_runtime = time.perf_counter() - t0
            except Exception as exc:
                warm_error = str(exc)
        else:
            warm_error = "MWIS infeasible — skipped warm-start SA"

        # Cold-start SA (always run for comparison)
        try:
            sa_cold = MoveSpaceSA(
                excitations=selected_excs,
                weights=weight_map,
                conflict_graph=conflict_dict,
                initial_state=None,
                initial_temp=_sp.get("initial_temp", 1000.0),
                cooling_rate=_sp.get("cooling_rate", 0.995),
                min_temp=_sp.get("min_temp", 0.01),
                steps_per_temp=_sp.get("steps_per_temp", 100),
                max_iterations=sa_max_iters,
                random_seed=_sp.get("random_seed", 42),
            )
            t0 = time.perf_counter()
            cold_metrics = sa_cold.run_and_return_metrics()
            cold_runtime = time.perf_counter() - t0
        except Exception as exc:
            cold_error = str(exc)

        # ── 9. Compare convergence ───────────────────────────────────────────
        if warm_metrics is not None and cold_metrics is not None:
            conv_comparison = compare_convergence(warm_metrics, cold_metrics)
    else:
        warm_error = "AHS mode — SA skipped (geometric moves applied directly)"
        cold_error = "AHS mode — SA skipped"
        _sp = dict(sa_params) if sa_params else dict(DEFAULT_SA_PARAMS)
        sa_max_iters = int(_sp.pop("max_iterations", DEFAULT_SA_ITERS))

    # ── 9b. Dispatch: apply selected moves to reference sample ──────────
    dispatch_outcome: dict[str, Any] | None = None

    if solver == "ahs" and dispatch != "none" and mwis_success and mwis_ids:
        # AHS mode: apply selected geometric moves directly to reference
        candidate = dict(reference_sample)
        for mid in mwis_ids:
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
            elif mid.startswith("on_m"):
                rest = mid[3:]
                parts = rest.split("_h")
                if len(parts) == 2:
                    try:
                        module = int(parts[0][1:])
                        hour = int(parts[1])
                        key = f"u_EL_{module}_{hour}"
                        if key in candidate:
                            candidate[key] = 1
                    except (ValueError, IndexError):
                        pass

        dispatch_outcome = {
            "sample": candidate,
            "method": "ahs_direct",
            "was_infeasible": False,
            "n_mis_selected": len(mwis_ids),
        }

    elif dispatch != "none" and mwis_success and warm_metrics is not None and warm_metrics.best_state:
        try:
            moves_by_id = {str(exc.move_id): exc for exc in selected_excs}
            sa_selected_moves = [
                moves_by_id[mid]
                for mid in warm_metrics.best_state
                if mid in moves_by_id
            ]
            if sa_selected_moves:
                dispatch_outcome = _dispatch_response_excitations(
                    move_set=sa_selected_moves,
                    ref_sample=reference_sample,
                    day=day,
                    method=dispatch,
                    timeout_s=dispatch_timeout,
                )
        except Exception as exc:
            dispatch_outcome = {"error": str(exc)}

    # ── 10. Build SA histories ────────────────────────────────────────────
    warm_history: list[dict] | None = None
    cold_history: list[dict] | None = None
    if warm_metrics is not None:
        warm_history = [
            {"iteration": it, "best_energy": en, "temperature": tp}
            for it, en, tp in warm_metrics.history
        ]
    if cold_metrics is not None:
        cold_history = [
            {"iteration": it, "best_energy": en, "temperature": tp}
            for it, en, tp in cold_metrics.history
        ]

    # ── 11. Assemble unified-field summary (avoid info loss) ─────────────
    unified_field_info: dict[str, Any] = {
        "metric_channels": metric_uf.channel_names(),
        "tsp_enabled": tsp_enabled,
        "tsp_late_hours": sorted(tsp_set) if tsp_set else [],
        "price_cap": price_cap,
    }

    # ── 12. Assemble result ──────────────────────────────────────────────
    ref_summary = reference_summary(reference_sample)

    warm_result: dict[str, Any] = {}
    if warm_error:
        warm_result = {"error": warm_error}
    else:
        warm_result = {
            "best_energy": warm_metrics.best_energy,
            "best_weight_sum": warm_metrics.best_weight_sum,
            "n_selected": len(warm_metrics.best_state),
            "iterations": warm_metrics.total_iterations,
            "warm_start_used": warm_metrics.warm_start_used,
            "iterations_to_95pct": warm_metrics.iterations_to_95pct,
            "iterations_to_99pct": warm_metrics.iterations_to_99pct,
            "runtime_s": round(warm_runtime, 4) if warm_runtime else None,
        }

    cold_result: dict[str, Any] = {}
    if cold_error:
        cold_result = {"error": cold_error}
    else:
        cold_result = {
            "best_energy": cold_metrics.best_energy,
            "best_weight_sum": cold_metrics.best_weight_sum,
            "n_selected": len(cold_metrics.best_state),
            "iterations": cold_metrics.total_iterations,
            "warm_start_used": cold_metrics.warm_start_used,
            "iterations_to_95pct": cold_metrics.iterations_to_95pct,
            "iterations_to_99pct": cold_metrics.iterations_to_99pct,
            "runtime_s": round(cold_runtime, 4) if cold_runtime else None,
        }

    result: dict[str, Any] = {
        "status": "ok",
        "timestamp": _utc_timestamp(),
        "reference": ref_summary,
        "generation": {
            "total": total_generated,
            "by_type": gen_counts,
            "errors": gen_errors if gen_errors else None,
        },
        "pruning": {
            "total_input": pruning_report.get("total_input"),
            "total_selected": pruning_report.get("total_selected"),
            "k_target": top_k,
            "diversity_satisfied": pruning_report.get("diversity_satisfied"),
            "modules_covered": pruning_report.get("modules_covered"),
            "segments_covered": pruning_report.get("segments_covered"),
            "move_types_covered": pruning_report.get("move_types_covered"),
        },
        "mwis": mwis_result,
        "sa_warm": warm_result,
        "sa_cold": cold_result,
        "sa_comparison": conv_comparison,
        "sa_parameters": {
            "initial_temp": _sp.get("initial_temp"),
            "cooling_rate": _sp.get("cooling_rate"),
            "min_temp": _sp.get("min_temp"),
            "steps_per_temp": _sp.get("steps_per_temp"),
            "max_iterations": sa_max_iters,
            "random_seed": _sp.get("random_seed"),
        },
        "unified_field": unified_field_info,
        "convergence_histories": {
            "warm": warm_history,
            "cold": cold_history,
        },
        "dispatch": dispatch_outcome,
        "scoring_method": scoring,
        "scoring_effective": scoring_effective,
        "solver": solver,
        "lp_solve_count": lp_solve_count,
        "lp_invoked": (scoring == "lp"),
        "runtime_s": round(time.perf_counter() - started, 4),
    }

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Warm-start pipeline: generate → score → prune → MWIS → SA(warm/cold)",
    )
    parser.add_argument(
        "--reference",
        required=True,
        help="Reference name: chrono_N, cheapest_N, threshold_N, artifact:path, or a file path",
    )
    parser.add_argument(
        "--day",
        default=DEFAULT_DAY,
        help=f"Date string for price loading (default: {DEFAULT_DAY})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Diversity pruning target (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--sa-iters",
        type=int,
        default=DEFAULT_SA_ITERS,
        help=f"SA max iterations (default: {DEFAULT_SA_ITERS})",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_BASE),
        help=f"Output directory (default: {DEFAULT_OUTPUT_BASE})",
    )
    parser.add_argument(
        "--no-tsp",
        action="store_true",
        help="Disable TSP late-hour conflict edges",
    )
    parser.add_argument(
        "--contract-kg",
        type=float,
        default=DEFAULT_CONTRACT_KG,
        help=f"H₂ contract target in kg (default: {DEFAULT_CONTRACT_KG})",
    )
    parser.add_argument(
        "--tank-initial-kg",
        type=float,
        default=2500.0,
        help="Initial tank mass in kg (default: 2500)",
    )
    parser.add_argument(
        "--tank-ceiling-kg",
        type=float,
        default=5000.0,
        help="Tank ceiling in kg (default: 5000)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=88.43,
        help="Price threshold for threshold_fill reference (default: 88.43)",
    )
    parser.add_argument(
        "--scoring",
        choices=["lp", "unified"],
        default="lp",
        help="MIS node weight provider: lp (LP delta, default) or unified (unified-field metric)",
    )
    parser.add_argument(
        "--dispatch",
        choices=["partial_milp", "greedy", "none"],
        default="none",
        help="Dispatch method after MIS→SA: partial_milp, greedy, or none (skip, default)",
    )
    parser.add_argument(
        "--price-cap",
        type=float,
        default=None,
        help="Cap for positive price_benefit values in unified-field scoring (default: None = no cap)",
    )
    parser.add_argument(
        "--dispatch-timeout",
        type=float,
        default=300.0,
        help="Timeout in seconds for the MILP dispatch step (default: 300)",
    )

    args = parser.parse_args(argv)

    # ── Resolve reference ────────────────────────────────────────────────
    print(f"[{_utc_timestamp()}] Warm-start harness starting", flush=True)
    policy, target_on, artifact_path = _resolve_reference_name(args.reference)
    print(f"  Reference: {args.reference} → policy={policy}, target={target_on}", flush=True)

    # ── Load prices ──────────────────────────────────────────────────────
    print(f"  Loading prices for {args.day}...", flush=True)
    prices = load_prices_for_day(args.day)
    print(f"  Loaded {len(prices)} prices", flush=True)

    # ── Build reference sample ───────────────────────────────────────────
    ref_kwargs: dict[str, Any] = {
        "target_on_hours": target_on,
        "threshold": args.threshold,
    }
    if artifact_path:
        ref_kwargs["reference_path"] = artifact_path
    sample = build_reference_sample(policy, prices, **ref_kwargs)
    ref_on = reference_summary(sample)["n_el_on"]
    print(f"  Reference on-hours: {ref_on}", flush=True)

    # ── Budgets ──────────────────────────────────────────────────────────
    budgets: dict[str, Any] = {
        "prices": prices,
        "contract_kg": args.contract_kg,
        "tank_initial_kg": args.tank_initial_kg,
        "tank_floor_kg": 0.0,
        "tank_ceiling_kg": args.tank_ceiling_kg,
        "price_cap": args.price_cap,
    }

    # ── SA params ────────────────────────────────────────────────────────
    sa_params: dict[str, Any] = dict(DEFAULT_SA_PARAMS)
    sa_params["max_iterations"] = args.sa_iters

    # ── Run pipeline ─────────────────────────────────────────────────────
    tsp_enabled = not args.no_tsp
    print(f"  Scoring method: {args.scoring}", flush=True)
    print(f"  Dispatch method: {args.dispatch}", flush=True)
    result = run_warmstart_pipeline(
        reference_sample=sample,
        prices=prices,
        budgets=budgets,
        top_k=args.top_k,
        tsp_enabled=tsp_enabled,
        sa_params=sa_params,
        scoring=args.scoring,
        day=args.day,
        dispatch=args.dispatch,
        price_cap=args.price_cap,
        dispatch_timeout=args.dispatch_timeout,
    )

    print(f"  Pipeline completed in {result['runtime_s']:.2f}s", flush=True)
    print(f"  Status: {result['status']}", flush=True)

    if result.get("status") == "no_excitations":
        print("ERROR: No excitations generated.", file=sys.stderr)
        return 1

    if result.get("status") == "pruning_failed":
        print("ERROR: Diversity pruning failed.", file=sys.stderr)
        return 1

    mwis = result.get("mwis", {})
    print(f"  MWIS: {mwis.get('n_selected', '?')} moves, "
          f"objective={mwis.get('objective', '?')}, "
          f"status={mwis.get('mwis_status', '?')}", flush=True)

    if result.get("sa_comparison"):
        sc = result["sa_comparison"]
        print(f"  SA speedup: {sc.get('speedup_95pct')}, "
              f"warm_better={sc.get('warm_better')}, "
              f"warm_faster={sc.get('warm_faster')}", flush=True)

    dispatch = result.get("dispatch")
    if dispatch:
        print(f"  Dispatch: was_infeasible={dispatch.get('was_infeasible')}, "
              f"method={dispatch.get('method')}, "
              f"margin_delta={dispatch.get('margin_delta')}", flush=True)

    # ── Write artifacts ──────────────────────────────────────────────────
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ref_slug = args.reference.replace(":", "_").replace("/", "_")
    prefix = f"warmstart_harness_{ref_slug}_k{args.top_k}"

    # 1. MWIS artifact
    mwis_path = output_dir / f"{prefix}_mwis.json"
    mwis_artifact = {
        "day": args.day,
        "reference": args.reference,
        "policy": policy,
        "reference_on_hours": ref_on,
        "top_k": args.top_k,
        "timestamp": _utc_timestamp(),
        "mwis_result": mwis,
    }
    mwis_path.write_text(
        json.dumps(_to_serializable(mwis_artifact), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"  MWIS artifact: {mwis_path}", flush=True)

    # 2. SA comparison artifact
    sa_path = output_dir / f"{prefix}_sa_comparison.json"
    sa_artifact: dict[str, Any] = {
        "day": args.day,
        "reference": args.reference,
        "top_k": args.top_k,
        "sa_iters": args.sa_iters,
        "timestamp": _utc_timestamp(),
        "sa_warm": result.get("sa_warm"),
        "sa_cold": result.get("sa_cold"),
        "sa_comparison": result.get("sa_comparison"),
        "sa_parameters": result.get("sa_parameters"),
        "convergence_histories": result.get("convergence_histories"),
    }
    sa_path.write_text(
        json.dumps(_to_serializable(sa_artifact), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"  SA comparison artifact: {sa_path}", flush=True)

    # 3. Full pipeline artifact
    full_path = output_dir / f"{prefix}_full.json"
    full_path.write_text(
        json.dumps(_to_serializable(result), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"  Full artifact: {full_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
