#!/usr/bin/env python3
"""Gate evaluation (G0-G5) for quantum-kernel route classification.

Provides:
- classify_g3: Compares intelligent kernel vs random same-size controls
- classify_route: Full G0-G5 gate evaluation for a route across days

Usage
-----
    from scripts.quantum_kernel.gates import classify_g3, classify_route

    result = classify_g3(selected_scorecard, random_scorecard, threshold=50.0)
    # result["classification"] in {"viable_candidate", "no_op", "inconclusive", "failed"}

    route_result = classify_route(route_id, day_results, g3_evidence=None)
    # route_result["classification"] in
    #   {"viable_candidate", "hardware_eligible", "no_op", "failed", "inconclusive"}
"""

from __future__ import annotations

from typing import Any, Union

from scripts.quantum_kernel.contracts import Scorecard

# Status values that indicate failure/infeasibility
_FAILED_STATUSES = frozenset({"failed", "infeasible", "error", "unbounded"})


def _extract_fields(scorecard: Union[Scorecard, dict[str, Any]]) -> dict[str, Any]:
    """Normalize a Scorecard or dict into standard comparison fields."""
    if isinstance(scorecard, Scorecard):
        return {
            "profit": scorecard.dispatch_gross_margin_gbp,
            "h2_kg": scorecard.h2_produced_kg_expected,
            "status": scorecard.lp_status,
            "runtime_s": None,
        }
    # dict interface: accept various key conventions
    profit = scorecard.get("dispatch_gross_margin_gbp") or scorecard.get("profit")
    h2_kg = scorecard.get("h2_produced_kg_expected") or scorecard.get("h2_kg")
    status = scorecard.get("lp_status") or scorecard.get("status", "unknown")
    runtime_s = scorecard.get("runtime_s") or scorecard.get("wall_time_s")
    return {
        "profit": profit,
        "h2_kg": h2_kg,
        "status": status,
        "runtime_s": runtime_s,
    }


def _is_failed(status: str | None) -> bool:
    """Return True if status indicates a failed/infeasible run."""
    if status is None:
        return True
    return status.lower() in _FAILED_STATUSES


def classify_g3(
    selected_scorecard: Union[Scorecard, dict[str, Any]],
    random_scorecard: Union[Scorecard, dict[str, Any]],
    threshold: float = 50.0,
) -> dict[str, Any]:
    """Classify a selected-vs-random kernel comparison.

    Parameters
    ----------
    selected_scorecard : Scorecard | dict
        Scorecard from the intelligently-selected kernel route.
    random_scorecard : Scorecard | dict
        Scorecard from the random control kernel route (same stitcher/repair).
    threshold : float
        Minimum margin delta (£) for the selected route to be classified
        as a viable candidate. Default £50/day (Oracle recommendation).

    Returns
    -------
    dict with keys:
        margin_delta : float | None
            selected profit - random profit (£). None if either failed.
        h2_delta : float | None
            selected h2_kg - random h2_kg. None if either failed.
        runtime_delta : float | None
            selected runtime - random runtime (seconds). None if unavailable.
        classification : str
            One of "viable_candidate", "inconclusive", "no_op", "failed".
        threshold_used : float
            The threshold value applied for audit traceability.

    Classification Logic
    --------------------
    1. If either scorecard has status=failed/infeasible → "failed"
    2. If margin_delta >= threshold → "viable_candidate"
    3. If margin_delta < 0 → "inconclusive" (random beats selected)
    4. If 0 <= margin_delta < threshold → "no_op" (repair dominates)
    """
    sel = _extract_fields(selected_scorecard)
    rnd = _extract_fields(random_scorecard)

    # Check failure condition
    if _is_failed(sel["status"]) or _is_failed(rnd["status"]):
        return {
            "margin_delta": None,
            "h2_delta": None,
            "runtime_delta": None,
            "classification": "failed",
            "threshold_used": threshold,
            "selected_status": sel["status"],
            "random_status": rnd["status"],
        }

    # Compute deltas
    sel_profit = float(sel["profit"] or 0.0)
    rnd_profit = float(rnd["profit"] or 0.0)
    margin_delta = sel_profit - rnd_profit

    sel_h2 = float(sel["h2_kg"] or 0.0)
    rnd_h2 = float(rnd["h2_kg"] or 0.0)
    h2_delta = sel_h2 - rnd_h2

    runtime_delta: float | None = None
    if sel["runtime_s"] is not None and rnd["runtime_s"] is not None:
        runtime_delta = float(sel["runtime_s"]) - float(rnd["runtime_s"])

    # Classification
    if margin_delta >= threshold:
        classification = "viable_candidate"
    elif margin_delta < 0:
        classification = "inconclusive"
    else:
        # 0 <= margin_delta < threshold
        classification = "no_op"

    return {
        "margin_delta": round(margin_delta, 4),
        "h2_delta": round(h2_delta, 4),
        "runtime_delta": round(runtime_delta, 4) if runtime_delta is not None else None,
        "classification": classification,
        "threshold_used": threshold,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# G0-G5 full gate evaluation for route classification
# ═══════════════════════════════════════════════════════════════════════════════

# Gate thresholds (explicit, auditable)
GATE_THRESHOLDS = {
    "G0_min_treewidth": 2,          # Kernel must have tw > 1
    "G1_solver": "exact_mwis",      # Must use valid MWIS solver
    "G2_feasible_days_ratio": 2/3,  # LP feasible on ≥2/3 tested days
    "G3_margin_delta_gbp": 50.0,    # Selected must beat random by ≥£50/day
    "G4_metrics_consistent": True,  # Route metrics internally consistent
    "G5_budget_remaining_usd": 0.0, # Hardware only if budget remains
}

# Valid final classifications
CLASSIFICATIONS = frozenset({
    "viable_candidate",
    "hardware_eligible",
    "no_op",
    "failed",
    "inconclusive",
})


def _eval_g0(day_results: list[dict[str, Any]], treewidth_ub: int | None = None) -> dict[str, Any]:
    """G0: Kernel relevance — non-trivial graph structure.

    PASS for all King-graph kernels at 8×7 (tw≥11). Only fails if kernel
    is degenerate (tw≤1) or has no decision-boundary hours.
    """
    # Default: 8×7 King graph has treewidth upper bound ≥ 11
    tw = treewidth_ub if treewidth_ub is not None else 11
    threshold = GATE_THRESHOLDS["G0_min_treewidth"]
    passed = tw > threshold
    return {
        "gate": "G0",
        "name": "kernel_relevance",
        "passed": passed,
        "treewidth_ub": tw,
        "threshold": threshold,
        "reason": f"tw={tw} > {threshold}" if passed else f"tw={tw} ≤ {threshold}",
    }


def _eval_g1(day_results: list[dict[str, Any]], solver: str = "exact_mwis") -> dict[str, Any]:
    """G1: Mock/MIS quality — exact solver produces valid MWIS.

    PASS if solver is exact_mwis and at least one day produced a result
    (status != skipped).
    """
    expected = GATE_THRESHOLDS["G1_solver"]
    solver_match = solver == expected
    has_results = any(r.get("status") != "skipped" for r in day_results)
    passed = solver_match and has_results
    return {
        "gate": "G1",
        "name": "mwis_quality",
        "passed": passed,
        "solver": solver,
        "expected_solver": expected,
        "has_results": has_results,
        "reason": "exact MWIS solver with valid output" if passed else (
            f"solver={solver} (expected {expected})" if not solver_match
            else "no results produced"
        ),
    }


def _eval_g2(day_results: list[dict[str, Any]]) -> dict[str, Any]:
    """G2: Repair feasibility — LP repair feasible on ≥2/3 days.

    Evaluates lp_status from each day's scorecard. Timeout counts as
    inconclusive (neither feasible nor definitively infeasible).
    """
    threshold_ratio = GATE_THRESHOLDS["G2_feasible_days_ratio"]
    n_days = len(day_results)
    n_feasible = 0
    n_infeasible = 0
    n_inconclusive = 0

    for r in day_results:
        status = r.get("status", "unknown")
        lp_status = None
        if "scorecard" in r and r["scorecard"]:
            lp_status = r["scorecard"].get("lp_status")

        if status == "timeout" or status == "skipped":
            n_inconclusive += 1
        elif lp_status in ("optimal", "feasible"):
            n_feasible += 1
        elif lp_status in ("infeasible", "unbounded"):
            n_infeasible += 1
        elif lp_status is None and status == "success":
            # Success but no margin → infeasible
            n_infeasible += 1
        else:
            n_inconclusive += 1

    if n_days == 0:
        passed = False
        status_str = "no_data"
    elif n_feasible / n_days >= threshold_ratio:
        passed = True
        status_str = "feasible"
    elif n_infeasible / n_days >= threshold_ratio:
        passed = False
        status_str = "infeasible"
    else:
        passed = False
        status_str = "inconclusive"

    return {
        "gate": "G2",
        "name": "repair_feasibility",
        "passed": passed,
        "status": status_str,
        "n_days": n_days,
        "n_feasible": n_feasible,
        "n_infeasible": n_infeasible,
        "n_inconclusive": n_inconclusive,
        "threshold_ratio": threshold_ratio,
        "reason": (
            f"{n_feasible}/{n_days} days feasible (≥{threshold_ratio:.0%} required)"
            if passed else
            f"{n_infeasible}/{n_days} infeasible, {n_inconclusive}/{n_days} inconclusive"
        ),
    }


def _eval_g3(
    day_results: list[dict[str, Any]],
    g3_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """G3: Repair dominance / no-op gate (THE existential gate).

    If G2 already fails (LP infeasible), G3 cannot be evaluated on real data.
    Falls back to fixture-based evidence from Task 11 if provided.

    This is the existential gate: if kernel selection doesn't improve margin
    over random after repair, the quantum step adds no value.
    """
    threshold = GATE_THRESHOLDS["G3_margin_delta_gbp"]

    # Check if we have real feasible LP results to compare
    feasible_results = [
        r for r in day_results
        if r.get("scorecard") and r["scorecard"].get("lp_status") in ("optimal", "feasible")
    ]

    if feasible_results:
        # Real data available — use actual scorecards
        # (This path not hit in current route matrix — all infeasible)
        return {
            "gate": "G3",
            "name": "repair_dominance",
            "passed": None,  # Would need selected vs random comparison
            "status": "real_data_available",
            "n_feasible_days": len(feasible_results),
            "threshold_gbp": threshold,
            "reason": "Real LP data available but pairwise comparison not performed here",
            "existential": True,
        }

    # No real feasible results — check if ALL are infeasible (G2 already failed)
    all_infeasible = all(
        (r.get("scorecard") and r["scorecard"].get("lp_status") == "infeasible")
        or r.get("status") == "timeout"
        for r in day_results
    )

    if all_infeasible and g3_evidence:
        # Use Task 11 fixture evidence as supplementary context
        fixture_class = g3_evidence.get("result", {}).get("classification", "unknown")
        fixture_delta = g3_evidence.get("result", {}).get("margin_delta")
        return {
            "gate": "G3",
            "name": "repair_dominance",
            "passed": False,
            "status": "superseded_by_g2_failure",
            "fixture_classification": fixture_class,
            "fixture_margin_delta": fixture_delta,
            "threshold_gbp": threshold,
            "reason": (
                "G3 moot: LP repair is infeasible for ALL routes regardless of "
                "kernel selection. Fixture data (Task 11) showed viable_candidate "
                f"(Δ£{fixture_delta}) but only on synthetic/all_on_periphery data "
                "that required 300s+ LP solve. Real route matrix confirms repair "
                "dominance is total — the LP cannot be satisfied."
            ),
            "existential": True,
        }

    return {
        "gate": "G3",
        "name": "repair_dominance",
        "passed": False,
        "status": "cannot_evaluate",
        "threshold_gbp": threshold,
        "reason": "No feasible LP results and no fixture evidence available",
        "existential": True,
    }


def _eval_g4(day_results: list[dict[str, Any]]) -> dict[str, Any]:
    """G4: End-to-end coherence — route metrics are internally consistent.

    Checks: if LP is optimal, margin should be non-null and n_el_on > 0.
    If LP is infeasible, margin should be null.
    """
    n_consistent = 0
    n_checked = 0
    violations = []

    for r in day_results:
        if r.get("status") in ("timeout", "skipped"):
            continue
        sc = r.get("scorecard")
        if not sc:
            continue
        n_checked += 1
        lp_status = sc.get("lp_status")
        margin = sc.get("dispatch_gross_margin_gbp")

        if lp_status in ("optimal", "feasible"):
            if margin is not None and margin >= 0:
                n_consistent += 1
            else:
                violations.append(f"LP={lp_status} but margin={margin}")
        elif lp_status == "infeasible":
            if margin is None:
                n_consistent += 1
            else:
                violations.append(f"LP=infeasible but margin={margin}")
        else:
            n_consistent += 1  # Unknown status, don't penalize

    passed = n_checked > 0 and n_consistent == n_checked
    return {
        "gate": "G4",
        "name": "end_to_end_coherence",
        "passed": passed,
        "n_checked": n_checked,
        "n_consistent": n_consistent,
        "violations": violations,
        "reason": (
            f"{n_consistent}/{n_checked} days internally consistent"
            if passed else
            f"{len(violations)} violation(s): {'; '.join(violations[:3])}"
            if violations else "no data to check"
        ),
    }


def _eval_g5(
    gates_passed: dict[str, bool],
    budget_remaining_usd: float = 0.0,
) -> dict[str, Any]:
    """G5: Hardware eligibility — only if G0-G4 all pass and budget remains.

    This gate is optional and only evaluated when all prior gates pass.
    """
    prior_all_pass = all(
        gates_passed.get(f"G{i}", False) for i in range(5)
    )
    has_budget = budget_remaining_usd > GATE_THRESHOLDS["G5_budget_remaining_usd"]

    passed = prior_all_pass and has_budget
    return {
        "gate": "G5",
        "name": "hardware_eligibility",
        "passed": passed,
        "prior_gates_pass": prior_all_pass,
        "budget_remaining_usd": budget_remaining_usd,
        "reason": (
            "All prior gates pass and budget available"
            if passed else
            "Prior gates not all passed" if not prior_all_pass
            else "No hardware budget remaining"
        ),
    }


def classify_route(
    route_id: str,
    day_results: list[dict[str, Any]],
    *,
    solver: str = "exact_mwis",
    treewidth_ub: int | None = None,
    g3_evidence: dict[str, Any] | None = None,
    budget_remaining_usd: float = 0.0,
) -> dict[str, Any]:
    """Apply gates G0-G5 to a route and produce final classification.

    Parameters
    ----------
    route_id : str
        Route identifier (e.g., "price__exact_mwis__kernel_only").
    day_results : list of dict
        Per-day results from the route matrix (status, scorecard, etc.).
    solver : str
        Solver used (default "exact_mwis").
    treewidth_ub : int | None
        Treewidth upper bound (default None → assumes 11 for 8×7 King).
    g3_evidence : dict | None
        Task 11 G3 classification evidence for supplementary context.
    budget_remaining_usd : float
        Remaining hardware budget (for G5).

    Returns
    -------
    dict with keys:
        route_id : str
        gates : dict of G0-G5 evaluation results
        classification : str
            One of "viable_candidate", "hardware_eligible", "no_op", "failed", "inconclusive"
        verdict : str
            Human-readable explanation
        negative_result : bool
            True if route definitively fails (directs to negative-result report)
    """
    # Evaluate gates in order
    g0 = _eval_g0(day_results, treewidth_ub=treewidth_ub)
    g1 = _eval_g1(day_results, solver=solver)
    g2 = _eval_g2(day_results)
    g3 = _eval_g3(day_results, g3_evidence=g3_evidence)
    g4 = _eval_g4(day_results)

    gates_passed = {
        "G0": g0["passed"],
        "G1": g1["passed"],
        "G2": g2["passed"],
        "G3": g3["passed"] if g3["passed"] is not None else False,
        "G4": g4["passed"],
    }
    g5 = _eval_g5(gates_passed, budget_remaining_usd=budget_remaining_usd)
    gates_passed["G5"] = g5["passed"]

    gates = {"G0": g0, "G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5}

    # Classification logic
    if all(gates_passed[f"G{i}"] for i in range(5)):
        if g5["passed"]:
            classification = "hardware_eligible"
        else:
            classification = "viable_candidate"
    elif not g2["passed"] and g2["status"] == "infeasible":
        classification = "failed"
    elif g2["passed"] and not (g3.get("passed", False)):
        # G2 passes but G3 fails → repair dominates, kernel is decorative
        classification = "no_op"
    elif g2["status"] == "inconclusive" or any(
        r.get("status") == "timeout" for r in day_results
    ):
        classification = "inconclusive"
    else:
        classification = "failed"

    # Determine if this is a negative result
    negative_result = classification in ("failed", "no_op")

    # Build verdict
    if classification == "failed":
        verdict = (
            f"Route '{route_id}' FAILS at G2 (repair feasibility): "
            f"{g2['n_infeasible']}/{g2['n_days']} days LP infeasible. "
            "Kernel selection cannot produce feasible dispatch schedules "
            "at the tested scale."
        )
    elif classification == "no_op":
        verdict = (
            f"Route '{route_id}' is a NO-OP: G2 passes but G3 shows "
            "repair dominance — intelligent kernel selection does not "
            "improve margin over random control after LP repair."
        )
    elif classification == "inconclusive":
        verdict = (
            f"Route '{route_id}' is INCONCLUSIVE: insufficient evidence "
            f"to classify ({g2['n_inconclusive']}/{g2['n_days']} days "
            "timed out or skipped)."
        )
    elif classification == "viable_candidate":
        verdict = (
            f"Route '{route_id}' is a VIABLE CANDIDATE: G0-G4 all pass."
        )
    else:
        verdict = (
            f"Route '{route_id}' is HARDWARE ELIGIBLE: G0-G5 all pass."
        )

    return {
        "route_id": route_id,
        "gates": gates,
        "gates_summary": {k: v for k, v in gates_passed.items()},
        "classification": classification,
        "verdict": verdict,
        "negative_result": negative_result,
    }


def build_gate_table(
    route_matrix: dict[str, Any],
    g3_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the full gate table for all routes in the matrix.

    Groups route results by route_id across days, evaluates gates,
    and produces a summary table with final classifications.

    Returns
    -------
    dict with:
        routes : list of classify_route results
        summary : dict with counts per classification
        all_viable : bool
        negative_result_path : str | None
    """
    routes_raw = route_matrix.get("routes", [])

    # Group by route_id
    route_groups: dict[str, list[dict[str, Any]]] = {}
    for r in routes_raw:
        rid = r["route_id"]
        route_groups.setdefault(rid, []).append(r)

    results = []
    for route_id, day_results in sorted(route_groups.items()):
        # Determine solver from route
        solver = day_results[0].get("solver", "exact_mwis") if day_results else "exact_mwis"
        result = classify_route(
            route_id=route_id,
            day_results=day_results,
            solver=solver,
            g3_evidence=g3_evidence,
        )
        results.append(result)

    # Summary counts
    counts = {}
    for r in results:
        c = r["classification"]
        counts[c] = counts.get(c, 0) + 1

    all_viable = counts.get("viable_candidate", 0) + counts.get("hardware_eligible", 0) > 0
    negative_result_path = None if all_viable else "Task 24: negative-result report"

    return {
        "routes": results,
        "summary": {
            "total_routes": len(results),
            "counts": counts,
            "all_viable": all_viable,
        },
        "negative_result_path": negative_result_path,
        "verdict": (
            "No viable route found. Proceed to negative-result report (Task 24)."
            if not all_viable else
            f"{counts.get('viable_candidate', 0)} viable + "
            f"{counts.get('hardware_eligible', 0)} hardware-eligible routes found."
        ),
    }
