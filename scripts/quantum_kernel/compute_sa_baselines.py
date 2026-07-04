#!/usr/bin/env python3
"""Compute SA cold-start and SA warm-start-from-Exact-MWIS baselines
for the 15-day rolling window (2026-04-09 to 2026-04-23).

Runs the same pipeline as the rolling harness (same top-k=50, same conflict
graph construction), collects SA metrics only.  Classical CPU, $0 cost.

Output:
    scripts/results/rolling_baselines_sa.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Path bootstrapping (must come before project imports)
# ---------------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
PACKAGE = ROOT / "q100_green_h2_commitment_v1"
SRC = PACKAGE / "src"

for _p in (ROOT, OUR_WORK, SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
from scripts.quantum_kernel.warmstart_harness import (
    run_warmstart_pipeline,
    DEFAULT_SA_ITERS,
    DEFAULT_TOP_K,
    _to_serializable,
)
from scripts.quantum_kernel.effective_kernel import (
    build_reference_sample,
    load_prices_for_day,
    reference_summary,
)
from scripts.quantum_kernel.mode_b_rolling import _build_day_budgets

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# 15 target dates: 2026-04-09 through 2026-04-23
DATES: list[str] = [f"2026-04-{d:02d}" for d in range(9, 24)]

REFERENCE = "chrono_114"
TOP_K = 50
SA_ITERS = 10000
SCORING = "unified"  # Fast path — no LP solve needed
SOLVER = "exact_milp"

# Budget defaults (same as mode_b_rolling)
INITIAL_TANK_KG = 2500.0
INITIAL_BATTERY_MWH = 10.0
CONTRACT_KG = 4500.0
TANK_CEILING_KG = 5000.0

OUTPUT_DIR = OUR_WORK / "results"
OUTPUT_PATH = OUTPUT_DIR / "rolling_baselines_sa.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_sa_day_record(
    pipeline_result: dict[str, Any],
    date_str: str,
    day_num: int,
) -> dict[str, Any]:
    """Extract per-day SA metrics from the pipeline result.

    Schema matches the existing ``rolling_day1_val.json`` pattern, enriched
    with convergence diagnostics.
    """
    mwis = pipeline_result.get("mwis", {}) or {}
    sa_warm = pipeline_result.get("sa_warm", {}) or {}
    sa_cold = pipeline_result.get("sa_cold", {}) or {}

    return {
        "day": day_num,
        "date": date_str,
        "n_nodes": mwis.get("n_nodes"),
        "n_edges": mwis.get("n_edges"),
        "exact_mwis": {
            "objective": mwis.get("objective"),
            "n_selected": mwis.get("n_selected"),
            "status": mwis.get("mwis_status"),
        },
        "greedy": {
            "objective": mwis.get("greedy_baseline_objective"),
            "n_selected": mwis.get("greedy_baseline_n_selected"),
        },
        "sa_cold": {
            "best_energy": sa_cold.get("best_energy"),
            "best_weight_sum": sa_cold.get("best_weight_sum"),
            "n_selected": sa_cold.get("n_selected"),
            "iterations_to_95pct": sa_cold.get("iterations_to_95pct"),
            "iterations_to_99pct": sa_cold.get("iterations_to_99pct"),
            "runtime_s": sa_cold.get("runtime_s"),
        },
        "sa_ws_exact": {
            "best_energy": sa_warm.get("best_energy"),
            "best_weight_sum": sa_warm.get("best_weight_sum"),
            "n_selected": sa_warm.get("n_selected"),
            "iterations_to_95pct": sa_warm.get("iterations_to_95pct"),
            "iterations_to_99pct": sa_warm.get("iterations_to_99pct"),
            "runtime_s": sa_warm.get("runtime_s"),
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    print(f"SA baselines: {len(DATES)} days")
    print(f"  Dates:     {DATES[0]} … {DATES[-1]}")
    print(f"  Reference: {REFERENCE}")
    print(f"  Top-K:     {TOP_K}")
    print(f"  SA iters:  {SA_ITERS}")
    print(f"  Scoring:   {SCORING}")
    print(f"  Solver:    {SOLVER}")
    print()

    started = time.perf_counter()

    for date_str in DATES:
        day_num = int(date_str.split("-")[2])

        print(f"── Day {day_num:02d}: {date_str} ──", flush=True)

        try:
            # 1. Load hour-ahead prices ─────────────────────────────────
            prices = load_prices_for_day(date_str)
            print(f"    prices: {len(prices)} hours", flush=True)

            # 2. Build chronological reference schedule (114 EL-on hrs) ─
            ref_sample = build_reference_sample(
                "chronological_fill", prices, target_on_hours=114,
            )
            ref_on = reference_summary(ref_sample)["n_el_on"]
            print(f"    ref: {ref_on} EL-on hours", flush=True)

            # 3. Budget dict ────────────────────────────────────────────
            budgets = _build_day_budgets(
                prices,
                INITIAL_TANK_KG,
                CONTRACT_KG,
                TANK_CEILING_KG,
                price_cap=None,
            )

            # 4. Run pipeline up to SA (no dispatch) ────────────────────
            pipeline_result = run_warmstart_pipeline(
                reference_sample=ref_sample,
                prices=prices,
                budgets=budgets,
                top_k=TOP_K,
                tsp_enabled=True,
                scoring=SCORING,
                day=date_str,
                dispatch="none",
                sa_params={"max_iterations": SA_ITERS},
                solver=SOLVER,
            )

            status = pipeline_result.get("status", "unknown")
            if status != "ok":
                print(f"    ✗ status={status}", flush=True)
                errors.append({
                    "date": date_str,
                    "day": day_num,
                    "error": f"pipeline status: {status}",
                })
                continue

            # 5. Extract SA metrics ─────────────────────────────────────
            day_record = _extract_sa_day_record(pipeline_result, date_str, day_num)
            results.append(day_record)

            sa_cold_energy = day_record["sa_cold"]["best_energy"]
            sa_warm_energy = day_record["sa_ws_exact"]["best_energy"]
            mwis_obj = day_record["exact_mwis"]["objective"]
            mwis_n = day_record["exact_mwis"]["n_selected"]
            print(
                f"    ✓ cold={sa_cold_energy:.6f}  "
                f"warm={sa_warm_energy:.6f}  "
                f"MWIS={mwis_obj:.6f} ({mwis_n} nodes)",
                flush=True,
            )

        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"    ✗ {exc}", flush=True)
            errors.append({
                "date": date_str,
                "day": day_num,
                "error": str(exc),
            })

    # ── Summary ────────────────────────────────────────────────────────
    elapsed = time.perf_counter() - started
    n_success = len(results)
    n_total = len(DATES)

    print()
    print(f"{'=' * 60}")
    print(f"Done: {n_success}/{n_total} days  ({elapsed:.0f}s / {elapsed / 60:.1f}min)")

    if errors:
        print(f"Errors: {len(errors)}")
        for e in errors:
            print(f"  {e['date']} day {e['day']}: {e['error'][:120]}")

    # ── Write output ───────────────────────────────────────────────────
    output: dict[str, Any] = {
        "meta": {
            "description": (
                "SA cold-start and SA warm-start-from-Exact-MWIS baselines "
                "for 15-day rolling window (2026-04-09 to 2026-04-23). "
                "Classical CPU — no AHS hardware."
            ),
            "dates": DATES,
            "reference": REFERENCE,
            "reference_on_hours": 114,
            "top_k": TOP_K,
            "sa_iters": SA_ITERS,
            "scoring": SCORING,
            "solver": SOLVER,
            "tsp_enabled": True,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runtime_s": round(elapsed, 1),
        },
        "per_day_results": results,
        "errors": errors,
        "n_success": n_success,
        "n_total": n_total,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_bytes = json.dumps(
        _to_serializable(output), indent=2, ensure_ascii=False,
    ).encode("utf-8")
    OUTPUT_PATH.write_bytes(json_bytes)

    print(f"\nOutput: {OUTPUT_PATH} ({len(json_bytes)} bytes)")
    return 0 if n_success > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
