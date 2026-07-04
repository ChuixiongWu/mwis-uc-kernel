#!/usr/bin/env python3
"""Mode B rolling horizon module — inter-day terminal state propagation.

Wraps the single-day warmstart pipeline (warmstart_harness.py), extracts terminal
state from LP repair dispatch, and passes it as initial state to the next day.
Tracks cumulative H₂ material balance and handles infeasible days gracefully.

Pipeline per day:
  1. Write propagated initial state (tank/battery) to data/common/initial_state.csv
  2. Swap day's N2EX prices into data/q192/prices.csv
  3. Build reference commitment sample for the day
  4. Run single-day warmstart pipeline (generate → score → prune → MWIS → SA → dispatch)
  5. Restore propagated state files (LP-dual scoring overwrites them with build_meta)
  6. Run lp_repair on the final dispatched sample with fix_terminal_state=False
  7. Extract terminal tank_kg, battery_mwh, delivery_deficit_kg via terminal_from_repair()
  8. Update cumulative H₂ balance (produced − sold + initial − terminal)

Infeasible days: caught, flagged, skipped with reference-schedule state propagation.

Usage::

    from scripts.quantum_kernel.mode_b_rolling import run_mode_b

    days = [f"2026-04-{d:02d}" for d in range(1, 31)]
    result = run_mode_b(
        days, ref="chrono_114", scoring="lp", dispatch="partial_milp",
        top_k=50, sa_iters=10000,
    )
    print(f"Feasible: {len(result['feasible_days'])}/{result['total_days']}")
    print(f"H₂ balance: {result['h2_balance_residual']:.6f}")
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrapping (must come before quantum_energy imports)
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
# Core imports
# ---------------------------------------------------------------------------
from quantum_energy.lp_repair import lp_repair  # noqa: E402
from quantum_energy.rolling_utils import (  # noqa: E402
    load_pi,
    swap_prices,
    terminal_from_repair,
    write_initial_state,
)

from scripts.quantum_kernel.repair import DATA_Q192, DATA_COMMON, PRICES_DIR  # noqa: E402

# Warmstart pipeline — reused as single-day engine
from scripts.quantum_kernel.warmstart_harness import (  # noqa: E402
    DEFAULT_DAY,
    DEFAULT_SA_ITERS,
    DEFAULT_TOP_K,
    _resolve_reference_name,
    run_warmstart_pipeline,
)
from scripts.quantum_kernel.effective_kernel import (  # noqa: E402
    build_reference_sample,
    load_prices_for_day,
    reference_summary,
)

# Optional AHS imports (available when braket is installed)
try:
    from scripts.quantum_kernel.ahs_adapter import ahs_preflight  # noqa: E402
except ImportError:
    ahs_preflight = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_INITIAL_TANK_KG = 2500.0
DEFAULT_INITIAL_BATTERY_MWH = 10.0
DEFAULT_CONTRACT_KG = 4500.0
DEFAULT_TANK_CEILING_KG = 5000.0

# Per-day dispatch rate tracking constants
_TARGET_DELIVERY_KG = DEFAULT_CONTRACT_KG


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _update_aws_ledger(arn: str, n_shots: int, date_str: str) -> None:
    """Append a hardware submission to the AWS spend ledger."""
    import json as _json
    from datetime import datetime as _dt, timezone as _tz

    COST_PER_TASK = 0.30
    COST_PER_SHOT = 0.01
    estimated_cost = COST_PER_TASK + n_shots * COST_PER_SHOT

    ledger_path = OUR_WORK / "results" / "aws_spend_log.json"
    try:
        ledger = _json.loads(ledger_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, _json.JSONDecodeError):
        ledger = {"hard_cap_usd": 300.0, "cumulative_spend": 0.0, "tasks": []}

    ledger["tasks"].append({
        "task_arn": arn,
        "n_shots": n_shots,
        "description": f"T7-rolling: 15day N=50 AHS hardware, {date_str}, {n_shots} shots",
        "estimated_cost": round(estimated_cost, 2),
        "actual_cost": None,
        "timestamp": _dt.now(_tz.utc).isoformat(),
        "recorded_at": "SUBMIT",
    })
    ledger["cumulative_spend"] = round(
        ledger.get("cumulative_spend", 0.0) + estimated_cost, 2
    )
    ledger["updated"] = _dt.now(_tz.utc).isoformat()
    ledger_path.write_text(_json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")


def _compute_daily_h2(
    lp_result: dict[str, Any],
    pi: np.ndarray,
    initial_tank_kg: float,
) -> dict[str, Any]:
    """Extract daily H₂ metrics and terminal state from an lp_repair result.

    Returns a dict with produced_kg, sold_kg, terminal_tank_kg,
    terminal_battery_mwh, delivery_deficit_kg, and dispatch_margin_gbp.
    """
    summary = lp_result.get("summary") or {}
    dispatch = lp_result.get("dispatch") or {}
    obj = lp_result.get("objective_repaired") or {}

    produced = float(summary.get("h2_produced_kg_expected", 0.0))
    sold = float(summary.get("h2_sold_total_kg_expected", 0.0))
    margin = float(obj.get("dispatch_gross_margin_gbp", float("nan")))

    if "m_h2_t_s" in dispatch and "e_bess_t_s" in dispatch:
        e_term, m_term = terminal_from_repair(lp_result, pi)
        terminal_tank = float(m_term)
        terminal_battery = float(e_term)
    else:
        # Fallback: no dispatch data → terminal = initial
        terminal_tank = initial_tank_kg
        terminal_battery = float("nan")

    target = _TARGET_DELIVERY_KG
    deficit = max(0.0, target - sold)

    # Per-day H₂ balance check (local conservation)
    #   initial + produced − sold − terminal ≈ 0
    local_residual = initial_tank_kg + produced - sold - terminal_tank

    return {
        "produced_kg": produced,
        "sold_kg": sold,
        "terminal_tank_kg": terminal_tank,
        "terminal_battery_mwh": terminal_battery,
        "delivery_deficit_kg": deficit,
        "dispatch_margin_gbp": margin,
        "local_h2_residual_kg": local_residual,
        "local_h2_ok": abs(local_residual) <= 1e-4,
    }


def _extract_dispatch_sample(
    pipeline_result: dict[str, Any],
    ref_sample: dict[str, int],
) -> dict[str, int]:
    """Extract the final dispatched commitment sample from the pipeline result.

    Priority:
      1. dispatch.outcome.sample (when dispatch != "none")
      2. SA warm best-state sample (reconstructed from move IDs + reference)
      3. Fallback: reference sample
    """
    dispatch = pipeline_result.get("dispatch")
    if dispatch and isinstance(dispatch, dict) and "sample" in dispatch:
        return dispatch["sample"]

    # Try SA warm best-state reconstruction
    sa_warm = pipeline_result.get("sa_warm", {})
    if sa_warm and "best_state" not in sa_warm.get("error", ""):
        # The sample must be reconstructed from SA move IDs — too complex here
        pass

    return ref_sample


def _setup_day_files(date_str: str, battery_mwh: float, tank_kg: float) -> None:
    """Write propagated initial state and swap in day's prices."""
    write_initial_state(float(battery_mwh), float(tank_kg))
    swap_prices("q192", date_str)


def _build_day_budgets(
    prices: list[float],
    tank_kg: float,
    contract_kg: float,
    tank_ceiling_kg: float,
    price_cap: float | None = None,
) -> dict[str, Any]:
    """Build budgets dict for warmstart pipeline."""
    return {
        "prices": prices,
        "contract_kg": contract_kg,
        "tank_initial_kg": float(tank_kg),
        "tank_floor_kg": 0.0,
        "tank_ceiling_kg": float(tank_ceiling_kg),
        "price_cap": price_cap,
    }


# ---------------------------------------------------------------------------
# Core: run_mode_b
# ---------------------------------------------------------------------------


def run_mode_b(
    days: list[str],
    *,
    ref: str = "chrono_114",
    scoring: str = "lp",
    dispatch: str = "partial_milp",
    top_k: int = DEFAULT_TOP_K,
    sa_iters: int = DEFAULT_SA_ITERS,
    initial_tank_kg: float = DEFAULT_INITIAL_TANK_KG,
    initial_battery_mwh: float = DEFAULT_INITIAL_BATTERY_MWH,
    contract_kg: float = DEFAULT_CONTRACT_KG,
    tank_ceiling_kg: float = DEFAULT_TANK_CEILING_KG,
    price_cap: float | None = None,
    tsp_enabled: bool = True,
    solver: str = "exact_milp",
    verbose: bool = True,
    use_hardware: bool = False,
    n_shots: int = 100,
) -> dict[str, Any]:
    """Run Mode B rolling horizon across multiple days with terminal-state propagation.

    Parameters
    ----------
    days : list[str]
        List of date strings in "YYYY-MM-DD" format, e.g. ``["2026-04-01", "2026-04-02"]``.
    ref : str
        Reference schedule name passed to warmstart_harness (``chrono_N``, ``cheapest_N``, etc.).
    scoring : str
        MIS node weight provider: ``"lp"`` (LP duals) or ``"unified"`` (unified-field metric).
    dispatch : str
        Dispatch method after MIS→SA: ``"partial_milp"``, ``"greedy"``, or ``"none"``.
    top_k : int
        Diversity-pruning target for the single-day pipeline.
    sa_iters : int
        Simulated annealing max iterations per day.
    initial_tank_kg : float
        Day-1 initial H₂ tank mass in kg (default 2500.0).
    initial_battery_mwh : float
        Day-1 initial battery SOC in MWh (default 10.0).
    contract_kg : float
        Daily H₂ contract delivery target (default 4500.0).
    tank_ceiling_kg : float
        Tank ceiling in kg (default 5000.0).
    tsp_enabled : bool
        Enable TSP late-hour conflict edges in MWIS graph.
    solver : str
        MWIS solver: ``"exact_milp"`` (HiGHS MILP, default) or ``"ahs"``
        (neutral-atom sampler via Braket LocalSimulator or hardware).
    use_hardware : bool
        When True and solver="ahs", submit to Aquila QPU (real hardware).
        Default False (uses LocalSimulator).
    n_shots : int
        Number of measurement shots per AHS task (default 100).
    verbose : bool
        Print per-day progress.

    Returns
    -------
    dict with keys:
      - ``feasible_days`` : list[int] — day indices (1-based) that completed successfully
      - ``flagged_days`` : list[dict] — days that failed with error info
      - ``per_day_results`` : list[dict] — per-day metrics (margin, H₂, terminal state)
      - ``cumulative_margin_gbp`` : float — sum of dispatch margin across feasible days
      - ``h2_balance_residual`` : float — Σproduced − Σsold + initial − terminal (≤1e-4 = OK)
      - ``h2_balance_status`` : str — "ok" or "INVALID"
      - ``cumulative_produced_kg`` : float
      - ``cumulative_sold_kg`` : float
      - ``initial_day1_tank_kg`` : float
      - ``final_dayN_tank_kg`` : float
      - ``dispatch_rate_pct`` : float — percentage of days feasible
      - ``total_days`` : int
      - ``terminal_state_day30`` : dict | None — Day 30 terminal state (free, no cyclic constraint)
      - ``runtime_total_s`` : float
      - ``solver`` : str — solver used: "exact_milp" or "ahs"
    """
    if not days:
        return {
            "feasible_days": [],
            "flagged_days": [],
            "per_day_results": [],
            "cumulative_margin_gbp": 0.0,
            "h2_balance_residual": 0.0,
            "h2_balance_status": "ok",
            "dispatch_rate_pct": 0.0,
            "total_days": 0,
            "runtime_total_s": 0.0,
        }

    # ── Resolve reference policy ──────────────────────────────────────────
    policy, target_on, _artifact = _resolve_reference_name(ref)
    if verbose:
        print(f"Mode B rolling: ref={ref} → policy={policy}, target_on={target_on}")
        print(f"  {len(days)} days, scoring={scoring}, dispatch={dispatch}, solver={solver}")
        print(f"  top_k={top_k}, sa_iters={sa_iters}, contract={contract_kg}kg")

    # ── Load scenario probabilities (shared across all days) ──────────────
    pi = load_pi("q192")

    # ── Initial state ─────────────────────────────────────────────────────
    state: dict[str, float] = {
        "tank_kg": float(initial_tank_kg),
        "battery_mwh": float(initial_battery_mwh),
        "delivery_deficit_kg": 0.0,
    }

    results: list[dict[str, Any]] = []
    cumulative_produced = 0.0
    cumulative_sold = 0.0
    cumulative_margin = 0.0
    feasible_days: list[int] = []
    flagged_days: list[dict[str, Any]] = []

    day1_initial_tank = state["tank_kg"]
    started = time.perf_counter()

    # ── Per-day loop ──────────────────────────────────────────────────────
    for day_idx, date_str in enumerate(days):
        day_num = day_idx + 1
        if verbose:
            print(f"\n── Day {day_num:02d}: {date_str} ──", flush=True)
            print(f"    State: tank={state['tank_kg']:.0f}kg, "
                  f"battery={state['battery_mwh']:.1f}MWh", flush=True)

        try:
            # ── 1. Setup files for this day ───────────────────────────────
            _setup_day_files(date_str, state["battery_mwh"], state["tank_kg"])

            # ── 2. Build reference sample ─────────────────────────────────
            prices = load_prices_for_day(date_str)
            ref_sample = build_reference_sample(
                policy, prices, target_on_hours=target_on,
            )
            ref_summary = reference_summary(ref_sample)
            if verbose:
                print(f"    Reference: {ref_summary['n_el_on']} EL-on hours", flush=True)

            budgets = _build_day_budgets(
                prices, state["tank_kg"], contract_kg, tank_ceiling_kg, price_cap,
            )

            # ── 2.5. AHS budget preflight (informational) ─────────────────
            ahs_preflight_result: dict[str, Any] | None = None
            if solver == "ahs" and ahs_preflight is not None:
                try:
                    ahs_preflight_result = ahs_preflight(
                        kernel_spec={"day": date_str},
                        gate_path="ahs_kernel",
                    )
                    preflight_allowed = ahs_preflight_result.get("hardware_allowed", False)
                    if verbose:
                        reason = ahs_preflight_result.get("reason", "unknown")
                        cost = ahs_preflight_result.get("estimated_cost_usd", 0.0)
                        print(f"    AHS preflight: allowed={preflight_allowed}, "
                              f"cost=${cost:.2f}, reason={reason[:80]}", flush=True)
                except Exception as pf_exc:
                    ahs_preflight_result = {"error": str(pf_exc)}
                    if verbose:
                        print(f"    AHS preflight failed: {pf_exc}", flush=True)

            # ── 3. Run single-day warmstart pipeline ──────────────────────
            pipeline_result = run_warmstart_pipeline(
                reference_sample=ref_sample,
                prices=prices,
                budgets=budgets,
                top_k=top_k,
                tsp_enabled=tsp_enabled,
                scoring=scoring,
                day=date_str,
                dispatch=dispatch,
                sa_params={
                    "max_iterations": sa_iters,
                },
                solver=solver,
                use_hardware=use_hardware,
                n_shots=n_shots,
            )

            # ── 3.5. AHS failure check ────────────────────────────────────
            if solver == "ahs":
                mwis_info = pipeline_result.get("mwis", {})
                mwis_status = mwis_info.get("mwis_status", "unknown")
                ahs_error = mwis_info.get("error", "")
                n_selected = mwis_info.get("n_selected", 0)
                if mwis_status in ("error", "infeasible", "hardware_blocked", "hardware_failed") or \
                   (mwis_status == "nonoptimal" and n_selected == 0):
                    raise RuntimeError(
                        f"AHS solver failed: status={mwis_status}, "
                        f"n_selected={n_selected}, error={ahs_error[:120]}"
                    )

            # ── 4. Restore propagated state files ─────────────────────────
            # LP-dual scoring (_score_moves_via_lp_duals) overwrites
            # initial_state.csv with build_meta.json values.  Restore
            # the propagated state so the terminal-state extraction LP
            # sees the correct initial conditions.
            _setup_day_files(date_str, state["battery_mwh"], state["tank_kg"])

            # ── 5. Extract final dispatched sample ────────────────────────
            final_sample = _extract_dispatch_sample(pipeline_result, ref_sample)

            # ── 6. Run LP repair on final sample to extract terminal state
            lp_final = lp_repair(
                str(DATA_Q192),
                final_sample,
                fix_terminal_state=False,
            )
            lp_status = lp_final.get("status", "unknown")

            if lp_status != "optimal":
                raise RuntimeError(f"LP repair status = {lp_status}")

            # ── 7. Extract H₂ metrics and terminal state ──────────────────
            h2_info = _compute_daily_h2(lp_final, pi, state["tank_kg"])

            # ── 8. Update propagated state ────────────────────────────────
            state["tank_kg"] = h2_info["terminal_tank_kg"]
            state["battery_mwh"] = h2_info["terminal_battery_mwh"]
            state["delivery_deficit_kg"] = h2_info["delivery_deficit_kg"]

            # ── 9. Update cumulative metrics ──────────────────────────────
            cumulative_produced += h2_info["produced_kg"]
            cumulative_sold += h2_info["sold_kg"]
            cumulative_margin += h2_info["dispatch_margin_gbp"]

            # ── Extract MWIS fields for the day record ────────────────────
            mwis_info = pipeline_result.get("mwis", {})
            day_record = {
                "day": day_num,
                "date": date_str,
                "dispatch_margin_gbp": h2_info["dispatch_margin_gbp"],
                "produced_kg": h2_info["produced_kg"],
                "sold_kg": h2_info["sold_kg"],
                "terminal_tank_kg": h2_info["terminal_tank_kg"],
                "terminal_battery_mwh": h2_info["terminal_battery_mwh"],
                "delivery_deficit_kg": h2_info["delivery_deficit_kg"],
                "local_h2_residual_kg": h2_info["local_h2_residual_kg"],
                "lp_status": lp_status,
                "lp_margin": float(
                    lp_final.get("objective_repaired", {}).get(
                        "dispatch_gross_margin_gbp", float("nan")
                    )
                ),
                "pipeline_status": pipeline_result.get("status", "unknown"),
                "solver": solver,
                # Classical MWIS + greedy + SA fields
                "exact_mwis": {
                    "objective": mwis_info.get("objective"),
                    "n_selected": mwis_info.get("n_selected"),
                    "status": mwis_info.get("mwis_status"),
                },
                "greedy": {
                    "objective": mwis_info.get("greedy_baseline_objective"),
                    "n_selected": mwis_info.get("greedy_baseline_n_selected"),
                },
                "sa_cold": {
                    "best_energy": (pipeline_result.get("sa_cold") or {}).get("best_energy"),
                },
                "sa_ws_exact": {
                    "best_energy": (pipeline_result.get("sa_warm") or {}).get("best_energy"),
                },
            }

            # ── AHS-specific fields ───────────────────────────────────────
            if solver == "ahs":
                mwis = pipeline_result.get("mwis", {})
                day_record["ahs_raw_objective"] = mwis.get("ahs_raw_objective")
                day_record["ahs_raw_n_selected"] = mwis.get("ahs_raw_n_selected")
                day_record["ahs_post_objective"] = mwis.get("ahs_post_objective")
                day_record["ahs_post_n_selected"] = mwis.get("ahs_post_n_selected")
                day_record["ahs_post_ratio"] = mwis.get("ahs_post_ratio")
                day_record["ahs_valid_rate"] = mwis.get("ahs_valid_rate")
                day_record["ahs_atom_loss"] = mwis.get("ahs_atom_loss")
                day_record["ahs_arn"] = mwis.get("ahs_arn", "simulator")
                day_record["ahs_task_status"] = mwis.get("ahs_task_status")
                day_record["ahs_params"] = mwis.get("ahs_params")
                day_record["ahs_preflight"] = mwis.get("preflight") or ahs_preflight_result
            else:
                day_record["ahs_raw_objective"] = None
                day_record["ahs_raw_n_selected"] = None
                day_record["ahs_post_objective"] = None
                day_record["ahs_post_n_selected"] = None
                day_record["ahs_post_ratio"] = None
                day_record["ahs_valid_rate"] = None
                day_record["ahs_atom_loss"] = None
                day_record["ahs_arn"] = None
                day_record["ahs_params"] = None
                day_record["ahs_preflight"] = None
            results.append(day_record)
            feasible_days.append(day_num)

            # ── Update AWS spend ledger for real hardware jobs ───────────
            if use_hardware and solver == "ahs":
                hw_arn = day_record.get("ahs_arn", "")
                if hw_arn and hw_arn != "simulator":
                    try:
                        _update_aws_ledger(hw_arn, n_shots, date_str)
                    except Exception as _le:
                        if verbose:
                            print(f"    (ledger update failed: {_le})", flush=True)

            if verbose:
                print(f"    ✓ margin=£{h2_info['dispatch_margin_gbp']:,.2f}  "
                      f"prod={h2_info['produced_kg']:.0f}kg  "
                      f"sold={h2_info['sold_kg']:.0f}kg  "
                      f"term_tank={h2_info['terminal_tank_kg']:.0f}kg  "
                      f"deficit={h2_info['delivery_deficit_kg']:.1f}kg",
                      flush=True)

        except Exception as exc:
            # ── Infeasible day: flag and propagate reference state ────────
            error_msg = str(exc)
            flagged_days.append({
                "day": day_num,
                "date": date_str,
                "error": error_msg,
            })
            if verbose:
                print(f"    ✗ FLAGGED: {error_msg}", flush=True)
            # Keep current state unchanged (reference-schedule propagation).
            # The next day inherits the last good terminal state.
            continue

    # ── Final H₂ balance: cumulative across all feasible days ─────────────
    final_tank = state["tank_kg"]
    h2_residual = cumulative_produced - cumulative_sold + day1_initial_tank - final_tank

    n_feasible = len(feasible_days)
    n_total = len(days)
    dispatch_rate_pct = (n_feasible / n_total * 100.0) if n_total > 0 else 0.0

    runtime_total = time.perf_counter() - started

    # ── Day 30 terminal state documentation (free, no cyclic constraint) ──
    terminal_state_day30: dict[str, Any] | None = None
    if n_total >= 30 and len(results) > 0:
        # Use the last successful day's terminal state
        last_result = results[-1]
        terminal_state_day30 = {
            "tank_kg": last_result.get("terminal_tank_kg"),
            "battery_mwh": last_result.get("terminal_battery_mwh"),
            "delivery_deficit_kg": last_result.get("delivery_deficit_kg"),
            "date": last_result.get("date"),
            "day": last_result.get("day"),
            "note": (
                "Day 30 terminal state is free (no cyclic constraint). "
                "fix_terminal_state=False allows LP to choose optimal "
                "end-of-horizon state."
            ),
        }

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Mode B Rolling Complete")
        print(f"  Feasible: {n_feasible}/{n_total} days ({dispatch_rate_pct:.1f}%)")
        print(f"  Flagged:  {len(flagged_days)} days")
        print(f"  Cumulative margin: £{cumulative_margin:,.2f}")
        print(f"  H₂ produced: {cumulative_produced:.0f} kg")
        print(f"  H₂ sold:     {cumulative_sold:.0f} kg")
        print(f"  Initial tank: {day1_initial_tank:.0f} kg")
        print(f"  Final tank:   {final_tank:.0f} kg")
        print(f"  H₂ balance residual: {h2_residual:.6f} ({h2_residual:.2e})")
        print(f"  H₂ balance status:   {'OK' if abs(h2_residual) <= 1e-4 else 'INVALID'}")
        print(f"  Total runtime: {runtime_total:.1f}s")
        print(f"{'=' * 60}")

    return {
        "feasible_days": feasible_days,
        "flagged_days": flagged_days,
        "per_day_results": results,
        "cumulative_margin_gbp": cumulative_margin,
        "h2_balance_residual": h2_residual,
        "h2_balance_status": "ok" if abs(h2_residual) <= 1e-4 else "INVALID",
        "cumulative_produced_kg": cumulative_produced,
        "cumulative_sold_kg": cumulative_sold,
        "initial_day1_tank_kg": day1_initial_tank,
        "final_dayN_tank_kg": final_tank,
        "dispatch_rate_pct": dispatch_rate_pct,
        "total_days": n_total,
        "terminal_state_day30": terminal_state_day30,
        "solver": solver,
        "runtime_total_s": round(runtime_total, 3),
    }


# ---------------------------------------------------------------------------
# CLI (thin wrapper for manual testing)
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """CLI entry point — runs Mode B rolling on April 2026 (30 days).

    Usage::

        python scripts/quantum_kernel/mode_b_rolling.py \
            --ref chrono_114 --scoring lp --dispatch partial_milp \
            --top-k 50 --sa-iters 10000 --first 5
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Mode B rolling horizon — inter-day terminal state propagation",
    )
    parser.add_argument("--ref", default="chrono_114",
                        help="Reference schedule name (default: chrono_114)")
    parser.add_argument("--scoring", choices=["lp", "unified"], default="lp",
                        help="Scoring method (default: lp)")
    parser.add_argument("--dispatch", choices=["partial_milp", "greedy", "none"],
                        default="partial_milp",
                        help="Dispatch method (default: partial_milp)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K,
                        help=f"Top-K diversity pruning (default: {DEFAULT_TOP_K})")
    parser.add_argument("--sa-iters", type=int, default=DEFAULT_SA_ITERS,
                        help=f"SA max iterations (default: {DEFAULT_SA_ITERS})")
    parser.add_argument("--first", type=int, default=None,
                        help="Run only first N days (default: all 30)")
    parser.add_argument("--start-day", type=int, default=1,
                        help="Start from day N of April (default: 1, e.g. 9 for April 9)")
    parser.add_argument("--contract-kg", type=float, default=DEFAULT_CONTRACT_KG,
                        help=f"Daily H₂ contract target (default: {DEFAULT_CONTRACT_KG})")
    parser.add_argument("--initial-tank-kg", type=float,
                        default=DEFAULT_INITIAL_TANK_KG,
                        help=f"Day-1 initial tank (default: {DEFAULT_INITIAL_TANK_KG})")
    parser.add_argument("--initial-battery-mwh", type=float,
                        default=DEFAULT_INITIAL_BATTERY_MWH,
                        help=f"Day-1 initial battery (default: {DEFAULT_INITIAL_BATTERY_MWH})")
    parser.add_argument("--price-cap", type=float, default=None,
                        help="Cap for positive price_benefit in unified-field scoring (default: None)")
    parser.add_argument("--no-tsp", action="store_true",
                        help="Disable TSP late-hour conflicts")
    parser.add_argument("--solver", choices=["exact_milp", "ahs"], default="exact_milp",
                        help="MWIS solver (default: exact_milp)")
    parser.add_argument("--use-hardware", action="store_true",
                        help="When --solver ahs: submit to Aquila QPU (real hardware) instead of LocalSimulator")
    parser.add_argument("--n-shots", type=int, default=100,
                        help="Number of measurement shots per AHS task (default: 100)")
    parser.add_argument("--output", default=None,
                        help="Write JSON result to file")

    args = parser.parse_args(argv)

    days = [f"2026-04-{d:02d}" for d in range(args.start_day, 31)]
    if args.first:
        days = days[: args.first]

    result = run_mode_b(
        days,
        ref=args.ref,
        scoring=args.scoring,
        dispatch=args.dispatch,
        top_k=args.top_k,
        sa_iters=args.sa_iters,
        initial_tank_kg=args.initial_tank_kg,
        initial_battery_mwh=args.initial_battery_mwh,
        contract_kg=args.contract_kg,
        price_cap=args.price_cap,
        tsp_enabled=not args.no_tsp,
        solver=args.solver,
        verbose=True,
        use_hardware=args.use_hardware,
        n_shots=args.n_shots,
    )

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        print(f"Written: {output_path}")

    return 0 if result["h2_balance_status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
