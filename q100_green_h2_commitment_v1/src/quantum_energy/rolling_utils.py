"""Rolling-horizon helpers (standalone package)."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRICE_DIR = ROOT / "april_quantum_handoff" / "prices"
INITIAL_STATE = ROOT / "data" / "common" / "initial_state.csv"
BACKUP_INITIAL = ROOT / "outputs" / "_backup_initial_state.csv"
BACKUP_PRICES = ROOT / "outputs" / "_backup_prices.csv"


def case_dir(case: str) -> Path:
    return ROOT / "data" / case


def price_src(date_str: str) -> Path:
    return PRICE_DIR / f"prices_n2ex_{date_str}.csv"


def swap_prices(case: str, date_str: str) -> None:
    src = price_src(date_str)
    if not src.exists():
        raise FileNotFoundError(f"Missing price file: {src}")
    shutil.copy2(src, case_dir(case) / "prices.csv")


def backup_data(case: str) -> None:
    shutil.copy2(case_dir(case) / "prices.csv", BACKUP_PRICES)
    shutil.copy2(INITIAL_STATE, BACKUP_INITIAL)


def restore_data(case: str) -> None:
    if BACKUP_PRICES.exists():
        shutil.copy2(BACKUP_PRICES, case_dir(case) / "prices.csv")
    if BACKUP_INITIAL.exists():
        shutil.copy2(BACKUP_INITIAL, INITIAL_STATE)


def write_initial_state(soc_mwh: float, h2_kg: float) -> None:
    soc = float(max(2.0, min(20.0, soc_mwh)))
    h2 = float(max(500.0, min(5000.0, h2_kg)))
    INITIAL_STATE.write_text(
        "parameter,value,unit\n"
        f"battery_soc_initial_mwh,{soc},MWh\n"
        f"battery_soc_terminal_mwh,{soc},MWh\n"
        f"h2_tank_initial_kg,{h2},kg\n"
        f"h2_tank_terminal_kg,{h2},kg\n",
        encoding="utf-8",
    )


def load_pi(case: str) -> np.ndarray:
    with (case_dir(case) / "scenarios.csv").open(newline="", encoding="utf-8") as f:
        return np.array([float(r["probability"]) for r in csv.DictReader(f)])


def terminal_from_repair(result: dict[str, Any], pi: np.ndarray) -> tuple[float, float]:
    disp = result["dispatch"]
    e = float((np.asarray(disp["e_bess_t_s"])[-1] * pi).sum())
    m = float((np.asarray(disp["m_h2_t_s"])[-1] * pi).sum())
    return e, m


def u_prev_from_sample(sample: dict[str, int], n_el: int, n_fc: int, hour: int = 23) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in range(n_el):
        out[f"u_EL_{i}"] = int(sample.get(f"u_EL_{i}_{hour}", 0))
    for j in range(n_fc):
        out[f"u_FC_{j}"] = int(sample.get(f"u_FC_{j}_{hour}", 0))
    return out


def select_best_lp_sample(
    sampleset: Any,
    case_dir: Path,
    *,
    fix_terminal_state: bool,
    delivery_min_kg: float | None = None,
    delivery_max_kg: float | None = None,
) -> tuple[dict[str, int], dict[str, Any], float, int]:
    """Pick the SA read with highest LP dispatch gross margin.

    Hybrid Route B evaluates profit only after LP repair; the commitment QUBO
    is a surrogate, so min-energy ≠ max-profit.
    """
    from .lp_repair import lp_repair

    best_sample: dict[str, int] | None = None
    best_result: dict[str, Any] | None = None
    best_energy = float("inf")
    best_profit = float("-inf")
    n_feasible = 0

    for record in sampleset.record:
        sample = {
            str(var): int(record.sample[i]) for i, var in enumerate(sampleset.variables)
        }
        result = lp_repair(
            case_dir,
            sample,
            fix_terminal_state=fix_terminal_state,
            delivery_min_kg=delivery_min_kg,
            delivery_max_kg=delivery_max_kg,
        )
        if result["status"] != "optimal":
            continue
        n_feasible += 1
        profit = float(
            result["objective_repaired"].get(
                "dispatch_gross_margin_gbp",
                result["objective_repaired"]["net_profit_gbp"],
            )
        )
        energy = float(record.energy)
        if profit > best_profit:
            best_profit = profit
            best_sample = sample
            best_result = result
            best_energy = energy

    if best_sample is None or best_result is None:
        raise RuntimeError("No LP-feasible sample among SA reads")

    return best_sample, best_result, best_energy, n_feasible


def summary_from_repair(repair_result: dict[str, Any]) -> dict[str, Any]:
    if repair_result["status"] != "optimal":
        return {"status": repair_result["status"]}
    obj = repair_result["objective_repaired"]
    viol = repair_result["violations_after_repair"]
    operational = repair_result.get("summary", {})
    return {
        "status": "optimal",
        "dispatch_gross_margin_gbp": float(
            obj.get("dispatch_gross_margin_gbp", obj["net_profit_gbp"])
        ),
        "net_profit_gbp": float(obj["net_profit_gbp"]),  # legacy compatibility
        "market_revenue_gbp": float(obj.get("market_revenue_gbp", -obj.get("market_cost_gbp", 0))),
        "h2_revenue_gbp": float(obj["h2_revenue_gbp"]),
        "startup_cost_gbp": float(obj["startup_cost_gbp"]),
        "electricity_import_cost_gbp": float(obj.get("electricity_import_cost_gbp", 0.0)),
        "electricity_export_revenue_gbp": float(obj.get("electricity_export_revenue_gbp", 0.0)),
        "grid_export_cost_gbp": float(obj.get("grid_export_cost_gbp", 0.0)),
        "imbalance_cost_gbp": float(obj.get("imbalance_cost_gbp", 0.0)),
        "bess_degradation_cost_gbp": float(obj.get("bess_degradation_cost_gbp", 0.0)),
        "el_variable_degradation_cost_gbp": float(
            obj.get("el_variable_degradation_cost_gbp", 0.0)
        ),
        "fc_variable_cost_gbp": float(obj.get("fc_variable_cost_gbp", 0.0)),
        "h2_auxiliary_cost_gbp": float(obj.get("h2_auxiliary_cost_gbp", 0.0)),
        "economic_assumption_scenario": str(
            obj.get("economic_assumption_scenario", "legacy")
        ),
        "h2_produced_kg": float(operational.get("h2_produced_kg_expected", 0.0)),
        "h2_sold_kg": float(operational.get("h2_sold_total_kg_expected", 0.0)),
        "grid_import_mwh": float(operational.get("grid_import_mwh_expected", 0.0)),
        "grid_export_mwh": float(operational.get("grid_export_mwh_expected", 0.0)),
        "bess_charge_mwh": float(operational.get("bess_charge_mwh_expected", 0.0)),
        "bess_discharge_mwh": float(operational.get("bess_discharge_mwh_expected", 0.0)),
        "fc_generation_mwh": float(operational.get("fc_generation_mwh_expected", 0.0)),
        "C7_max_equality": float(viol["C7"]["max_equality_residual"]),
        "C8_max_inequality": float(viol["C8"]["max_inequality_violation"]),
    }


def rolling_root(case: str) -> Path:
    return ROOT / "outputs" / "april_rolling" / case


def save_day(case: str, date_str: str, payload: dict[str, Any]) -> Path:
    out_dir = rolling_root(case) / date_str
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "results.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_state(case: str) -> dict[str, Any]:
    path = rolling_root(case) / "current_state.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "battery_soc_initial_mwh": 10.0,
        "h2_tank_initial_kg": 2500.0,
        "last_completed_day": None,
        "last_u_prev": {},
    }


def save_state(case: str, state: dict[str, Any]) -> None:
    path = rolling_root(case) / "current_state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def h2_balance_audit(
    *,
    initial_h2_kg: float,
    summary: dict[str, Any],
    terminal_h2_kg: float,
    tolerance: float = 1e-4,
) -> dict[str, Any]:
    produced = float(summary.get("h2_produced_kg_expected", 0.0))
    consumed = float(summary.get("h2_consumed_by_fc_kg_expected", 0.0))
    sold = float(summary.get("h2_sold_total_kg_expected", 0.0))
    residual = float(initial_h2_kg + produced - consumed - sold - terminal_h2_kg)
    return {
        "initial_h2_kg": float(initial_h2_kg),
        "h2_produced_kg": produced,
        "h2_consumed_by_fc_kg": consumed,
        "h2_contract_sold_kg": sold,
        "h2_spot_sold_kg": 0.0,
        "h2_total_sold_kg": sold,
        "final_h2_kg": float(terminal_h2_kg),
        "h2_balance_residual_kg": residual,
        "h2_balance_status": "ok" if abs(residual) <= tolerance else "INVALID_H2_BALANCE",
    }


def delivery_bounds_for_day(
    *,
    day_index: int,
    end_day: int,
    delivered_so_far_kg: float,
    monthly_contract_kg: float,
    daily_min_kg: float,
    daily_max_kg: float,
) -> tuple[float, float]:
    """Return no-spot daily H2 delivery bounds that preserve monthly feasibility."""
    days_left_after_today = max(0, int(end_day) - int(day_index))
    remaining = max(0.0, float(monthly_contract_kg) - float(delivered_so_far_kg))
    lower = max(float(daily_min_kg), remaining - float(daily_max_kg) * days_left_after_today)
    upper = min(float(daily_max_kg), remaining - float(daily_min_kg) * days_left_after_today)
    lower = max(0.0, lower)
    upper = max(lower, upper)
    return lower, upper
