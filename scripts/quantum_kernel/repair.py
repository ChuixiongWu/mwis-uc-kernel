#!/usr/bin/env python3
"""Stitch a single King-kernel exact solution into q192 and run LP repair.

This is intentionally a diagnostic bridge, not a final partial-MILP repairer.
The current policy is conservative: selected King nodes become EL commitments;
    all other EL/FC commitment variables are controlled by an explicit periphery
    policy.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Iterable

import numpy as np


THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
PACKAGE = ROOT / "q100_green_h2_commitment_v1"
SRC = PACKAGE / "src"
for path in (ROOT, OUR_WORK, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from quantum_energy.lp_repair import lp_repair  # noqa: E402


DATA_Q192 = PACKAGE / "data" / "q192"
DATA_COMMON = PACKAGE / "data" / "common"
PRICES_DIR = PACKAGE / "april_quantum_handoff" / "prices"
STABLE = PACKAGE / "april_quantum_handoff" / "stable_proxy_daily"


def parse_king_node(node: str) -> tuple[int, int]:
    parts = node.split("_")
    if len(parts) != 3 or parts[0] != "x":
        raise ValueError(f"not a King node label: {node}")
    return int(parts[1]), int(parts[2])


def build_commitment_sample(
    selected_nodes: Iterable[str],
    start_hour: int,
    t_window: int | None = None,
    n_el: int = 6,
    n_fc: int = 2,
    t_size: int = 24,
    periphery_policy: str = "kernel_only",
) -> tuple[dict[str, int], dict[str, Any]]:
    """Build EL/FC commitment sample from King-kernel selected nodes.

    Returns:
        (sample, mapping_metadata) where mapping_metadata contains:
            n_mod_kernel: number of distinct module indices in the kernel
            n_el_physical: physical EL count
            collision_count: number of nodes that required clamping (module >= n_el)
            mapping_mode: "identity" | "surjective_clamped" | "rejected"
    """
    if periphery_policy not in {"kernel_only", "all_on_periphery"}:
        raise ValueError(f"unknown periphery policy: {periphery_policy}")
    sample: dict[str, int] = {}
    for i in range(n_el):
        for t in range(t_size):
            in_kernel = t_window is not None and start_hour <= t < start_hour + t_window
            sample[f"u_EL_{i}_{t}"] = int(periphery_policy == "all_on_periphery" and not in_kernel)
    for j in range(n_fc):
        for t in range(t_size):
            sample[f"u_FC_{j}_{t}"] = 0

    nodes_list = list(selected_nodes)
    module_indices: set[int] = set()
    collision_count = 0

    used_by_hour: dict[int, set[int]] = {}
    for node in nodes_list:
        module, local_hour = parse_king_node(node)
        module_indices.add(module)
        hour = start_hour + local_hour
        if not 0 <= hour < t_size:
            continue
        used = used_by_hour.setdefault(hour, set())
        physical_module = min(module, n_el - 1)
        if module >= n_el:
            collision_count += 1
        target = physical_module if physical_module not in used else None
        if target is None:
            for candidate in range(n_el):
                if candidate not in used:
                    target = candidate
                    break
        if target is not None:
            used.add(target)
            sample[f"u_EL_{target}_{hour}"] = 1

    n_mod_kernel = max(module_indices) + 1 if module_indices else 0
    if n_mod_kernel <= n_el:
        mapping_mode = "identity"
    else:
        mapping_mode = "surjective_clamped"

    mapping_metadata: dict[str, Any] = {
        "n_mod_kernel": n_mod_kernel,
        "n_el_physical": n_el,
        "collision_count": collision_count,
        "mapping_mode": mapping_mode,
    }

    if collision_count > 0:
        warnings.warn(
            f"King kernel has {n_mod_kernel} modules but physical plant has only "
            f"{n_el} ELs. {collision_count} node(s) required surjective clamping "
            f"(module index >= {n_el} mapped to EL {n_el - 1}). "
            f"Quantitative route comparisons may be corrupted.",
            UserWarning,
            stacklevel=2,
        )

    return sample, mapping_metadata


def contract_feasibility_precheck(
    n_el_on_hours: int,
    el_rate_kg_per_mwh: float = 18.5,
    el_power_mw: float = 5.0,
    contract_kg: float = 4500.0,
) -> dict[str, Any]:
    """Check whether the total EL-on module-hours can possibly meet the H₂ contract.

    This is a pure-function precheck that runs *before* the LP solve,
    avoiding expensive repair calls when the commitment cannot physically
    produce enough hydrogen.

    Parameters
    ----------
    n_el_on_hours : int
        Total number of EL module-on hours in the commitment
        (sum of all u_EL_{i}_{t} entries).
    el_rate_kg_per_mwh : float
        Electrolyser H₂ production rate in kg per MWh (default 18.5).
    el_power_mw : float
        Electrolyser module rated power in MW (default 5.0).
    contract_kg : float
        Minimum daily H₂ contract delivery in kg (default 4500).

    Returns
    -------
    dict with keys:
        status : "infeasible" | "potentially_feasible"
        max_h2_kg : float — maximum H₂ producible with the given hours
        required_h2_kg : float — contract minimum that must be met
        min_module_hours_needed : int — absolute minimum module-hours to hit contract
    """
    kg_per_module_hour = el_rate_kg_per_mwh * el_power_mw
    max_h2_kg = n_el_on_hours * kg_per_module_hour
    min_module_hours_needed = math.ceil(contract_kg / kg_per_module_hour)
    status = "infeasible" if max_h2_kg < contract_kg else "potentially_feasible"
    return {
        "status": status,
        "max_h2_kg": max_h2_kg,
        "required_h2_kg": contract_kg,
        "min_module_hours_needed": min_module_hours_needed,
    }


def _load_prices_for_day(day: str) -> list[float]:
    """Load hourly electricity prices for a given day (lightweight, no pandas)."""
    price_file = PRICES_DIR / f"prices_n2ex_{day}.csv"
    if not price_file.exists():
        raise FileNotFoundError(f"Price file not found: {price_file}")
    prices: list[float] = [0.0] * 24
    with open(price_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            h = int(row["hour"])
            prices[h] = float(row["price_gbp_per_mwh"])
    return prices


def build_contract_min_fill_sample(
    selected_nodes: Iterable[str],
    start_hour: int,
    t_window: int,
    day: str,
    n_el: int = 6,
    n_fc: int = 2,
    t_size: int = 24,
    contract_kg: float = 4500.0,
    el_rate_kg_per_mwh: float = 18.5,
    el_power_mw: float = 5.0,
) -> tuple[dict[str, int], dict[str, Any], dict[str, Any]]:
    """Build EL/FC commitment preserving kernel decisions, filling periphery by cheapest cost.

    Greedy heuristic: sort all (module, hour) slots OUTSIDE the kernel window by
    electricity price ascending, fill until contract_feasibility_precheck passes.

    Returns:
        (sample, mapping_metadata, fill_info) where fill_info contains:
            n_kernel_hours: EL-on hours from kernel alone
            n_filled: number of periphery slots turned ON
            total_el_on_hours: final total EL-on hours
            precheck_status: "potentially_feasible" | "infeasible"
            precheck: full precheck dict
            fill_order: list of {module, hour, price} in fill sequence
            marginal_cost_total_gbp: sum of price × el_power_mw for filled slots
    """
    sample, mapping_metadata = build_commitment_sample(
        selected_nodes,
        start_hour=start_hour,
        t_window=t_window,
        n_el=n_el,
        n_fc=n_fc,
        t_size=t_size,
        periphery_policy="kernel_only",
    )

    prices = _load_prices_for_day(day)

    precheck_initial = contract_feasibility_precheck(
        n_el_on_hours=sum(v for k, v in sample.items() if k.startswith("u_EL_")),
        el_rate_kg_per_mwh=el_rate_kg_per_mwh,
        el_power_mw=el_power_mw,
        contract_kg=contract_kg,
    )
    min_needed = precheck_initial["min_module_hours_needed"]

    kernel_hours = set(range(start_hour, start_hour + t_window))
    periphery_slots: list[tuple[float, int, int]] = []
    for i in range(n_el):
        for t in range(t_size):
            if t in kernel_hours:
                continue
            key = f"u_EL_{i}_{t}"
            if sample.get(key, 0) == 0:
                periphery_slots.append((prices[t], i, t))

    periphery_slots.sort()

    n_kernel_hours = sum(v for k, v in sample.items() if k.startswith("u_EL_"))
    current_on = n_kernel_hours
    fill_order: list[dict[str, Any]] = []

    for price, module, hour in periphery_slots:
        if current_on >= min_needed:
            break
        key = f"u_EL_{module}_{hour}"
        sample[key] = 1
        current_on += 1
        fill_order.append({"module": module, "hour": hour, "price": price})

    precheck_final = contract_feasibility_precheck(
        n_el_on_hours=current_on,
        el_rate_kg_per_mwh=el_rate_kg_per_mwh,
        el_power_mw=el_power_mw,
        contract_kg=contract_kg,
    )

    marginal_cost = sum(slot["price"] * el_power_mw for slot in fill_order)

    fill_info: dict[str, Any] = {
        "n_kernel_hours": n_kernel_hours,
        "n_filled": len(fill_order),
        "total_el_on_hours": current_on,
        "precheck_status": precheck_final["status"],
        "precheck": precheck_final,
        "fill_order": fill_order,
        "marginal_cost_total_gbp": marginal_cost,
    }

    return sample, mapping_metadata, fill_info


def setup_case_for_day(day: str) -> dict[str, Any]:
    build_meta_path = STABLE / day / "build_meta.json"
    build_meta = json.loads(build_meta_path.read_text(encoding="utf-8"))
    soc = float(build_meta["initial_soc_mwh"])
    h2 = float(build_meta["initial_h2_kg"])

    # Cross-process file locking to prevent race conditions when multiple
    # workers run LP solves for different days concurrently.  Both files
    # (prices.csv and initial_state.csv) are shared singletons in the
    # q192 data directory; a worker must hold the lock while it writes
    # both files AND while the LP solve runs, so that the LP solver sees
    # a consistent pair.
    lock_dir = Path("/tmp/omo_lp_locks")
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / "qp_lp_setup.lock"
    with open(lock_path, "w") as lf:
        for _ in range(300):  # 30s timeout
            try:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.1)
        else:
            raise RuntimeError("Timed out waiting for LP setup lock")

        try:
            shutil.copy2(PRICES_DIR / f"prices_n2ex_{day}.csv", DATA_Q192 / "prices.csv")
            (DATA_COMMON / "initial_state.csv").write_text(
                "parameter,value,unit\n"
                f"battery_soc_initial_mwh,{soc},MWh\n"
                f"battery_soc_terminal_mwh,{soc},MWh\n"
                f"h2_tank_initial_kg,{h2},kg\n"
                f"h2_tank_terminal_kg,{h2},kg\n",
                encoding="utf-8",
            )
            os.fsync(lf.fileno())
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    return build_meta


def summarize_lp(lp_result: dict[str, Any]) -> dict[str, Any]:
    status = lp_result.get("status", "unknown")
    payload: dict[str, Any] = {"status": status}
    if status == "optimal":
        summary = lp_result.get("summary", {})
        objective = lp_result.get("objective_repaired", {})
        violations = lp_result.get("violations_after_repair", {})
        payload.update(
            {
                "dispatch_gross_margin_gbp": objective.get("dispatch_gross_margin_gbp"),
                "h2_produced_kg_expected": summary.get("h2_produced_kg_expected"),
                "h2_sold_total_kg_expected": summary.get("h2_sold_total_kg_expected"),
                "max_c7_residual": (violations.get("C7") or {}).get("max_equality_residual"),
                "max_c8_violation": (violations.get("C8") or {}).get("max_inequality_violation"),
            }
        )
    return payload


def build_repair_payload(kernel_summary: dict[str, Any], periphery_policy: str) -> dict[str, Any]:
    day = str(kernel_summary["day"])
    selection = kernel_summary["selection"]
    selected_nodes = kernel_summary["exact"]["selected_nodes"]
    sample, mapping_metadata = build_commitment_sample(
        selected_nodes,
        start_hour=int(selection["start_hour"]),
        t_window=int(selection["t_window"]),
        periphery_policy=periphery_policy,
    )
    setup_case_for_day(day)
    lp_result = lp_repair(DATA_Q192, sample, fix_terminal_state=False)
    n_el_on = sum(value for key, value in sample.items() if key.startswith("u_EL_"))
    n_fc_on = sum(value for key, value in sample.items() if key.startswith("u_FC_"))
    return {
        "day": day,
        "source_kernel": {
            "selector": selection.get("selector"),
            "reason": selection.get("reason"),
            "start_hour": selection.get("start_hour"),
            "t_window": selection.get("t_window"),
            "n_atoms": kernel_summary.get("kernel", {}).get("n_atoms"),
            "exact_value": kernel_summary.get("exact", {}).get("optimal_value"),
        },
        "commitment": {
            "policy": periphery_policy,
            "n_el_on": int(n_el_on),
            "n_fc_on": int(n_fc_on),
            "sample": sample,
        },
        "mapping_metadata": mapping_metadata,
        "lp_status": lp_result.get("status", "unknown"),
        "diagnostics": lp_result.get("diagnostics", {}),
        "lp_summary": summarize_lp(lp_result),
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stitch a King-kernel summary into q192 LP repair.")
    parser.add_argument("--kernel-summary", required=True)
    parser.add_argument(
        "--periphery-policy",
        choices=["kernel_only", "all_on_periphery"],
        default="kernel_only",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    kernel_path = Path(args.kernel_summary)
    kernel_summary = json.loads(kernel_path.read_text(encoding="utf-8"))
    payload = build_repair_payload(kernel_summary, periphery_policy=args.periphery_policy)
    if args.output:
        output = Path(args.output)
    else:
        output = THIS_DIR / "results" / f"repair_{payload['day']}_{payload['source_kernel']['selector']}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    print(f"wrote {output}")
    print(json.dumps({"day": payload["day"], "lp_status": payload["lp_status"], "commitment": payload["commitment"] | {"sample": "<omitted>"}, "lp_summary": payload["lp_summary"]}, indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
