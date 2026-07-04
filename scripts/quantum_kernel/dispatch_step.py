#!/usr/bin/env python3
"""Dispatch step: after MIS selection, check LP feasibility and dispatch periphery.

restore_feasibility(move_set, reference_sample, day) -> dict:
    1. Apply MIS-selected moves to reference_sample
    2. Run single-scenario LP to check feasibility
    3. If feasible: return move-applied sample as-is
    4. If infeasible with method="partial_milp": fix MIS-selected slots at 1,
       run partial MILP to optimise periphery, return optimised sample
    5. If infeasible with method="greedy": call cheapest-fill to add periphery
       hours until contract-feasible, return filled sample

Returns: {"sample": dict, "was_infeasible": bool, "method": str, "margin_delta": float}
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds as ScipyBounds, LinearConstraint, milp
from scipy.optimize import OptimizeResult

# ── Path setup (mirrors repair.py / partial_milp.py) ──────────────────────
THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
PACKAGE = ROOT / "q100_green_h2_commitment_v1"
DATA_Q192 = PACKAGE / "data" / "q192"
for _path in (ROOT, OUR_WORK, PACKAGE / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from quantum_energy.io import load_case  # noqa: E402

from .repair import (  # noqa: E402
    contract_feasibility_precheck,
    setup_case_for_day,
)
from .effective_kernel import (  # noqa: E402
    AnyMove,
    DeleteMove,
    InsertMove,
    PairSwapMove,
    apply_moves,
    count_el_on,
    evaluate_sample_with_lp,
    load_prices_for_day,
)


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

def _extract_mis_on_slots(move_set: list[AnyMove]) -> set[tuple[int, int]]:
    """Extract (module, hour) slots that MIS decided to turn ON.

    PairSwapMove.on_slot and InsertMove.slot are the positive decisions.
    DeleteMove has no ON slot and contributes nothing here.
    """
    slots: set[tuple[int, int]] = set()
    for move in move_set:
        if isinstance(move, PairSwapMove):
            slots.add((move.on_slot.module, move.on_slot.hour))
        elif isinstance(move, InsertMove):
            slots.add((move.slot.module, move.slot.hour))
        # DeleteMove: no ON slot to preserve
    return slots


def _derive_vw(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Re-derive startup (v) and shutdown (w) from u sequence. Convention u_{-1}=0."""
    v = np.zeros_like(u)
    w = np.zeros_like(u)
    n, T = u.shape
    for i in range(n):
        for t in range(T):
            prev = int(u[i, t - 1]) if t > 0 else 0
            cur = int(u[i, t])
            v[i, t] = max(0, cur - prev)
            w[i, t] = max(0, prev - cur)
    return v, w


# ═════════════════════════════════════════════════════════════════════════════
# Partial MILP with fixed slots (adapted from partial_milp.py)
# ═════════════════════════════════════════════════════════════════════════════

def _run_partial_milp_fixed(
    fixed_slots: set[tuple[int, int]],
    day: str,
    timeout_s: float = 300.0,
    fix_terminal_state: bool = False,
) -> dict[str, Any]:
    """Run bounded partial-commitment MILP with given slots fixed at 1.

    All other EL binary slots are free (0/1 integer variables).  Continuous
    dispatch variables are co-optimised.  Single-scenario (expected wind).

    Returns dict with keys:
        sample — commitment dict {u_EL_i_t: 0|1, u_FC_j_t: 0}
        solver_status — "optimal" | "timeout" | "infeasible" | ...
        dispatch_gross_margin_gbp — gross margin from LP dispatch
        margin_after_startup_gbp — margin after startup costs
        h2_delivered_kg — total H₂ sold
        total_el_on_hours — total EL module-hours in solution
        build_time_s, solver_time_s, total_time_s
    """
    t_total_start = time.perf_counter()

    # --- Load case data ---
    setup_case_for_day(day)
    d = load_case(DATA_Q192)
    T = int(d.config["n_hours"])
    N_EL = int(d.config["n_electrolyzers"])
    N_FC = int(d.config["n_fuel_cells"])

    P_EL = float(d.el_params["module_rated_power_mw"])
    P_FC = float(d.fc_params["module_rated_power_mw"])
    P_BESS = float(d.bess_params["max_power_mw"])

    # Economic assumptions
    import json as _json

    _econ_path = PACKAGE / "config" / "lp_economic_assumptions.json"
    _econ_data: dict[str, Any] = {}
    if _econ_path.exists():
        _econ_data = _json.loads(_econ_path.read_text(encoding="utf-8"))

    def _section(data: dict[str, Any], key: str) -> dict[str, Any]:
        value = data.get(key, {})
        return value if isinstance(value, dict) else {}

    grid_econ = _section(_econ_data, "grid")
    bess_econ = _section(_econ_data, "bess")
    el_econ = _section(_econ_data, "electrolyzer")
    fc_econ = _section(_econ_data, "fuel_cell")
    h2_econ = _section(_econ_data, "hydrogen")

    eta_ch = float(d.bess_params["eta_charge"])
    eta_dis = float(d.bess_params["eta_discharge"])
    eta_EL = float(d.el_params["level_3_eff_kg_per_mwh"])
    eta_FC = float(d.fc_params["level_3_h2_use_kg_per_mwh"])

    soc_init = float(d.init_state["battery_soc_initial_mwh"])
    soc_min = float(d.bess_params["soc_min_mwh"])
    soc_max = float(d.bess_params["soc_max_mwh"])
    h2_init = float(d.init_state["h2_tank_initial_kg"])
    tank_min = float(d.h2_params["tank_min_kg"])
    tank_max = float(d.h2_params["tank_capacity_kg"])

    n_sell = int(d.h2_params["n_sell_levels"])
    max_sell_per_hour = float(d.h2_params[f"sell_level_{n_sell - 1}_kg_per_h"])

    h2_price = float(
        h2_econ.get("effective_h2_revenue_gbp_per_kg", d.h2_params["h2_sell_price_gbp_per_kg"])
    )
    grid_import_limit = float(grid_econ.get("import_limit_mw", 30.0))
    grid_export_limit = float(grid_econ.get("export_limit_mw", 30.0))
    grid_import_adder = float(grid_econ.get("import_adder_gbp_per_mwh", 0.0))
    grid_export_fee = float(grid_econ.get("export_fee_gbp_per_mwh", 0.0))
    imbalance_cost_per_mwh = float(grid_econ.get("imbalance_cost_gbp_per_mwh", 0.0))
    bess_degradation_per_mwh = float(bess_econ.get("degradation_gbp_per_mwh_throughput", 0.0))
    el_degradation_per_kg = float(el_econ.get("variable_degradation_gbp_per_kg_h2", 0.0))
    water_cost_per_kg = float(h2_econ.get("water_cost_gbp_per_kg_h2", 0.0))
    compression_cost_per_kg = float(h2_econ.get("compression_storage_cost_gbp_per_kg_h2", 0.0))
    fc_h2_opportunity_per_kg = float(fc_econ.get("h2_opportunity_value_gbp_per_kg", 0.0))
    fc_variable_om_per_mwh = float(fc_econ.get("variable_om_gbp_per_mwh", 0.0))
    fc_degradation_per_mwh = float(fc_econ.get("degradation_gbp_per_mwh", 0.0))

    case_name = str(d.config["case_name"])
    contract = float(
        d.h2_params["daily_contract_kg_toy" if case_name == "toy" else "daily_contract_kg_realistic"]
    )
    delivery_min = contract

    # --- Single-scenario: expected wind ---
    S = int(d.config["n_scenarios"])
    wind_expected = np.zeros(T)
    for t in range(T):
        for s in range(S):
            wind_expected[t] += float(d.pi[s]) * float(d.wind[s, t])

    # --- Fixed vs free slots ---
    all_el_slots = {(i, t) for i in range(N_EL) for t in range(T)}
    # Clamp fixed_slots to valid range
    clamped_fixed = {(i, t) for (i, t) in fixed_slots if 0 <= i < N_EL and 0 <= t < T}
    periphery_free_slots = all_el_slots - clamped_fixed
    fixed_binary_count = len(clamped_fixed)
    free_binary_count = len(periphery_free_slots)

    # --- Precheck ---
    precheck = contract_feasibility_precheck(n_el_on_hours=fixed_binary_count)

    # --- Variable layout ---
    # Block 0: u_EL[i, t]  — N_EL*T binary
    # Block 1: p_EL[i, t]  — N_EL*T continuous
    # Block 2: p_FC[j, t]  — N_FC*T continuous
    # Block 3: p_ch[t]     — T continuous
    # Block 4: p_dis[t]    — T continuous
    # Block 5: p_buy[t]    — T continuous
    # Block 6: p_sell[t]   — T continuous
    # Block 7: m_sell[t]   — T continuous
    # Block 8: e_bess[t]   — T continuous
    # Block 9: m_h2[t]     — T continuous

    n_u_el = N_EL * T
    n_p_el = N_EL * T
    n_p_fc = N_FC * T
    n_cont_per_hour = 7  # p_ch, p_dis, p_buy, p_sell, m_sell, e_bess, m_h2
    n_cont_block = n_cont_per_hour * T
    n_vars = n_u_el + n_p_el + n_p_fc + n_cont_block

    # Index helpers
    def idx_u_el(i: int, t: int) -> int:
        return i * T + t

    def idx_p_el(i: int, t: int) -> int:
        return n_u_el + i * T + t

    def idx_p_fc(j: int, t: int) -> int:
        return n_u_el + n_p_el + j * T + t

    def idx_cont(t: int, var_name: str) -> int:
        offset = n_u_el + n_p_el + n_p_fc
        var_order = ["p_ch", "p_dis", "p_buy", "p_sell", "m_sell", "e_bess", "m_h2"]
        return offset + var_order.index(var_name) * T + t

    # --- Bounds ---
    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)

    # u_EL bounds
    for i in range(N_EL):
        for t in range(T):
            v_idx = idx_u_el(i, t)
            if (i, t) in clamped_fixed:
                lb[v_idx] = 1.0
                ub[v_idx] = 1.0
            else:
                lb[v_idx] = 0.0
                ub[v_idx] = 1.0

    # p_EL upper bound
    for i in range(N_EL):
        for t in range(T):
            ub[idx_p_el(i, t)] = P_EL

    # p_FC bounds (FC fixed OFF)
    for j in range(N_FC):
        for t in range(T):
            ub[idx_p_fc(j, t)] = 0.0

    # Continuous var bounds
    for t in range(T):
        ub[idx_cont(t, "p_ch")] = P_BESS
        ub[idx_cont(t, "p_dis")] = P_BESS
        ub[idx_cont(t, "p_buy")] = grid_import_limit
        ub[idx_cont(t, "p_sell")] = grid_export_limit
        ub[idx_cont(t, "m_sell")] = max_sell_per_hour
        lb[idx_cont(t, "e_bess")] = soc_min
        ub[idx_cont(t, "e_bess")] = soc_max
        lb[idx_cont(t, "m_h2")] = tank_min
        ub[idx_cont(t, "m_h2")] = tank_max

    # --- Integrality ---
    integrality = np.zeros(n_vars, dtype=int)
    for i in range(N_EL):
        for t in range(T):
            integrality[idx_u_el(i, t)] = 1  # binary

    # --- Objective (minimise negative margin = maximise margin) ---
    c = np.zeros(n_vars)
    el_variable_cost_per_mwh = eta_EL * (
        el_degradation_per_kg + water_cost_per_kg + compression_cost_per_kg
    )
    fc_variable_cost_per_mwh = (
        eta_FC * fc_h2_opportunity_per_kg + fc_variable_om_per_mwh + fc_degradation_per_mwh
    )

    for t in range(T):
        price = float(d.prices[t])
        c[idx_cont(t, "p_sell")] = -(price - grid_export_fee - imbalance_cost_per_mwh)
        c[idx_cont(t, "p_buy")] = +(price + grid_import_adder + imbalance_cost_per_mwh)
        c[idx_cont(t, "m_sell")] = -h2_price
        c[idx_cont(t, "p_ch")] = bess_degradation_per_mwh
        c[idx_cont(t, "p_dis")] = bess_degradation_per_mwh
        for i in range(N_EL):
            c[idx_p_el(i, t)] = el_variable_cost_per_mwh
        for j in range(N_FC):
            c[idx_p_fc(j, t)] = fc_variable_cost_per_mwh

    # --- Constraints ---

    # Coupling: p_EL_i_t <= P_EL * u_EL_i_t  →  p_EL_i_t - P_EL * u_EL_i_t <= 0
    n_coupling = N_EL * T
    rows_c, cols_c, vals_c = [], [], []
    for i in range(N_EL):
        for t in range(T):
            row = i * T + t
            cols_c.append(idx_p_el(i, t))
            rows_c.append(row)
            vals_c.append(1.0)
            cols_c.append(idx_u_el(i, t))
            rows_c.append(row)
            vals_c.append(-P_EL)
    A_coupling = sp.coo_matrix(
        (vals_c, (rows_c, cols_c)), shape=(n_coupling, n_vars)
    ).tocsr()

    # C5: power balance (equality)
    rows_c5, cols_c5, vals_c5 = [], [], []
    rhs_c5 = np.zeros(T)
    for t in range(T):
        for j in range(N_FC):
            rows_c5.append(t)
            cols_c5.append(idx_p_fc(j, t))
            vals_c5.append(1.0)
        rows_c5.append(t)
        cols_c5.append(idx_cont(t, "p_dis"))
        vals_c5.append(1.0)
        rows_c5.append(t)
        cols_c5.append(idx_cont(t, "p_buy"))
        vals_c5.append(1.0)
        for i in range(N_EL):
            rows_c5.append(t)
            cols_c5.append(idx_p_el(i, t))
            vals_c5.append(-1.0)
        rows_c5.append(t)
        cols_c5.append(idx_cont(t, "p_ch"))
        vals_c5.append(-1.0)
        rows_c5.append(t)
        cols_c5.append(idx_cont(t, "p_sell"))
        vals_c5.append(-1.0)
        rhs_c5[t] = float(d.load[t]) - wind_expected[t]
    A_c5 = sp.coo_matrix((vals_c5, (rows_c5, cols_c5)), shape=(T, n_vars)).tocsr()

    # C6: SOC evolution (equality)
    rows_c6, cols_c6, vals_c6 = [], [], []
    rhs_c6 = np.zeros(T)
    for t in range(T):
        rows_c6.append(t)
        cols_c6.append(idx_cont(t, "e_bess"))
        vals_c6.append(1.0)
        if t > 0:
            rows_c6.append(t)
            cols_c6.append(idx_cont(t - 1, "e_bess"))
            vals_c6.append(-1.0)
            rhs_c6[t] = 0.0
        else:
            rhs_c6[t] = soc_init
        rows_c6.append(t)
        cols_c6.append(idx_cont(t, "p_ch"))
        vals_c6.append(-eta_ch)
        rows_c6.append(t)
        cols_c6.append(idx_cont(t, "p_dis"))
        vals_c6.append(1.0 / eta_dis)
    A_c6 = sp.coo_matrix((vals_c6, (rows_c6, cols_c6)), shape=(T, n_vars)).tocsr()

    # C7: H2 mass balance (equality)
    rows_c7, cols_c7, vals_c7 = [], [], []
    rhs_c7 = np.zeros(T)
    for t in range(T):
        rows_c7.append(t)
        cols_c7.append(idx_cont(t, "m_h2"))
        vals_c7.append(1.0)
        if t > 0:
            rows_c7.append(t)
            cols_c7.append(idx_cont(t - 1, "m_h2"))
            vals_c7.append(-1.0)
            rhs_c7[t] = 0.0
        else:
            rhs_c7[t] = h2_init
        for i in range(N_EL):
            rows_c7.append(t)
            cols_c7.append(idx_p_el(i, t))
            vals_c7.append(-eta_EL)
        for j in range(N_FC):
            rows_c7.append(t)
            cols_c7.append(idx_p_fc(j, t))
            vals_c7.append(eta_FC)
        rows_c7.append(t)
        cols_c7.append(idx_cont(t, "m_sell"))
        vals_c7.append(1.0)
    A_c7 = sp.coo_matrix((vals_c7, (rows_c7, cols_c7)), shape=(T, n_vars)).tocsr()

    # C8: delivery constraint: sum_t(m_sell_t) >= delivery_min
    rows_c8, cols_c8, vals_c8 = [], [], []
    for t in range(T):
        rows_c8.append(0)
        cols_c8.append(idx_cont(t, "m_sell"))
        vals_c8.append(1.0)
    A_c8 = sp.coo_matrix((vals_c8, (rows_c8, cols_c8)), shape=(1, n_vars)).tocsr()

    # C9: terminal boundary conditions (optional)
    c9_rows, c9_cols, c9_vals, c9_rhs = [], [], [], []
    n_c9 = 0
    if fix_terminal_state:
        soc_terminal = float(d.init_state["battery_soc_terminal_mwh"])
        h2_terminal = float(d.init_state["h2_tank_terminal_kg"])
        c9_rows.append(n_c9)
        c9_cols.append(idx_cont(T - 1, "e_bess"))
        c9_vals.append(1.0)
        c9_rhs.append(soc_terminal)
        n_c9 += 1
        c9_rows.append(n_c9)
        c9_cols.append(idx_cont(T - 1, "m_h2"))
        c9_vals.append(1.0)
        c9_rhs.append(h2_terminal)
        n_c9 += 1

    # --- Assemble constraints ---
    constraints = []
    constraints.append(LinearConstraint(A_coupling, -np.inf, 0.0))
    constraints.append(LinearConstraint(A_c5, rhs_c5, rhs_c5))
    constraints.append(LinearConstraint(A_c6, rhs_c6, rhs_c6))
    constraints.append(LinearConstraint(A_c7, rhs_c7, rhs_c7))
    constraints.append(LinearConstraint(A_c8, delivery_min, np.inf))
    if n_c9 > 0:
        A_c9 = sp.coo_matrix(
            (c9_vals, (c9_rows, c9_cols)), shape=(n_c9, n_vars)
        ).tocsr()
        c9_rhs_arr = np.array(c9_rhs)
        constraints.append(LinearConstraint(A_c9, c9_rhs_arr, c9_rhs_arr))

    t_build_done = time.perf_counter()
    build_time_s = t_build_done - t_total_start

    # --- Solve ---
    options = {"time_limit": timeout_s, "presolve": True}
    result: OptimizeResult = milp(
        c=c,
        constraints=constraints,
        integrality=integrality,
        bounds=ScipyBounds(lb=lb, ub=ub),
        options=options,
    )
    t_solve_done = time.perf_counter()
    solve_time_s = t_solve_done - t_build_done

    # --- Interpret result ---
    solver_status_code = int(result.status)
    if solver_status_code == 0:
        solver_status = "optimal"
    elif solver_status_code == 1:
        solver_status = "timeout" if result.x is not None else "timeout_no_incumbent"
    elif solver_status_code == 2:
        solver_status = "infeasible"
    elif solver_status_code == 3:
        solver_status = "unbounded"
    else:
        solver_status = f"error_{solver_status_code}"

    # --- Build sample from solution ---
    sample: dict[str, int] = {}
    if result.x is not None:
        x = result.x
        # Extract u_EL binary solution
        for i in range(N_EL):
            for t in range(T):
                sample[f"u_EL_{i}_{t}"] = int(round(x[idx_u_el(i, t)]))
        # FC always off
        for j in range(N_FC):
            for t in range(T):
                sample[f"u_FC_{j}_{t}"] = 0

        u_el_solved = np.zeros((N_EL, T), dtype=int)
        for i in range(N_EL):
            for t in range(T):
                u_el_solved[i, t] = sample[f"u_EL_{i}_{t}"]
        v_EL, _ = _derive_vw(u_el_solved)

        objective_value = float(result.fun)
        dispatch_gross_margin = -objective_value  # minimised negative margin
        startup_cost = float(np.sum(v_EL)) * float(d.el_params["cold_start_cost_gbp"])
        margin_after_startup = dispatch_gross_margin - startup_cost
        h2_delivered = sum(x[idx_cont(t, "m_sell")] for t in range(T))
        total_el_on = int(u_el_solved.sum())

        payload: dict[str, Any] = {
            "sample": sample,
            "solver_status": solver_status,
            "solver_status_code": solver_status_code,
            "solver_message": str(result.message),
            "dispatch_gross_margin_gbp": dispatch_gross_margin,
            "startup_cost_gbp": startup_cost,
            "margin_after_startup_gbp": margin_after_startup,
            "h2_delivered_kg": float(h2_delivered),
            "total_el_on_hours": total_el_on,
            "n_startups": int(np.sum(v_EL)),
            "fixed_binary_count": fixed_binary_count,
            "free_binary_count": free_binary_count,
            "build_time_s": build_time_s,
            "solver_time_s": solve_time_s,
            "total_time_s": time.perf_counter() - t_total_start,
            "precheck": precheck,
        }
    else:
        # No solution — return empty sample
        for i in range(N_EL):
            for t in range(T):
                sample[f"u_EL_{i}_{t}"] = 0
        for j in range(N_FC):
            for t in range(T):
                sample[f"u_FC_{j}_{t}"] = 0
        payload = {
            "sample": sample,
            "solver_status": solver_status,
            "solver_status_code": solver_status_code,
            "solver_message": str(result.message),
            "dispatch_gross_margin_gbp": None,
            "startup_cost_gbp": None,
            "margin_after_startup_gbp": None,
            "h2_delivered_kg": None,
            "total_el_on_hours": None,
            "n_startups": None,
            "fixed_binary_count": fixed_binary_count,
            "free_binary_count": free_binary_count,
            "build_time_s": build_time_s,
            "solver_time_s": solve_time_s,
            "total_time_s": time.perf_counter() - t_total_start,
            "precheck": precheck,
        }

    return payload


# ═════════════════════════════════════════════════════════════════════════════
# Greedy periphery fill
# ═════════════════════════════════════════════════════════════════════════════

def _greedy_periphery_fill(
    candidate: dict[str, int],
    fixed_on_slots: set[tuple[int, int]],
    day: str,
    n_el: int = 6,
    t_size: int = 24,
    el_power_mw: float = 5.0,
    el_rate_kg_per_mwh: float = 18.5,
) -> dict[str, Any]:
    """Greedily add cheapest available periphery slots until contract-feasible.

    Preserves MIS ON-slots (they stay at 1).  Fills remaining OFF slots in
    ascending price order until contract_feasibility_precheck passes.

    Returns dict with keys:
        sample — filled commitment dict
        n_filled — number of periphery slots added
        total_el_on_hours — final EL module-hours
        marginal_cost_total_gbp — sum of price × el_power_mw for filled slots
        fill_order — list of {module, hour, price} in fill sequence
    """
    # Build sample preserving fixed ON slots
    sample: dict[str, int] = {}
    for i in range(n_el):
        for t in range(t_size):
            if (i, t) in fixed_on_slots:
                sample[f"u_EL_{i}_{t}"] = 1
            else:
                sample[f"u_EL_{i}_{t}"] = candidate.get(f"u_EL_{i}_{t}", 0)
    for j in range(2):
        for t in range(t_size):
            sample[f"u_FC_{j}_{t}"] = 0

    prices = load_prices_for_day(day)

    current_on = count_el_on(sample)
    precheck_initial = contract_feasibility_precheck(
        n_el_on_hours=current_on,
        el_rate_kg_per_mwh=el_rate_kg_per_mwh,
        el_power_mw=el_power_mw,
    )
    min_needed = precheck_initial["min_module_hours_needed"]

    # Collect OFF slots sorted by price (cheapest first)
    off_slots: list[tuple[float, int, int]] = []
    for i in range(n_el):
        for t in range(t_size):
            key = f"u_EL_{i}_{t}"
            if sample.get(key, 0) == 0:
                off_slots.append((prices[t], i, t))
    off_slots.sort()

    fill_order: list[dict[str, Any]] = []
    for price, module, hour in off_slots:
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
    )
    marginal_cost = sum(slot["price"] * el_power_mw for slot in fill_order)

    return {
        "sample": sample,
        "n_filled": len(fill_order),
        "total_el_on_hours": current_on,
        "precheck_initial": precheck_initial,
        "precheck_final": precheck_final,
        "fill_order": fill_order,
        "marginal_cost_total_gbp": marginal_cost,
    }


# ═════════════════════════════════════════════════════════════════════════════
# Main dispatch function
# ═════════════════════════════════════════════════════════════════════════════

def restore_feasibility(
    move_set: list[AnyMove],
    ref_sample: dict[str, int],
    day: str,
    method: str = "partial_milp",
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Check LP feasibility after MIS moves; dispatch periphery if infeasible.

    Parameters
    ----------
    move_set : list[AnyMove]
        MIS-selected moves to apply (PairSwapMove, InsertMove, DeleteMove).
    ref_sample : dict[str, int]
        Reference commitment sample (e.g. from cheapest-80 fill).
    day : str
        Day identifier (e.g. '2026-04-09').
    method : str
        Dispatch method: "partial_milp" (default) or "greedy".
    timeout_s : float
        Solver time limit for partial_milp (default 300).

    Returns
    -------
    dict with keys:
        sample — final commitment dict
        was_infeasible — True if infeasibility was detected and dispatch ran
        method — dispatch method used ("none_needed", "partial_milp", "greedy")
        margin_delta — margin improvement from dispatch (GBP)
        diagnostics — additional info about the dispatch step
    """
    t_start = time.perf_counter()

    # ── 1. Apply MIS-selected moves ──────────────────────────────────────
    candidate = apply_moves(ref_sample, list(move_set))

    # ── 2. Evaluate reference margin (for delta computation) ─────────────
    ref_lp = evaluate_sample_with_lp(day, ref_sample)
    ref_margin = _safe_margin(ref_lp)

    # ── 3. Check LP feasibility of candidate ─────────────────────────────
    cand_lp = evaluate_sample_with_lp(day, candidate)
    cand_status = cand_lp.get("lp_status", "unknown")

    if cand_status == "optimal":
        cand_margin = _safe_margin(cand_lp)
        return {
            "sample": candidate,
            "was_infeasible": False,
            "method": "none_needed",
            "margin_delta": cand_margin - ref_margin,
            "diagnostics": {
                "candidate_status": cand_status,
                "reference_margin_gbp": ref_margin,
                "candidate_margin_gbp": cand_margin,
                "wall_time_s": time.perf_counter() - t_start,
            },
        }

    # ── 4. Infeasible — extract MIS ON-slots and dispatch ────────────────
    fixed_on = _extract_mis_on_slots(list(move_set))

    diagnostics: dict[str, Any] = {
        "candidate_status": cand_status,
        "reference_margin_gbp": ref_margin,
        "n_mis_on_slots": len(fixed_on),
        "mis_on_slots": sorted(fixed_on),
    }

    if method == "partial_milp":
        # ── Partial MILP dispatch ────────────────────────────────────
        milp_result = _run_partial_milp_fixed(
            fixed_slots=fixed_on,
            day=day,
            timeout_s=timeout_s,
        )
        optimized_sample = milp_result["sample"]

        # Validate the MILP sample with full LP
        opt_lp = evaluate_sample_with_lp(day, optimized_sample)
        opt_margin = _safe_margin(opt_lp)

        diagnostics.update({
            "milp_solver_status": milp_result.get("solver_status"),
            "milp_dispatch_margin_gbp": milp_result.get("dispatch_gross_margin_gbp"),
            "milp_fixed_binary_count": milp_result.get("fixed_binary_count"),
            "milp_free_binary_count": milp_result.get("free_binary_count"),
            "milp_total_el_on_hours": milp_result.get("total_el_on_hours"),
            "lp_validation_status": opt_lp.get("lp_status"),
        })

        return {
            "sample": optimized_sample,
            "was_infeasible": True,
            "method": "partial_milp",
            "margin_delta": opt_margin - ref_margin,
            "diagnostics": diagnostics,
        }

    elif method == "greedy":
        # ── Greedy cheapest-fill dispatch ────────────────────────────
        fill_result = _greedy_periphery_fill(
            candidate=candidate,
            fixed_on_slots=fixed_on,
            day=day,
        )
        filled_sample = fill_result["sample"]

        # Validate with full LP
        fill_lp = evaluate_sample_with_lp(day, filled_sample)
        fill_margin = _safe_margin(fill_lp)

        diagnostics.update({
            "greedy_n_filled": fill_result.get("n_filled"),
            "greedy_total_el_on_hours": fill_result.get("total_el_on_hours"),
            "greedy_marginal_cost_gbp": fill_result.get("marginal_cost_total_gbp"),
            "greedy_precheck_status": fill_result.get("precheck_final", {}).get("status"),
            "lp_validation_status": fill_lp.get("lp_status"),
        })

        return {
            "sample": filled_sample,
            "was_infeasible": True,
            "method": "greedy",
            "margin_delta": fill_margin - ref_margin,
            "diagnostics": diagnostics,
        }

    else:
        raise ValueError(
            f"Unknown dispatch method: {method!r}. "
            f"Expected 'partial_milp' or 'greedy'."
        )


def _safe_margin(lp_result: dict[str, Any]) -> float:
    """Extract dispatch_gross_margin_gbp from LP result, defaulting to 0.0."""
    summary = lp_result.get("lp_summary", {})
    if not isinstance(summary, dict):
        return 0.0
    margin = summary.get("dispatch_gross_margin_gbp")
    if margin is None:
        return 0.0
    return float(margin)
