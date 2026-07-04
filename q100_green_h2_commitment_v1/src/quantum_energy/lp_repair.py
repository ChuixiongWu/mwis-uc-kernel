"""Hybrid QUBO + LP repair stage.

Stage 1 (QUBO/SA) fixes the binary commitment u_EL/u_FC. This module forms a
linear program (LP) on the continuous dispatch (p_EL, p_FC, p_ch, p_dis,
p_buy, p_sell, m_sell, e_bess, m_h2) and re-optimises it under hard physical
constraints C5/C6/C7/C8/C9 plus explicit bounds (soc_min / tank_min, which
are NOT enforced by the QUBO log-encoding).

Design choices (locked in §2/§3/§4 of the design self-check):

- Route B: only u_EL, u_FC are fixed; x_EL/x_FC/y_*/z_*/h2_sell are dropped
  and replaced by continuous LP variables.
- v_EL, w_EL, v_FC, w_FC are re-derived from u with the convention
  u_{-1} = 0 (matches build_qubo.py line 346).
- eta_EL = 18.5 kg/MWh (rated, level 3) and eta_FC = 60 kg/MWh (rated,
  level 3). Mild systematic bias documented in the README.
- C4 (battery and grid mutual exclusion) is NOT enforced inside the LP.
  Round-trip losses (eta_ch * eta_dis < 1) make the LP optimum naturally
  avoid simultaneous charge/discharge. After solving we measure and report
  the residual mutual-exclusion violation honestly.
- The LP target is dispatch gross margin only (commitment startup/shutdown
  costs are constants under fixed u and re-added to the reported margin).
"""

from __future__ import annotations

import time
import json
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .io import load_case


_VAR_ORDER = ("p_ch", "p_dis", "p_buy", "p_sell", "m_sell", "e_bess", "m_h2")


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_economic_assumptions() -> dict[str, Any]:
    path = _project_root() / "config" / "lp_economic_assumptions.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _section(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key, {})
    return value if isinstance(value, dict) else {}


def _array_payload(value: Any) -> dict[str, Any] | None:
    """Return a JSON-serialisable array payload, or None when unavailable.

    HiGHS exposes LP sensitivity data through scipy's OptimizeResult groups
    (`eqlin`, `ineqlin`, `lower`, `upper`).  These fields are absent for
    infeasible solves and for some solver failure modes, so diagnostic export
    must be defensive.
    """

    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    return {"shape": list(array.shape), "values": array.tolist()}


def _highs_diagnostics(
    result: Any,
    *,
    T: int,
    S: int,
    n_el: int,
    n_fc: int,
    block_size: int,
) -> dict[str, Any]:
    """Extract HiGHS primal/dual diagnostics with explicit row semantics.

    The arrays are first-order LP sensitivity information, not tuned
    hyperparameters.  Row ranges mirror the LP construction order:

    - C5: power-balance equalities, rows [0, T*S)
    - C6: BESS dynamics equalities, rows [T*S, 2*T*S)
    - C7: H2 tank dynamics equalities, rows [2*T*S, 3*T*S)
    - C8: H2 delivery inequalities, first S inequality rows
    """

    groups: dict[str, Any] = {}
    for name in ("eqlin", "ineqlin", "lower", "upper"):
        group = getattr(result, name, None)
        groups[name] = {
            "residual": _array_payload(getattr(group, "residual", None)),
            "marginals": _array_payload(getattr(group, "marginals", None)),
        }

    n_el_offsets = list(range(n_el))
    n_fc_offsets = list(range(n_el, n_el + n_fc))
    tail_offsets = {
        name: int(n_el + n_fc + offset)
        for offset, name in enumerate(_VAR_ORDER)
    }

    return {
        "source": "scipy.optimize.linprog(method='highs') OptimizeResult",
        "available": bool(getattr(result, "success", False)),
        "sign_convention": "minimization marginals for reported LP objective; dispatch_gross_margin is the negated objective",
        "dimensions": {
            "T": int(T),
            "S": int(S),
            "block_size": int(block_size),
            "n_variables": int(T * S * block_size),
        },
        "row_slices": {
            "C5_power_balance_eq_t_s": [0, int(T * S)],
            "C6_bess_soc_eq_t_s": [int(T * S), int(2 * T * S)],
            "C7_h2_tank_eq_t_s": [int(2 * T * S), int(3 * T * S)],
            "C8_delivery_min_ub_s": [0, int(S)],
        },
        "variable_offsets": {
            "p_EL_module_offsets": n_el_offsets,
            "p_FC_module_offsets": n_fc_offsets,
            "tail_offsets": tail_offsets,
        },
        "groups": groups,
    }


def _derive_vw(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Re-derive startup (v) and shutdown (w) indicators from u sequence.

    Convention u_{-1} = 0 matches build_qubo.py (line 346/351) and the
    accompanying evaluate_solution implementation.
    """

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


def _extract_commitment(
    sample: dict[str, int], n_el: int, n_fc: int, t_size: int
) -> tuple[np.ndarray, np.ndarray]:
    u_el = np.zeros((n_el, t_size), dtype=int)
    u_fc = np.zeros((n_fc, t_size), dtype=int)
    for i in range(n_el):
        for t in range(t_size):
            u_el[i, t] = int(sample.get(f"u_EL_{i}_{t}", 0))
    for j in range(n_fc):
        for t in range(t_size):
            u_fc[j, t] = int(sample.get(f"u_FC_{j}_{t}", 0))
    return u_el, u_fc


def _commitment_diagnostics(
    u_el: np.ndarray,
    u_fc: np.ndarray,
    p_el_rated: float,
    p_fc_rated: float,
    eta_el: float,
    eta_fc: float,
    contract: float,
    soc_init: float,
    soc_terminal: float,
    h2_init: float,
    h2_terminal: float,
    grid_capacity: float,
    load: np.ndarray,
    wind: np.ndarray,
) -> dict[str, Any]:
    """Build a quick infeasibility-diagnostic dictionary independent of LP."""

    t_size = u_el.shape[1]
    s_size = wind.shape[0]
    max_prod_per_scenario = float(np.sum(u_el) * p_el_rated * eta_el)
    max_cons_per_scenario = float(np.sum(u_fc) * p_fc_rated * eta_fc)
    h2_net_required = float(contract) + float(h2_terminal - h2_init)
    max_h2_sellable = max_prod_per_scenario - max_cons_per_scenario
    contract_feasible = max_h2_sellable >= h2_net_required - 1e-6

    max_grid_demand = 0.0
    max_grid_supply = 0.0
    for s in range(s_size):
        for t in range(t_size):
            on_el_cap = float(u_el[:, t].sum()) * p_el_rated
            on_fc_cap = float(u_fc[:, t].sum()) * p_fc_rated
            shortfall = float(load[t]) + on_el_cap - float(wind[s, t]) - on_fc_cap
            surplus = float(wind[s, t]) + on_fc_cap - float(load[t])
            max_grid_demand = max(max_grid_demand, shortfall)
            max_grid_supply = max(max_grid_supply, surplus)

    return {
        "max_h2_production_kg_per_scenario": max_prod_per_scenario,
        "max_h2_consumption_kg_per_scenario": max_cons_per_scenario,
        "max_h2_net_sellable_kg_per_scenario": max_h2_sellable,
        "h2_net_required_for_contract_and_balance_kg": h2_net_required,
        "contract_feasible_from_commitment": bool(contract_feasible),
        "soc_cycle_consistent": bool(abs(soc_init - soc_terminal) < 1e-6),
        "h2_cycle_consistent": bool(abs(h2_init - h2_terminal) < 1e-6),
        "max_grid_shortfall_mw": float(max_grid_demand),
        "max_grid_surplus_mw": float(max_grid_supply),
        "grid_capacity_mw": float(grid_capacity),
        "grid_capacity_sufficient": bool(
            max(max_grid_demand, max_grid_supply) <= grid_capacity + 1e-6
        ),
    }


def lp_repair(
    case_dir: Path,
    sample: dict[str, int],
    fix_terminal_state: bool = True,
    delivery_min_kg: float | None = None,
    delivery_max_kg: float | None = None,
) -> dict[str, Any]:
    """Run the LP repair stage and return raw + repaired metrics.

    Returns a payload with status either ``optimal`` or ``infeasible``. On
    success the payload contains the repaired dispatch (per (t, s)), the
    objective decomposition and per-constraint residuals/violations.

    Parameters
    ----------
    fix_terminal_state : bool, default True
        If True (project default = cyclic boundary), enforce
        e_bess[T-1, s] = soc_terminal and m_h2[T-1, s] = h2_terminal as
        hard equality constraints. If False, drop those terminal
        equalities entirely so the LP may pick any feasible terminal
        state — this is the rolling-horizon mode where the chosen
        terminal becomes the next day's initial state.
    """

    t_start = time.perf_counter()

    d = load_case(case_dir)
    T = int(d.config["n_hours"])
    S = int(d.config["n_scenarios"])
    N_EL = int(d.config["n_electrolyzers"])
    N_FC = int(d.config["n_fuel_cells"])

    P_EL = float(d.el_params["module_rated_power_mw"])
    P_FC = float(d.fc_params["module_rated_power_mw"])
    P_BESS = float(d.bess_params["max_power_mw"])
    grid_cap = float(d.config["wind_capacity_mw"])
    econ = _load_economic_assumptions()
    grid_econ = _section(econ, "grid")
    bess_econ = _section(econ, "bess")
    el_econ = _section(econ, "electrolyzer")
    fc_econ = _section(econ, "fuel_cell")
    h2_econ = _section(econ, "hydrogen")

    eta_ch = float(d.bess_params["eta_charge"])
    eta_dis = float(d.bess_params["eta_discharge"])
    eta_EL = float(d.el_params["level_3_eff_kg_per_mwh"])
    eta_FC = float(d.fc_params["level_3_h2_use_kg_per_mwh"])

    soc_init = float(d.init_state["battery_soc_initial_mwh"])
    soc_terminal = float(d.init_state["battery_soc_terminal_mwh"])
    soc_min = float(d.bess_params["soc_min_mwh"])
    soc_max = float(d.bess_params["soc_max_mwh"])
    h2_init = float(d.init_state["h2_tank_initial_kg"])
    h2_terminal = float(d.init_state["h2_tank_terminal_kg"])
    tank_min = float(d.h2_params["tank_min_kg"])
    tank_max = float(d.h2_params["tank_capacity_kg"])

    n_sell = int(d.h2_params["n_sell_levels"])
    max_sell_per_hour = float(d.h2_params[f"sell_level_{n_sell - 1}_kg_per_h"])

    h2_price = float(
        h2_econ.get(
            "effective_h2_revenue_gbp_per_kg",
            d.h2_params["h2_sell_price_gbp_per_kg"],
        )
    )
    grid_import_limit = float(grid_econ.get("import_limit_mw", grid_cap))
    grid_export_limit = float(grid_econ.get("export_limit_mw", grid_cap))
    grid_import_adder = float(grid_econ.get("import_adder_gbp_per_mwh", 0.0))
    grid_export_fee = float(grid_econ.get("export_fee_gbp_per_mwh", 0.0))
    imbalance_cost_per_mwh = float(grid_econ.get("imbalance_cost_gbp_per_mwh", 0.0))
    bess_degradation_per_mwh = float(
        bess_econ.get("degradation_gbp_per_mwh_throughput", 0.0)
    )
    el_degradation_per_kg = float(
        el_econ.get("variable_degradation_gbp_per_kg_h2", 0.0)
    )
    water_cost_per_kg = float(h2_econ.get("water_cost_gbp_per_kg_h2", 0.0))
    compression_cost_per_kg = float(
        h2_econ.get("compression_storage_cost_gbp_per_kg_h2", 0.0)
    )
    fc_h2_opportunity_per_kg = float(
        fc_econ.get("h2_opportunity_value_gbp_per_kg", 0.0)
    )
    fc_variable_om_per_mwh = float(fc_econ.get("variable_om_gbp_per_mwh", 0.0))
    fc_degradation_per_mwh = float(fc_econ.get("degradation_gbp_per_mwh", 0.0))
    fc_dispatch_threshold = fc_econ.get("dispatch_threshold_gbp_per_mwh")
    case_name = str(d.config["case_name"])
    contract = float(
        d.h2_params[
            "daily_contract_kg_toy" if case_name == "toy" else "daily_contract_kg_realistic"
        ]
    )
    delivery_min = contract if delivery_min_kg is None else float(delivery_min_kg)
    delivery_max = np.inf if delivery_max_kg is None else float(delivery_max_kg)

    u_EL, u_FC = _extract_commitment(sample, N_EL, N_FC, T)
    v_EL, w_EL = _derive_vw(u_EL)
    v_FC, w_FC = _derive_vw(u_FC)
    startup_cost_const = float(
        np.sum(v_EL) * float(d.el_params["cold_start_cost_gbp"])
        + np.sum(v_FC) * float(d.fc_params["cold_start_cost_gbp"])
    )

    BLOCK = N_EL + N_FC + len(_VAR_ORDER)
    n_vars = T * S * BLOCK

    def idx(t: int, s: int, var_type: str, mod: int | None = None) -> int:
        base = (t * S + s) * BLOCK
        if var_type == "p_EL":
            assert mod is not None
            return base + mod
        if var_type == "p_FC":
            assert mod is not None
            return base + N_EL + mod
        return base + N_EL + N_FC + _VAR_ORDER.index(var_type)

    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)
    for t in range(T):
        for s in range(S):
            for i in range(N_EL):
                ub[idx(t, s, "p_EL", i)] = float(u_EL[i, t]) * P_EL
            for j in range(N_FC):
                fc_cap = float(u_FC[j, t]) * P_FC
                if fc_dispatch_threshold is not None and float(d.prices[t]) < float(fc_dispatch_threshold):
                    fc_cap = 0.0
                ub[idx(t, s, "p_FC", j)] = fc_cap
            ub[idx(t, s, "p_ch")] = P_BESS
            ub[idx(t, s, "p_dis")] = P_BESS
            ub[idx(t, s, "p_buy")] = grid_import_limit
            ub[idx(t, s, "p_sell")] = grid_export_limit
            ub[idx(t, s, "m_sell")] = max_sell_per_hour
            lb[idx(t, s, "e_bess")] = soc_min
            ub[idx(t, s, "e_bess")] = soc_max
            lb[idx(t, s, "m_h2")] = tank_min
            ub[idx(t, s, "m_h2")] = tank_max
    bounds = list(zip(lb.tolist(), ub.tolist()))

    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_vals: list[float] = []
    b_eq: list[float] = []
    row = 0

    # C5: wind + Σp_FC + p_dis + p_buy - load - Σp_EL - p_ch - p_sell = 0
    for t in range(T):
        for s in range(S):
            for j in range(N_FC):
                eq_rows.append(row)
                eq_cols.append(idx(t, s, "p_FC", j))
                eq_vals.append(1.0)
            eq_rows.append(row)
            eq_cols.append(idx(t, s, "p_dis"))
            eq_vals.append(1.0)
            eq_rows.append(row)
            eq_cols.append(idx(t, s, "p_buy"))
            eq_vals.append(1.0)
            for i in range(N_EL):
                eq_rows.append(row)
                eq_cols.append(idx(t, s, "p_EL", i))
                eq_vals.append(-1.0)
            eq_rows.append(row)
            eq_cols.append(idx(t, s, "p_ch"))
            eq_vals.append(-1.0)
            eq_rows.append(row)
            eq_cols.append(idx(t, s, "p_sell"))
            eq_vals.append(-1.0)
            b_eq.append(float(d.load[t]) - float(d.wind[s, t]))
            row += 1

    # C6: e_bess[t] - e_bess[t-1] - eta_ch * p_ch[t] + p_dis[t] / eta_dis = 0
    for t in range(T):
        for s in range(S):
            eq_rows.append(row)
            eq_cols.append(idx(t, s, "e_bess"))
            eq_vals.append(1.0)
            if t > 0:
                eq_rows.append(row)
                eq_cols.append(idx(t - 1, s, "e_bess"))
                eq_vals.append(-1.0)
                rhs = 0.0
            else:
                rhs = soc_init
            eq_rows.append(row)
            eq_cols.append(idx(t, s, "p_ch"))
            eq_vals.append(-eta_ch)
            eq_rows.append(row)
            eq_cols.append(idx(t, s, "p_dis"))
            eq_vals.append(1.0 / eta_dis)
            b_eq.append(rhs)
            row += 1

    # C7: m_h2[t] - m_h2[t-1] - eta_EL * Σp_EL + eta_FC * Σp_FC + m_sell = 0
    for t in range(T):
        for s in range(S):
            eq_rows.append(row)
            eq_cols.append(idx(t, s, "m_h2"))
            eq_vals.append(1.0)
            if t > 0:
                eq_rows.append(row)
                eq_cols.append(idx(t - 1, s, "m_h2"))
                eq_vals.append(-1.0)
                rhs = 0.0
            else:
                rhs = h2_init
            for i in range(N_EL):
                eq_rows.append(row)
                eq_cols.append(idx(t, s, "p_EL", i))
                eq_vals.append(-eta_EL)
            for j in range(N_FC):
                eq_rows.append(row)
                eq_cols.append(idx(t, s, "p_FC", j))
                eq_vals.append(eta_FC)
            eq_rows.append(row)
            eq_cols.append(idx(t, s, "m_sell"))
            eq_vals.append(1.0)
            b_eq.append(rhs)
            row += 1

    # C9: e_bess[0,s] = soc_init, e_bess[T-1,s] = soc_terminal,
    #     m_h2[0,s]  = h2_init,  m_h2[T-1,s]  = h2_terminal
    # If fix_terminal_state is False (rolling horizon), drop the two
    # terminal equality rows but keep the initial-state rows.
    for s in range(S):
        eq_rows.append(row)
        eq_cols.append(idx(0, s, "e_bess"))
        eq_vals.append(1.0)
        b_eq.append(soc_init)
        row += 1
        if fix_terminal_state:
            eq_rows.append(row)
            eq_cols.append(idx(T - 1, s, "e_bess"))
            eq_vals.append(1.0)
            b_eq.append(soc_terminal)
            row += 1
        eq_rows.append(row)
        eq_cols.append(idx(0, s, "m_h2"))
        eq_vals.append(1.0)
        b_eq.append(h2_init)
        row += 1
        if fix_terminal_state:
            eq_rows.append(row)
            eq_cols.append(idx(T - 1, s, "m_h2"))
            eq_vals.append(1.0)
            b_eq.append(h2_terminal)
            row += 1

    n_eq = row
    A_eq = sp.coo_matrix(
        (eq_vals, (eq_rows, eq_cols)), shape=(n_eq, n_vars)
    ).tocsr()
    b_eq_arr = np.array(b_eq, dtype=float)

    # C8 delivery bounds: delivery_min <= Σ_t m_sell[t,s] <= delivery_max.
    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_vals: list[float] = []
    b_ub: list[float] = []
    ub_row = 0
    for s in range(S):
        for t in range(T):
            ub_rows.append(ub_row)
            ub_cols.append(idx(t, s, "m_sell"))
            ub_vals.append(-1.0)
        b_ub.append(-delivery_min)
        ub_row += 1
        if np.isfinite(delivery_max):
            for t in range(T):
                ub_rows.append(ub_row)
                ub_cols.append(idx(t, s, "m_sell"))
                ub_vals.append(1.0)
            b_ub.append(delivery_max)
            ub_row += 1
    A_ub = sp.coo_matrix(
        (ub_vals, (ub_rows, ub_cols)), shape=(ub_row, n_vars)
    ).tocsr()
    b_ub_arr = np.array(b_ub, dtype=float)

    # Objective: maximise expected dispatch gross margin (commitment startup constant)
    c = np.zeros(n_vars, dtype=float)
    for t in range(T):
        for s in range(S):
            prob = float(d.pi[s])
            price = float(d.prices[t])
            c[idx(t, s, "p_sell")] = -prob * (
                price - grid_export_fee - imbalance_cost_per_mwh
            )
            c[idx(t, s, "p_buy")] = +prob * (
                price + grid_import_adder + imbalance_cost_per_mwh
            )
            c[idx(t, s, "m_sell")] = -float(d.pi[s]) * h2_price
            c[idx(t, s, "p_ch")] += prob * bess_degradation_per_mwh
            c[idx(t, s, "p_dis")] += prob * bess_degradation_per_mwh
            el_variable_cost_per_mwh = eta_EL * (
                el_degradation_per_kg + water_cost_per_kg + compression_cost_per_kg
            )
            fc_variable_cost_per_mwh = (
                eta_FC * fc_h2_opportunity_per_kg
                + fc_variable_om_per_mwh
                + fc_degradation_per_mwh
            )
            for i in range(N_EL):
                c[idx(t, s, "p_EL", i)] += prob * el_variable_cost_per_mwh
            for j in range(N_FC):
                c[idx(t, s, "p_FC", j)] += prob * fc_variable_cost_per_mwh

    t_build_done = time.perf_counter()

    result = linprog(
        c=c,
        A_eq=A_eq,
        b_eq=b_eq_arr,
        A_ub=A_ub,
        b_ub=b_ub_arr,
        bounds=bounds,
        method="highs",
        options={"time_limit": 300.0, "presolve": True, "threads": 2},
    )
    t_solve_done = time.perf_counter()

    diagnostics = _commitment_diagnostics(
        u_EL,
        u_FC,
        P_EL,
        P_FC,
        eta_EL,
        eta_FC,
        contract,
        soc_init,
        soc_terminal,
        h2_init,
        h2_terminal,
        grid_cap,
        d.load,
        d.wind,
    )
    diagnostics["solver_status"] = int(result.status)
    diagnostics["solver_message"] = str(result.message)
    diagnostics["lp_solve_seconds"] = float(t_solve_done - t_build_done)
    diagnostics["lp_build_seconds"] = float(t_build_done - t_start)
    diagnostics["n_lp_variables"] = int(n_vars)
    diagnostics["n_lp_equality_rows"] = int(n_eq)
    diagnostics["n_lp_inequality_rows"] = int(ub_row)
    diagnostics["delivery_min_kg"] = float(delivery_min)
    diagnostics["delivery_max_kg"] = None if not np.isfinite(delivery_max) else float(delivery_max)
    highs_diagnostics = _highs_diagnostics(
        result,
        T=T,
        S=S,
        n_el=N_EL,
        n_fc=N_FC,
        block_size=BLOCK,
    )

    if not result.success or result.x is None:
        return {
            "status": "infeasible",
            "lp_status": int(result.status),
            "lp_message": str(result.message),
            "diagnostics": diagnostics,
            "lp_sensitivity": highs_diagnostics,
            "objective_repaired": None,
            "violations_after_repair": None,
            "commitment_summary": {
                "u_EL_total_on_hours": int(np.sum(u_EL)),
                "u_FC_total_on_hours": int(np.sum(u_FC)),
                "startup_cost_gbp": startup_cost_const,
            },
        }

    x = result.x

    p_EL = np.zeros((N_EL, T, S))
    p_FC = np.zeros((N_FC, T, S))
    p_ch = np.zeros((T, S))
    p_dis = np.zeros((T, S))
    p_buy_raw = np.zeros((T, S))
    p_sell_raw = np.zeros((T, S))
    m_sell = np.zeros((T, S))
    e_bess = np.zeros((T, S))
    m_h2 = np.zeros((T, S))
    for t in range(T):
        for s in range(S):
            for i in range(N_EL):
                p_EL[i, t, s] = x[idx(t, s, "p_EL", i)]
            for j in range(N_FC):
                p_FC[j, t, s] = x[idx(t, s, "p_FC", j)]
            p_ch[t, s] = x[idx(t, s, "p_ch")]
            p_dis[t, s] = x[idx(t, s, "p_dis")]
            p_buy_raw[t, s] = x[idx(t, s, "p_buy")]
            p_sell_raw[t, s] = x[idx(t, s, "p_sell")]
            m_sell[t, s] = x[idx(t, s, "m_sell")]
            e_bess[t, s] = x[idx(t, s, "e_bess")]
            m_h2[t, s] = x[idx(t, s, "m_h2")]

    # ---- C4 grid mutex post-processing ----
    # The LP cannot express the bilinear mutex p_buy * p_sell = 0. Because the
    # grid here is lossless, the LP optimum may schedule simultaneous nonzero
    # buy and sell at the same (t, s). Subtracting min(p_buy, p_sell) from
    # both sides leaves the *net* flow unchanged, hence C5/market_cost/margin
    # are unchanged, but the dispatch becomes physically clean.
    grid_overlap = np.minimum(p_buy_raw, p_sell_raw)
    p_buy = p_buy_raw - grid_overlap
    p_sell = p_sell_raw - grid_overlap
    grid_overlap_max = float(grid_overlap.max())
    grid_overlap_total_mwh = float(grid_overlap.sum())
    bess_overlap_max = float(np.minimum(p_ch, p_dis).max())

    # Residuals after repair
    c5_res = np.zeros((T, S))
    c6_res = np.zeros((T, S))
    c7_res = np.zeros((T, S))
    c4_bess_violation = np.zeros((T, S))
    c4_grid_violation = np.zeros((T, S))
    bound_E_violation = np.zeros((T, S))
    bound_M_violation = np.zeros((T, S))
    for t in range(T):
        for s in range(S):
            c5_res[t, s] = abs(
                float(d.wind[s, t])
                + p_FC[:, t, s].sum()
                + p_dis[t, s]
                + p_buy[t, s]
                - float(d.load[t])
                - p_EL[:, t, s].sum()
                - p_ch[t, s]
                - p_sell[t, s]
            )
            e_prev = e_bess[t - 1, s] if t > 0 else soc_init
            c6_res[t, s] = abs(
                e_bess[t, s] - e_prev - eta_ch * p_ch[t, s] + p_dis[t, s] / eta_dis
            )
            m_prev = m_h2[t - 1, s] if t > 0 else h2_init
            c7_res[t, s] = abs(
                m_h2[t, s]
                - m_prev
                - eta_EL * p_EL[:, t, s].sum()
                + eta_FC * p_FC[:, t, s].sum()
                + m_sell[t, s]
            )
            c4_bess_violation[t, s] = float(min(p_ch[t, s], p_dis[t, s]))
            # After post-processing this is by construction ~0; we still measure it.
            c4_grid_violation[t, s] = float(min(p_buy[t, s], p_sell[t, s]))
            bound_E_violation[t, s] = max(0.0, soc_min - e_bess[t, s]) + max(
                0.0, e_bess[t, s] - soc_max
            )
            bound_M_violation[t, s] = max(0.0, tank_min - m_h2[t, s]) + max(
                0.0, m_h2[t, s] - tank_max
            )

    c8_violation = np.zeros(S)
    for s in range(S):
        delivered = float(m_sell[:, s].sum())
        c8_violation[s] = max(0.0, delivery_min - delivered)
        if np.isfinite(delivery_max):
            c8_violation[s] += max(0.0, delivered - delivery_max)

    c9_e0 = np.array([abs(e_bess[0, s] - soc_init) for s in range(S)])
    c9_eT = np.array([abs(e_bess[T - 1, s] - soc_terminal) for s in range(S)])
    c9_m0 = np.array([abs(m_h2[0, s] - h2_init) for s in range(S)])
    c9_mT = np.array([abs(m_h2[T - 1, s] - h2_terminal) for s in range(S)])
    c9_all = np.concatenate([c9_e0, c9_eT, c9_m0, c9_mT])

    electricity_import_cost = float(
        sum(
            float(d.pi[s])
            * (float(d.prices[t]) + grid_import_adder)
            * p_buy[t, s]
            for t in range(T)
            for s in range(S)
        )
    )
    electricity_export_revenue = float(
        sum(
            float(d.pi[s]) * float(d.prices[t]) * p_sell[t, s]
            for t in range(T)
            for s in range(S)
        )
    )
    grid_export_cost = float(
        sum(float(d.pi[s]) * grid_export_fee * p_sell[t, s] for t in range(T) for s in range(S))
    )
    imbalance_cost = float(
        sum(
            float(d.pi[s]) * imbalance_cost_per_mwh * (p_buy[t, s] + p_sell[t, s])
            for t in range(T)
            for s in range(S)
        )
    )
    h2_revenue = float(
        sum(
            float(d.pi[s]) * h2_price * m_sell[t, s]
            for t in range(T)
            for s in range(S)
        )
    )
    bess_degradation_cost = float(
        sum(
            float(d.pi[s]) * bess_degradation_per_mwh * (p_ch[t, s] + p_dis[t, s])
            for t in range(T)
            for s in range(S)
        )
    )
    h2_produced_kg = float(
        sum(
            float(d.pi[s]) * eta_EL * p_EL[:, t, s].sum()
            for t in range(T)
            for s in range(S)
        )
    )
    h2_consumed_by_fc_kg = float(
        sum(
            float(d.pi[s]) * eta_FC * p_FC[:, t, s].sum()
            for t in range(T)
            for s in range(S)
        )
    )
    fc_generation_mwh = float(
        sum(float(d.pi[s]) * p_FC[:, t, s].sum() for t in range(T) for s in range(S))
    )
    el_variable_degradation_cost = h2_produced_kg * el_degradation_per_kg
    h2_auxiliary_cost = h2_produced_kg * (water_cost_per_kg + compression_cost_per_kg)
    fc_variable_cost = (
        h2_consumed_by_fc_kg * fc_h2_opportunity_per_kg
        + fc_generation_mwh * (fc_variable_om_per_mwh + fc_degradation_per_mwh)
    )
    market_cost = electricity_import_cost - electricity_export_revenue
    dispatch_gross_margin = (
        electricity_export_revenue
        - electricity_import_cost
        - grid_export_cost
        - imbalance_cost
        + h2_revenue
        - startup_cost_const
        - bess_degradation_cost
        - el_variable_degradation_cost
        - fc_variable_cost
        - h2_auxiliary_cost
    )
    objective_value = -dispatch_gross_margin

    # Unified sign convention for downstream display:
    # market_revenue > 0 if net seller; dispatch_gross_margin =
    # market_revenue + h2_revenue - startup_cost. This excludes fixed O&M,
    # degradation adders, and annualised CAPEX, so it is not project net profit.
    market_revenue = -market_cost
    objective = {
        "market_cost_gbp": market_cost,  # legacy
        "market_revenue_gbp": market_revenue,
        "electricity_export_revenue_gbp": electricity_export_revenue,
        "electricity_import_cost_gbp": electricity_import_cost,
        "grid_export_cost_gbp": grid_export_cost,
        "imbalance_cost_gbp": imbalance_cost,
        "h2_revenue_gbp": h2_revenue,
        "startup_cost_gbp": startup_cost_const,
        "bess_degradation_cost_gbp": bess_degradation_cost,
        "el_variable_degradation_cost_gbp": el_variable_degradation_cost,
        "fc_variable_cost_gbp": fc_variable_cost,
        "h2_auxiliary_cost_gbp": h2_auxiliary_cost,
        "objective_value_gbp": objective_value,
        "dispatch_gross_margin_gbp": dispatch_gross_margin,
        "net_profit_gbp": dispatch_gross_margin,  # legacy compatibility
        "economic_assumption_scenario": str(
            _section(econ, "_meta").get("scenario", "legacy")
        ),
        "delivery_min_kg": float(delivery_min),
        "delivery_max_kg": None if not np.isfinite(delivery_max) else float(delivery_max),
    }

    violations = {
        "C5": {"max_equality_residual": float(c5_res.max()), "mean": float(c5_res.mean())},
        "C6": {
            "max_equality_residual": float(c6_res.max()),
            "max_bound_violation": float(bound_E_violation.max()),
        },
        "C7": {
            "max_equality_residual": float(c7_res.max()),
            "max_bound_violation": float(bound_M_violation.max()),
        },
        "C8": {"max_inequality_violation": float(c8_violation.max())},
        "C9": {"max_equality_residual": float(c9_all.max())},
        "C4_bess_mutex_max_pair_value": float(c4_bess_violation.max()),
        "C4_grid_mutex_max_pair_value": float(c4_grid_violation.max()),
        "C4_grid_pre_postproc_max_overlap": grid_overlap_max,
        "C4_grid_pre_postproc_total_mwh": grid_overlap_total_mwh,
    }

    summary = {
        "h2_sold_total_kg_expected": float(
            sum(float(d.pi[s]) * float(m_sell[:, s].sum()) for s in range(S))
        ),
        "h2_produced_kg_expected": h2_produced_kg,
        "h2_consumed_by_fc_kg_expected": h2_consumed_by_fc_kg,
        "grid_import_mwh_expected": float(
            sum(float(d.pi[s]) * p_buy[t, s] for t in range(T) for s in range(S))
        ),
        "grid_export_mwh_expected": float(
            sum(float(d.pi[s]) * p_sell[t, s] for t in range(T) for s in range(S))
        ),
        "bess_charge_mwh_expected": float(
            sum(float(d.pi[s]) * p_ch[t, s] for t in range(T) for s in range(S))
        ),
        "bess_discharge_mwh_expected": float(
            sum(float(d.pi[s]) * p_dis[t, s] for t in range(T) for s in range(S))
        ),
        "fc_generation_mwh_expected": fc_generation_mwh,
        "battery_clip_at_bounds_count": int(
            np.sum(
                (np.isclose(e_bess, soc_max, atol=1e-6))
                | (np.isclose(e_bess, soc_min, atol=1e-6))
            )
        ),
        "h2_tank_clip_at_bounds_count": int(
            np.sum(
                (np.isclose(m_h2, tank_max, atol=1e-6))
                | (np.isclose(m_h2, tank_min, atol=1e-6))
            )
        ),
    }

    dispatch = {
        "p_EL_per_module_t_s": p_EL,
        "p_FC_per_module_t_s": p_FC,
        "p_ch_t_s": p_ch,
        "p_dis_t_s": p_dis,
        "p_buy_t_s": p_buy,
        "p_sell_t_s": p_sell,
        "p_buy_pre_postproc_t_s": p_buy_raw,
        "p_sell_pre_postproc_t_s": p_sell_raw,
        "m_sell_t_s": m_sell,
        "e_bess_t_s": e_bess,
        "m_h2_t_s": m_h2,
    }

    return {
        "status": "optimal",
        "lp_status": int(result.status),
        "lp_message": str(result.message),
        "diagnostics": diagnostics,
        "lp_sensitivity": highs_diagnostics,
        "objective_repaired": objective,
        "violations_after_repair": violations,
        "summary": summary,
        "commitment_summary": {
            "u_EL_total_on_hours": int(np.sum(u_EL)),
            "u_FC_total_on_hours": int(np.sum(u_FC)),
            "v_EL_total_startups": int(np.sum(v_EL)),
            "v_FC_total_startups": int(np.sum(v_FC)),
            "startup_cost_gbp": startup_cost_const,
        },
        "dispatch": dispatch,
    }
