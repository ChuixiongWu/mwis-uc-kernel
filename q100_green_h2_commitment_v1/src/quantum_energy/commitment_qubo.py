"""Commitment-only QUBO for ~100–200 qubit quantum hardware."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import dimod
import numpy as np

from .io import load_case, validate_case_data


def commitment_var_count(n_el: int, n_fc: int, n_hours: int) -> int:
    return (n_el + n_fc) * n_hours


def _startup_quadratic(
    bqm: dimod.BinaryQuadraticModel,
    u_vars: dict[tuple[int, int], str],
    cost: float,
    n_mod: int,
    t_size: int,
    u_prev_hour: dict[int, int] | None = None,
) -> None:
    u_prev_hour = u_prev_hour or {}
    for i in range(n_mod):
        for t in range(t_size):
            v_t = u_vars[(i, t)]
            bqm.add_variable(v_t, bqm.get_linear(v_t) + cost)
            if t == 0:
                prev = int(u_prev_hour.get(i, 0))
                if prev:
                    bqm.add_variable(v_t, bqm.get_linear(v_t) - cost * prev)
            else:
                v_prev = u_vars[(i, t - 1)]
                bqm.add_interaction(v_t, v_prev, -cost)


def _min_uptime_penalty(
    bqm: dimod.BinaryQuadraticModel,
    u_vars: dict[tuple[int, int], str],
    n_mod: int,
    t_size: int,
    min_up: int,
    penalty: float,
) -> None:
    min_up = max(1, int(min_up))
    if min_up <= 1:
        return
    for i in range(n_mod):
        for t in range(t_size - 1):
            v_t = u_vars[(i, t)]
            v_next = u_vars[(i, t + 1)]
            bqm.add_interaction(v_t, v_next, -penalty)
            if t >= 1:
                v_prev = u_vars[(i, t - 1)]
                bqm.add_interaction(v_prev, v_next, penalty)


def build_commitment_bqm(
    case_dir: Path,
    *,
    price_weight: float | None = None,
    wind_weight: float | None = None,
    min_up_penalty: float | None = None,
    u_prev_el: dict[int, int] | None = None,
    u_prev_fc: dict[int, int] | None = None,
) -> tuple[dimod.BinaryQuadraticModel, dict[str, Any]]:
    """Build commitment-only BQM (u_EL / u_FC only); LP uses 100 wind scenarios."""
    d = load_case(Path(case_dir))
    problems = validate_case_data(d)
    if problems:
        raise ValueError("Invalid case data:\n- " + "\n- ".join(problems))

    n_el = int(d.config["n_electrolyzers"])
    n_fc = int(d.config["n_fuel_cells"])
    t_size = int(d.config["n_hours"])
    prices = d.prices.astype(float)
    load = d.load.astype(float)
    wind_exp = (d.wind * d.pi[:, None]).sum(axis=0)
    surplus = np.maximum(wind_exp - load, 0.0)

    p_el = float(d.el_params["module_rated_power_mw"])
    p_fc = float(d.fc_params["module_rated_power_mw"])
    c_el = float(d.el_params["cold_start_cost_gbp"])
    c_fc = float(d.fc_params["cold_start_cost_gbp"])
    min_up_el = int(float(d.el_params["min_uptime_hours"]))
    min_up_fc = int(float(d.fc_params["min_uptime_hours"]))

    price_scale = max(float(np.max(np.abs(prices))), 1.0)
    if price_weight is None:
        price_weight = 0.05 * price_scale
    if wind_weight is None:
        wind_weight = 0.02 * price_scale
    if min_up_penalty is None:
        min_up_penalty = 2.0 * max(c_el, c_fc)

    p_mean = float(np.mean(prices))
    p_std = max(float(np.std(prices)), 1.0)

    bqm = dimod.BinaryQuadraticModel("BINARY")
    u_el: dict[tuple[int, int], str] = {}
    u_fc: dict[tuple[int, int], str] = {}

    for i in range(n_el):
        for t in range(t_size):
            name = f"u_EL_{i}_{t}"
            u_el[(i, t)] = name
            bqm.add_variable(name, 0.0)
            cheap = max(0.0, (p_mean - prices[t]) / p_std)
            bqm.add_variable(name, bqm.get_linear(name) - price_weight * p_el * cheap)
            bqm.add_variable(name, bqm.get_linear(name) - wind_weight * surplus[t])

    for j in range(n_fc):
        for t in range(t_size):
            name = f"u_FC_{j}_{t}"
            u_fc[(j, t)] = name
            bqm.add_variable(name, 0.0)
            dear = max(0.0, (prices[t] - p_mean) / p_std)
            bqm.add_variable(name, bqm.get_linear(name) - price_weight * p_fc * dear)

    _startup_quadratic(bqm, u_el, c_el, n_el, t_size, u_prev_el)
    _startup_quadratic(bqm, u_fc, c_fc, n_fc, t_size, u_prev_fc)
    _min_uptime_penalty(bqm, u_el, n_el, t_size, min_up_el, min_up_penalty)
    _min_uptime_penalty(bqm, u_fc, n_fc, t_size, min_up_fc, min_up_penalty)

    meta = {
        "case_name": str(d.config["case_name"]),
        "n_electrolyzers": n_el,
        "n_fuel_cells": n_fc,
        "n_hours": t_size,
        "n_scenarios_lp": int(d.config["n_scenarios"]),
        "n_variables": bqm.num_variables,
        "n_quadratic": len(bqm.quadratic),
        "formulation": "commitment_only_route_b",
        "price_weight": price_weight,
        "wind_weight": wind_weight,
        "min_up_penalty": min_up_penalty,
        "daily_contract_kg": float(
            d.h2_params.get(f"daily_contract_kg_{d.config['case_name']}", 0)
        ),
    }
    return bqm, meta
