"""Standalone I/O for Q100 handoff (q144 / q168 / q192 cases)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_LOGGER = logging.getLogger(__name__)
Q_CASES = frozenset({"q144", "q168", "q192"})


@dataclass
class CaseData:
    config: dict[str, Any]
    prices: np.ndarray
    load: np.ndarray
    wind: np.ndarray
    pi: np.ndarray
    el_params: dict[str, Any]
    fc_params: dict[str, Any]
    bess_params: dict[str, Any]
    h2_params: dict[str, Any]
    init_state: dict[str, Any]


def _coerce_value(value: Any) -> Any:
    if isinstance(value, (int, float)):
        return value
    if value is None:
        return value
    text = str(value).strip()
    if text == "":
        return text
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer():
        return int(number)
    return number


def _read_param_csv(path: Path) -> dict[str, Any]:
    df = pd.read_csv(path)
    if "parameter" not in df.columns or "value" not in df.columns:
        raise ValueError(f"Invalid parameter CSV schema: {path}")
    return {str(row["parameter"]): _coerce_value(row["value"]) for _, row in df.iterrows()}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_capacities(config_path: Path | None = None) -> dict[str, Any] | None:
    path = config_path or (_project_root() / "config" / "system_capacities.json")
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _apply_q_case_overrides(
    cfg: dict[str, Any],
    el_params: dict[str, Any],
    fc_params: dict[str, Any],
    bess_params: dict[str, Any],
    h2_params: dict[str, Any],
    init_state: dict[str, Any],
    cap: dict[str, Any],
) -> None:
    case_name = str(cfg["case_name"])
    el_cfg = cap["electrolyzer"]
    fc_cfg = cap["fuel_cell"]
    bess_cfg = cap["battery"]
    h2_cfg = cap["hydrogen_storage"]
    init_cfg = cap["initial_state"]

    cfg["wind_capacity_mw"] = float(cap["wind"]["capacity_mw"])
    el_params["module_rated_power_mw"] = float(el_cfg["module_rated_power_mw"])
    fc_params["module_rated_power_mw"] = float(fc_cfg["module_rated_power_mw"])
    for idx, value in enumerate(el_cfg["power_levels_mw"]):
        el_params[f"level_{idx}_power_mw"] = float(value)
    for idx, value in enumerate(fc_cfg["power_levels_mw"]):
        fc_params[f"level_{idx}_power_mw"] = float(value)

    cfg["n_electrolyzers"] = int(el_cfg[f"n_modules_{case_name}"])
    cfg["n_fuel_cells"] = int(fc_cfg[f"n_modules_{case_name}"])
    el_params[f"n_modules_{case_name}"] = cfg["n_electrolyzers"]
    fc_params[f"n_modules_{case_name}"] = cfg["n_fuel_cells"]

    bess_params["capacity_mwh"] = float(bess_cfg["capacity_mwh"])
    bess_params["soc_max_mwh"] = float(bess_cfg["capacity_mwh"])
    bess_params["max_power_mw"] = float(bess_cfg["max_power_mw"])
    for idx, value in enumerate(bess_cfg["power_levels_mw"]):
        bess_params[f"level_{idx}_power_mw"] = float(value)

    h2_params["tank_capacity_kg"] = float(h2_cfg["tank_capacity_kg"])
    h2_params["tank_min_kg"] = float(h2_cfg["tank_min_kg"])
    h2_params["h2_sell_price_gbp_per_kg"] = float(h2_cfg["sell_price_gbp_per_kg"])
    contract = float(h2_cfg[f"daily_contract_kg_{case_name}"])
    h2_params[f"daily_contract_kg_{case_name}"] = contract
    h2_params["daily_contract_kg_realistic"] = contract
    h2_params["daily_contract_kg_toy"] = contract
    for idx, value in enumerate(h2_cfg["sell_levels_kg_per_h"]):
        h2_params[f"sell_level_{idx}_kg_per_h"] = float(value)


def _apply_capacity_overrides(
    cfg: dict[str, Any],
    el_params: dict[str, Any],
    fc_params: dict[str, Any],
    bess_params: dict[str, Any],
    h2_params: dict[str, Any],
    init_state: dict[str, Any],
    capacities: dict[str, Any] | None,
) -> None:
    if not capacities:
        return
    case_name = str(cfg.get("case_name", ""))
    if case_name in Q_CASES:
        _apply_q_case_overrides(
            cfg, el_params, fc_params, bess_params, h2_params, init_state, capacities
        )


def _scale_wind_to_capacity_factor(
    wind: np.ndarray,
    pi: np.ndarray,
    cfg: dict[str, Any],
    capacities: dict[str, Any] | None,
) -> np.ndarray:
    if not capacities:
        return wind
    target = capacities.get("wind", {}).get("capacity_factor_target")
    if target is None:
        return wind
    cap_mw = float(cfg["wind_capacity_mw"])
    current_mean_mw = float((wind * pi[:, None]).sum() / wind.shape[1])
    current_cf = current_mean_mw / max(cap_mw, 1e-9)
    if current_cf <= 0:
        return wind
    scale = float(target) / current_cf
    return np.clip(wind * scale, 0.0, cap_mw)


def load_case(case_dir: Path) -> CaseData:
    case_dir = Path(case_dir)
    common_dir = case_dir.parent / "common"

    cfg = _read_param_csv(case_dir / "case_config.csv")
    prices_df = pd.read_csv(case_dir / "prices.csv")
    load_df = pd.read_csv(case_dir / "load.csv")
    scen_df = pd.read_csv(case_dir / "scenarios.csv")
    wind_df = pd.read_csv(case_dir / "wind_scenarios.csv")

    scen_df = scen_df.sort_values("scenario_id")
    wind_pivot = (
        wind_df.pivot(index="scenario_id", columns="hour", values="wind_mw")
        .sort_index()
        .sort_index(axis=1)
    )

    el_params = _read_param_csv(common_dir / "electrolyzer_params.csv")
    fc_params = _read_param_csv(common_dir / "fuel_cell_params.csv")
    bess_params = _read_param_csv(common_dir / "battery_params.csv")
    h2_params = _read_param_csv(common_dir / "hydrogen_params.csv")
    init_state = _read_param_csv(common_dir / "initial_state.csv")

    capacities = load_capacities()
    _apply_capacity_overrides(
        cfg, el_params, fc_params, bess_params, h2_params, init_state, capacities
    )
    wind = _scale_wind_to_capacity_factor(
        wind_pivot.to_numpy(dtype=float),
        scen_df["probability"].to_numpy(dtype=float),
        cfg,
        capacities,
    )

    return CaseData(
        config=cfg,
        prices=prices_df.sort_values("hour")["price_gbp_per_mwh"].to_numpy(dtype=float),
        load=load_df.sort_values("hour")["load_mw"].to_numpy(dtype=float),
        wind=wind,
        pi=scen_df["probability"].to_numpy(dtype=float),
        el_params=el_params,
        fc_params=fc_params,
        bess_params=bess_params,
        h2_params=h2_params,
        init_state=init_state,
    )


def validate_case_data(d: CaseData) -> list[str]:
    issues: list[str] = []
    tol = 1e-9
    s = int(d.config["n_scenarios"])
    t = int(d.config["n_hours"])

    if abs(float(np.sum(d.pi)) - 1.0) >= tol:
        issues.append("Scenario probabilities must sum to 1.")
    if d.wind.shape != (s, t):
        issues.append(f"Wind shape mismatch: expected {(s, t)}, got {d.wind.shape}.")
    if d.prices.shape != (t,):
        issues.append(f"Prices shape mismatch: expected {(t,)}, got {d.prices.shape}.")
    if d.load.shape != (t,):
        issues.append(f"Load shape mismatch: expected {(t,)}, got {d.load.shape}.")
    if np.any(d.wind < 0):
        issues.append("Wind values must be non-negative.")
    if np.any(d.prices < 0):
        _LOGGER.warning(
            "%d hour(s) with negative day-ahead price (min=%.2f GBP/MWh).",
            int(np.sum(d.prices < 0)),
            float(np.min(d.prices)),
        )
    if np.any(d.load < 0):
        issues.append("Load values must be non-negative.")

    case_name = str(d.config.get("case_name", ""))
    if case_name in Q_CASES:
        if t != 24 or s != 100:
            issues.append(f"Q case expects 24 hours and 100 scenarios, got {t}h {s}s.")
        mk = f"n_modules_{case_name}"
        if int(d.config["n_electrolyzers"]) != int(d.el_params.get(mk, -1)):
            issues.append("n_electrolyzers mismatch with electrolyzer_params.")
        if int(d.config["n_fuel_cells"]) != int(d.fc_params.get(mk, -1)):
            issues.append("n_fuel_cells mismatch with fuel_cell_params.")
        return issues

    issues.append(f"Unknown case_name: {case_name}")
    return issues
