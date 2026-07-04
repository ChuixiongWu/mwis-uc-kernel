"""Synthetic LP-sensitivity fixtures for dual-analysis tests (Tasks 5/6/7).

Provides:
- synthetic_lp_sensitivity: dict matching the real _highs_diagnostics schema,
  no LP solve required.
- synthetic_reference_sample: small commitment dict for unit tests.
- load_selected_moves: loads persisted move records from JSON.
- DualField: shared dataclass contract consumed by Tasks 5, 6, 7.

Import from anywhere::

    from scripts.tests.fixtures_dual import DualField, synthetic_lp_sensitivity
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy import ndarray

# ---------------------------------------------------------------------------
# Synthetic LP sensitivity
# ---------------------------------------------------------------------------

_VAR_ORDER = ("p_ch", "p_dis", "p_buy", "p_sell", "m_sell", "e_bess", "m_h2")


def synthetic_lp_sensitivity(
    T: int = 24,
    S: int = 100,
    n_el: int = 6,
    n_fc: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Return a synthetic *lp_sensitivity* dict matching the real
    ``_highs_diagnostics`` schema (see ``lp_repair.py``).

    No LP solve is performed — the result is load-only, suitable for
    unit-testing dual-extraction, move-scoring, and hour-labelling logic.

    Parameters
    ----------
    T : int
        Number of hours (default 24).
    S : int
        Number of scenarios (default 100).
    n_el, n_fc : int
        Module counts (default 6 / 2).
    seed : int
        RNG seed for reproducible synthetic marginals.

    Returns
    -------
    dict
        Keys mirror ``_highs_diagnostics``::

            source, available, sign_convention,
            dimensions: {T, S, block_size, n_variables},
            row_slices: {C5_power_balance_eq_t_s, C6_bess_soc_eq_t_s,
                         C7_h2_tank_eq_t_s, C8_delivery_min_ub_s},
            variable_offsets: {p_EL_module_offsets, p_FC_module_offsets,
                               tail_offsets},
            groups: {eqlin, ineqlin, lower, upper} ->
                        {residual, marginals} -> {shape, values}

    The ``groups.eqlin.marginals.values`` flat list has length ``3 * T * S``.
    Slices ``[0 : T*S]`` and ``[2*T*S : 3*T*S]`` reshape to ``(T, S)`` for
    C5 / C7 duals respectively.
    """
    rng = np.random.default_rng(seed)
    block_size = n_el + n_fc + len(_VAR_ORDER)

    total_eq = 3 * T * S  # C5 + C6 + C7

    # -- eqlin marginals (equality constraints) ---------------------------
    # C5: power balance        [0 : T*S)
    # C6: BESS SOC dynamics    [T*S : 2*T*S)
    # C7: H2 tank dynamics     [2*T*S : 3*T*S)
    eqlin_marginals = rng.uniform(-5.0, 5.0, size=total_eq)

    # eqlin residuals are all zero (equality constraints are satisfied)
    eqlin_residuals = np.zeros(total_eq)

    # -- ineqlin marginals (inequality constraints) -----------------------
    # C8: delivery minimum     first S rows of ineqlin
    ineqlin_marginals = rng.uniform(-1.0, 0.0, size=S)
    ineqlin_residuals = rng.uniform(0.0, 100.0, size=S)

    # -- lower / upper bound marginals are None for a synthetic fixture ----
    groups: dict[str, Any] = {
        "eqlin": {
            "residual": {"shape": [total_eq], "values": eqlin_residuals.tolist()},
            "marginals": {"shape": [total_eq], "values": eqlin_marginals.tolist()},
        },
        "ineqlin": {
            "residual": {"shape": [S], "values": ineqlin_residuals.tolist()},
            "marginals": {"shape": [S], "values": ineqlin_marginals.tolist()},
        },
        "lower": {"residual": None, "marginals": None},
        "upper": {"residual": None, "marginals": None},
    }

    # -- variable offsets --------------------------------------------------
    n_el_offsets = list(range(n_el))
    n_fc_offsets = list(range(n_el, n_el + n_fc))
    tail_offsets = {
        name: int(n_el + n_fc + offset) for offset, name in enumerate(_VAR_ORDER)
    }

    return {
        "source": "synthetic (no LP solve; random marginals)",
        "available": True,
        "sign_convention": (
            "minimization marginals for reported LP objective; "
            "dispatch_gross_margin is the negated objective"
        ),
        "dimensions": {
            "T": T,
            "S": S,
            "block_size": block_size,
            "n_variables": T * S * block_size,
        },
        "row_slices": {
            "C5_power_balance_eq_t_s": [0, T * S],
            "C6_bess_soc_eq_t_s": [T * S, 2 * T * S],
            "C7_h2_tank_eq_t_s": [2 * T * S, 3 * T * S],
            "C8_delivery_min_ub_s": [0, S],
        },
        "variable_offsets": {
            "p_EL_module_offsets": n_el_offsets,
            "p_FC_module_offsets": n_fc_offsets,
            "tail_offsets": tail_offsets,
        },
        "groups": groups,
    }


# ---------------------------------------------------------------------------
# Synthetic reference sample (commitment dict)
# ---------------------------------------------------------------------------


def synthetic_reference_sample() -> dict[str, float]:
    """Return a small synthetic commitment dict for unit tests.

    Produces a 6-module, 24-hour ``u_EL`` pattern with 12 on-hours,
    mimicking a minimal kernel-only commitment.
    """
    sample: dict[str, float] = {}
    # 6 EL modules, 24 hours — turn on modules 0-1 at hours 10-15
    for m in range(6):
        for t in range(24):
            on = 1.0 if (m < 2 and 10 <= t <= 15) else 0.0
            sample[f"u_EL_{m}_{t}"] = on
    # all FC modules off
    for m in range(2):
        for t in range(24):
            sample[f"u_FC_{m}_{t}"] = 0.0
    return sample


# ---------------------------------------------------------------------------
# Persisted-moves loader
# ---------------------------------------------------------------------------


def load_selected_moves(path: str | Path) -> list[dict[str, Any]]:
    """Load *selected_moves* from a persisted JSON results file.

    The JSON is expected to have a top-level ``"selected_moves"`` list where
    each entry follows the schema::

        {
            "move_id": str,
            "off_slot": {"module": int, "hour": int},
            "on_slot":  {"module": int, "hour": int},
            "weight": float,
            "price_off": float,
            "price_on": float,
        }

    Returns
    -------
    list[dict]
        Each record normalised to keys::

            move_id       str
            off           (module, hour)  — 2-tuple from *off_slot*
            on            (module, hour)  — 2-tuple from *on_slot*
            price_off     float
            price_on      float
            price_weight  float           — maps from *weight* key
    """
    raw = json.loads(Path(path).read_text())
    moves_raw: list[dict[str, Any]] = raw["selected_moves"]

    records: list[dict[str, Any]] = []
    for m in moves_raw:
        records.append({
            "move_id": m["move_id"],
            "off": (m["off_slot"]["module"], m["off_slot"]["hour"]),
            "on": (m["on_slot"]["module"], m["on_slot"]["hour"]),
            "price_off": m["price_off"],
            "price_on": m["price_on"],
            "price_weight": m["weight"],
        })
    return records


# ---------------------------------------------------------------------------
# DualField — shared contract for Tasks 5/6/7
# ---------------------------------------------------------------------------


@dataclass
class DualField:
    """LP dual values for key constraint families.

    This is the **shared contract** that Tasks 5 (*extract_duals*),
    6 (*score_move*), and 7 (*label_hours*) all import and populate.

    Fields
    ------
    c5 : ndarray, shape (T,)
        Hourly dual of the C5 power-balance constraint
        (e.g. mean across scenarios, or the value at a reference scenario).
    c7 : ndarray, shape (T,)
        Hourly dual of the C7 H2-tank dynamics constraint.
    c5_raw : ndarray, shape (T, S)
        Full scenario-resolved C5 dual matrix.
    c7_raw : ndarray, shape (T, S)
        Full scenario-resolved C7 dual matrix.
    c8 : ndarray, shape (S,)
        Scenario-level C8 delivery-minimum dual (inequality marginal).
        Optional — ``None`` when not extracted.
    status : str
        LP solution status (e.g. ``"optimal"``, ``"infeasible"``).
    degenerate : bool
        ``True`` when the LP solution exhibits degeneracy (many zero or
        near-zero duals in binding constraints).
    zero_dual_hours : list[int]
        Hour indices where the per-hour dual (c5 or c7) is zero or
        negligibly small, indicating non-binding constraints.
    """

    c5: ndarray  # shape (T,)
    c7: ndarray  # shape (T,)
    c5_raw: ndarray  # shape (T, S)
    c7_raw: ndarray  # shape (T, S)
    c8: ndarray | None = None  # shape (S,)
    status: str = "synthetic"
    degenerate: bool = False
    zero_dual_hours: list[int] = field(default_factory=list)
