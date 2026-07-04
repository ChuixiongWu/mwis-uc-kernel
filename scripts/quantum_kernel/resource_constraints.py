#!/usr/bin/env python3
"""Resource-constraint generators for Layer 2 of the three-layer UFS-v2 architecture.

Four constraint families, each returning ``list[ResourceConstraint]``:

1. **TSP late-hour** — per-hour caps on late-hour ON concentration
   (4 constraints, replaces 2,666 pairwise conflict edges)
2. **Contract floor** — global minimum module-hour commitment
   (1 constraint, slack when reference already exceeds floor)
3. **Grid capacity** — per-hour grid import limit
   (up to 24 constraints, only when headroom exists)
4. **Tank bounds** — cumulative tank ceiling and floor
   (up to 48 constraints, full cumulative encoding)

All parameter values are sourced from ``rcd_step_1_params.json`` (T1 extraction).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from scripts.quantum_kernel.effective_kernel import (
    EL_POWER_MW,
    N_EL,
    Slot,
    T_HOURS,
    kg_per_module_hour,
)
from scripts.quantum_kernel.kernel_field_bridge import ResourceConstraint

# ---------------------------------------------------------------------------
# Parameters extracted from rcd_step_1_params.json (T1)
# ---------------------------------------------------------------------------

#: Grid import limit in MW (lp_economic_assumptions.json §grid.import_limit_mw).
DEFAULT_GRID_IMPORT_LIMIT_MW: float = 15.0

#: Absolute contract floor in EL module-hours
#: ceil(4500 kg / (5.0 MW × 18.5 kg/MWh)) = ceil(48.65) = 49.
DEFAULT_CONTRACT_FLOOR_HOURS: int = 49

#: H2 tank capacity in kg (system_capacities.json).
DEFAULT_TANK_CAPACITY_KG: float = 5000.0

#: H2 tank minimum in kg (system_capacities.json).
DEFAULT_TANK_MIN_KG: float = 500.0

#: Initial H2 inventory at hour 0 (kg).
DEFAULT_H2_INITIAL_KG: float = 2500.0

#: Terminal H2 inventory at hour 23 (kg).
DEFAULT_H2_TERMINAL_KG: float = 2500.0

#: H2 produced per EL module-hour at full dispatch (5.0 MW × 18.5 kg/MWh = 92.5 kg).
KG_PER_MODULE_HOUR: float = kg_per_module_hour()

#: Default late hours for TSP (Terminal Scarcity Penalty).
DEFAULT_LATE_HOURS: tuple[int, ...] = (20, 21, 22, 23)

#: Per-module electrolyser power in MW.
P_EL: float = EL_POWER_MW


# ---------------------------------------------------------------------------
# ON-hour extraction helpers
# ---------------------------------------------------------------------------


def _get_on_hours(exc: Any) -> set[int]:
    """Extract ON-slot hours from an excitation object.

    Args:
        exc: Excitation object with ``on_slots`` attribute (tuple of ``Slot``
            objects, each with ``.hour``), or with a ``move_id`` string.

    Returns:
        Set of integer hours where the excitation turns a module ON.
    """
    if hasattr(exc, "on_slots"):
        return {int(s.hour) for s in exc.on_slots}
    # Fallback: parse from move_id string
    if hasattr(exc, "move_id"):
        return _parse_on_hours_from_move_id(exc.move_id)
    return set()


def _get_off_hours(exc: Any) -> set[int]:
    """Extract OFF-slot hours from an excitation object."""
    if hasattr(exc, "off_slots"):
        return {int(s.hour) for s in exc.off_slots}
    return set()


def _parse_on_hours_from_move_id(move_id: str) -> set[int]:
    """Extract ON-hour values from a move_id string.

    Move IDs follow the pattern: ``rr_block_m0_off0_1_2_3_on20_21_22_23``
    where the ``_on`` section lists ON-slot hours separated by underscores.
    """
    import re

    m = re.search(r"_on_?(\d+(?:_\d+)*)", move_id)
    if not m:
        return set()
    return {int(h) for h in m.group(1).split("_")}


def _count_el_on_by_hour(sample: dict[str, int]) -> list[int]:
    """Count EL modules ON at each hour from a commitment sample.

    Args:
        sample: Dict keyed by slot keys like ``"u_EL_{module}_{hour}"``
            with values 0 or 1.

    Returns:
        List of length ``T_HOURS`` giving ON module count per hour.
    """
    counts = [0] * T_HOURS
    for hour in range(T_HOURS):
        counts[hour] = sum(
            int(sample.get(f"u_EL_{module}_{hour}", 0))
            for module in range(N_EL)
        )
    return counts


def _count_total_el_on(sample: dict[str, int]) -> int:
    """Count total EL module-hours ON in a commitment sample."""
    return sum(_count_el_on_by_hour(sample))


# ---------------------------------------------------------------------------
# Constraints 1: TSP late-hour per-hour caps
# ---------------------------------------------------------------------------


def generate_tsp_constraints(
    excitations: list,
    reference_sample: dict[str, int],
    late_hours: tuple[int, ...] = DEFAULT_LATE_HOURS,
) -> list[ResourceConstraint]:
    """Generate per-hour TSP constraints for late-hour ON concentration.

    For each late hour *h*, at most 1 excitation may have an ON slot at *h*.
    This replaces the 2,666 pairwise conflict edges that would otherwise be
    needed in the conflict graph.

    Args:
        excitations: List of excitation objects, each with ``on_slots``
            (tuple of ``Slot``) or ``move_id`` (string).
        reference_sample: Baseline commitment sample (used for diagnostics
            only; TSP constraints are independent of the reference).
        late_hours: Hours considered "late" for terminal scarcity.
            Default ``(20, 21, 22, 23)``.

    Returns:
        4 ``ResourceConstraint`` objects (one per late hour), each with
        ``per_hour=True``, sense ``"<="``, and RHS 1.0.
    """
    constraints: list[ResourceConstraint] = []

    for h in late_hours:
        coeffs: dict[str, float] = {}
        for exc in excitations:
            on_hours = _get_on_hours(exc)
            if h in on_hours:
                mid = exc.move_id if hasattr(exc, "move_id") else str(exc)
                coeffs[mid] = 1.0

        constraints.append(
            ResourceConstraint(
                name=f"tsp_h{h}",
                sense="<=",
                coefficients=coeffs,
                rhs=1.0,
                per_hour=True,
            )
        )

    return constraints


# ---------------------------------------------------------------------------
# Constraints 2: Contract floor (global)
# ---------------------------------------------------------------------------


def generate_contract_floor_constraint(
    excitations: list,
    reference_sample: dict[str, int],
    contract_floor: int = DEFAULT_CONTRACT_FLOOR_HOURS,
) -> list[ResourceConstraint]:
    """Generate a single global contract-floor constraint.

    The net change in total EL module-hours must keep the total at or above
    the absolute contract floor.  Each excitation's coefficient is its net
    ON-hour change (``len(on_slots) - len(off_slots)``).

    When the reference schedule already exceeds the floor, RHS is negative
    and the constraint is slack.

    Args:
        excitations: List of excitation objects with ``on_slots`` / ``off_slots``
            attributes (tuples of ``Slot``).
        reference_sample: Baseline commitment sample (``dict[str, int]``).
        contract_floor: Minimum total EL module-hours required.  Default 49.

    Returns:
        Single-element list with one ``ResourceConstraint``, sense ``">="``,
        ``per_hour=False``.
    """
    ref_on = _count_total_el_on(reference_sample)
    rhs = float(contract_floor - ref_on)

    coeffs: dict[str, float] = {}
    for exc in excitations:
        on_count = len(getattr(exc, "on_slots", ()))
        off_count = len(getattr(exc, "off_slots", ()))
        net_change = on_count - off_count
        if net_change != 0:
            mid = exc.move_id if hasattr(exc, "move_id") else str(exc)
            coeffs[mid] = float(net_change)

    return [
        ResourceConstraint(
            name="contract_floor",
            sense=">=",
            coefficients=coeffs,
            rhs=rhs,
            per_hour=False,
        )
    ]


# ---------------------------------------------------------------------------
# Constraints 3: Grid capacity (per-hour)
# ---------------------------------------------------------------------------


def generate_grid_constraints(
    excitations: list,
    reference_sample: dict[str, int],
    grid_import_limit_mw: float = DEFAULT_GRID_IMPORT_LIMIT_MW,
    p_el: float = P_EL,
) -> list[ResourceConstraint]:
    """Generate per-hour grid import capacity constraints.

    For each hour *h*, the net EL load after applying selected moves must not
    exceed the grid import limit.  Only hours where headroom exists
    (RHS < ``P_EL * N_EL``) are included.

    Each excitation's coefficient at hour *h* is:
        ``(modules ON after at h - modules ON before at h) * P_EL``

    which equals ``P_EL * (#on_slots_at_h - #off_slots_at_h)``.

    Args:
        excitations: List of excitation objects with ``on_slots`` / ``off_slots``.
        reference_sample: Baseline commitment sample.
        grid_import_limit_mw: Grid import cap in MW.  Default 15.0.
        p_el: Per-module electrolyser power in MW.  Default 5.0.

    Returns:
        Up to 24 ``ResourceConstraint`` objects, ``per_hour=True``, sense ``"<="``.
    """
    baseline_by_hour = _count_el_on_by_hour(reference_sample)

    constraints: list[ResourceConstraint] = []

    for h in range(T_HOURS):
        baseline_load_mw = baseline_by_hour[h] * p_el
        rhs = grid_import_limit_mw - baseline_load_mw

        # Only add if constraint could be binding (headroom less than
        # the maximum possible load increase from turning on all modules).
        if rhs >= p_el * N_EL:
            continue

        coeffs: dict[str, float] = {}
        for exc in excitations:
            on_at_h = sum(1 for s in getattr(exc, "on_slots", ()) if int(s.hour) == h)
            off_at_h = sum(1 for s in getattr(exc, "off_slots", ()) if int(s.hour) == h)
            net_change_modules = on_at_h - off_at_h
            if net_change_modules != 0:
                mid = exc.move_id if hasattr(exc, "move_id") else str(exc)
                coeffs[mid] = float(net_change_modules) * p_el

        constraints.append(
            ResourceConstraint(
                name=f"grid_h{h}",
                sense="<=",
                coefficients=coeffs,
                rhs=rhs,
                per_hour=True,
            )
        )

    return constraints


# ---------------------------------------------------------------------------
# Constraints 4: Tank bounds (cumulative, Option A)
# ---------------------------------------------------------------------------


def _compute_baseline_tank_trajectory(
    reference_sample: dict[str, int],
    h2_initial_kg: float = DEFAULT_H2_INITIAL_KG,
    kg_per_module_hour_val: float = KG_PER_MODULE_HOUR,
) -> np.ndarray:
    """Compute baseline tank trajectory with constant-offtake approximation.

    **Approximation**: Offtake (H2 sales + FC consumption) is assumed
    constant across the 24 hours.  Total offtake equals total production
    because initial and terminal tank levels are equal (2,500 kg).

    This is a simplification — the true offtake pattern depends on the LP
    dispatch and varies with prices, wind, and grid constraints.  However,
    for the purpose of linear resource constraints that bound the *marginal*
    effect of excitation selection, the constant-offtake approximation
    captures the first-order tank response.

    Args:
        reference_sample: Baseline commitment sample.
        h2_initial_kg: Starting tank level at hour 0 (default 2500.0).
        kg_per_module_hour_val: H2 produced per module-hour (default 92.5).

    Returns:
        Array of shape (T_HOURS,) — baseline tank level at the *end* of
        each hour (i.e., after production and offtake during that hour).
    """
    on_by_hour = _count_el_on_by_hour(reference_sample)
    total_on = sum(on_by_hour)
    total_production_kg = total_on * kg_per_module_hour_val
    # Constant offtake ensures tank[23] == h2_initial when start == end
    avg_offtake_per_hour = total_production_kg / T_HOURS

    tank = np.zeros(T_HOURS, dtype=float)
    level = h2_initial_kg
    for h in range(T_HOURS):
        production = on_by_hour[h] * kg_per_module_hour_val
        level += production - avg_offtake_per_hour
        tank[h] = level

    return tank


def _compute_excitation_cumulative_changes(
    excitations: list,
    kg_per_module_hour_val: float = KG_PER_MODULE_HOUR,
) -> dict[str, np.ndarray]:
    """Compute cumulative production-change vectors for each excitation.

    For each excitation, the raw per-hour production change is:
        ``kg_per_module_hour * (#on_at_h - #off_at_h)``

    The cumulative change at hour *t* is the sum of raw changes from
    hour 0 through *t* (inclusive).

    Args:
        excitations: List of excitation objects.
        kg_per_module_hour_val: H2 produced per module-hour (default 92.5).

    Returns:
        Dict mapping ``move_id`` → cumulative-change array of shape (T_HOURS,).
    """
    result: dict[str, np.ndarray] = {}

    for exc in excitations:
        mid = exc.move_id if hasattr(exc, "move_id") else str(exc)

        raw_change = np.zeros(T_HOURS, dtype=float)
        on_slots = getattr(exc, "on_slots", ())
        off_slots = getattr(exc, "off_slots", ())

        for s in on_slots:
            raw_change[int(s.hour)] += kg_per_module_hour_val
        for s in off_slots:
            raw_change[int(s.hour)] -= kg_per_module_hour_val

        cum_change = np.cumsum(raw_change)
        result[mid] = cum_change

    return result


def generate_tank_constraints(
    excitations: list,
    reference_sample: dict[str, int],
    tank_capacity_kg: float = DEFAULT_TANK_CAPACITY_KG,
    tank_min_kg: float = DEFAULT_TANK_MIN_KG,
    h2_initial_kg: float = DEFAULT_H2_INITIAL_KG,
    kg_per_module_hour_val: float = KG_PER_MODULE_HOUR,
) -> list[ResourceConstraint]:
    """Generate cumulative tank ceiling and floor constraints (Option A).

    **Encoding**: For each hour *t* in 0..23:

        ``tank_min <= baseline_tank[t] + Σ coeff_i[t] * x_i <= tank_max``

    where ``coeff_i[t]`` is the cumulative net production change of
    excitation *i* from hour 0 through *t*.

    **Approximation**: Offtake (H2 sales + FC consumption) is assumed
    constant across all 24 hours.  The true offtake pattern depends on
    the LP re-dispatch (which varies with prices, wind, grid) and is
    only exactly known after the LP solve.  The constant-offtake
    approximation captures the first-order tank response to production
    changes induced by selected excitations.

    Tank floor constraints are slack on both reference schedules
    (chrono_114 and cheapest_80) because initial H2 inventory (2,500 kg)
    far exceeds the floor (500 kg).  They are included for completeness
    and for schedules that start near the floor.

    Args:
        excitations: List of excitation objects with ``on_slots`` / ``off_slots``.
        reference_sample: Baseline commitment sample (``dict[str, int]``).
        tank_capacity_kg: Tank ceiling in kg (default 5000.0).
        tank_min_kg: Tank floor in kg (default 500.0).
        h2_initial_kg: Starting H2 inventory at hour 0 (default 2500.0).
        kg_per_module_hour_val: H2 per module-hour (default 92.5).

    Returns:
        Up to 48 ``ResourceConstraint`` objects (ceiling + floor per hour),
        ``per_hour=True``.
    """
    baseline_tank = _compute_baseline_tank_trajectory(
        reference_sample,
        h2_initial_kg=h2_initial_kg,
        kg_per_module_hour_val=kg_per_module_hour_val,
    )
    cum_changes = _compute_excitation_cumulative_changes(
        excitations,
        kg_per_module_hour_val=kg_per_module_hour_val,
    )

    constraints: list[ResourceConstraint] = []

    for t in range(T_HOURS):
        bl = baseline_tank[t]

        # --- Ceiling constraint (tank <= capacity) ---
        ceiling_coeffs: dict[str, float] = {}
        for mid, cum in cum_changes.items():
            val = float(cum[t])
            if abs(val) > 1e-12:
                ceiling_coeffs[mid] = val

        # RHS: how much room before hitting the ceiling
        ceiling_rhs = tank_capacity_kg - bl
        constraints.append(
            ResourceConstraint(
                name=f"tank_ceiling_h{t}",
                sense="<=",
                coefficients=ceiling_coeffs,
                rhs=ceiling_rhs,
                per_hour=True,
            )
        )

        # --- Floor constraint (tank >= min) ---
        floor_coeffs: dict[str, float] = {}
        for mid, cum in cum_changes.items():
            val = float(cum[t])
            if abs(val) > 1e-12:
                floor_coeffs[mid] = val

        # RHS: how much room before hitting the floor
        #   baseline_tank[t] + Σ coeff * x >= tank_min
        #   → Σ coeff * x >= tank_min - baseline_tank[t]
        floor_rhs = tank_min_kg - bl
        constraints.append(
            ResourceConstraint(
                name=f"tank_floor_h{t}",
                sense=">=",
                coefficients=floor_coeffs,
                rhs=floor_rhs,
                per_hour=True,
            )
        )

    return constraints


# ---------------------------------------------------------------------------
# Convenience: all constraints at once
# ---------------------------------------------------------------------------


def generate_all_resource_constraints(
    excitations: list,
    reference_sample: dict[str, int],
    *,
    late_hours: tuple[int, ...] = DEFAULT_LATE_HOURS,
    contract_floor: int = DEFAULT_CONTRACT_FLOOR_HOURS,
    grid_import_limit_mw: float = DEFAULT_GRID_IMPORT_LIMIT_MW,
    tank_capacity_kg: float = DEFAULT_TANK_CAPACITY_KG,
    tank_min_kg: float = DEFAULT_TANK_MIN_KG,
    h2_initial_kg: float = DEFAULT_H2_INITIAL_KG,
) -> list[ResourceConstraint]:
    """Generate all four constraint families in a single call.

    Returns the concatenated list of all ``ResourceConstraint`` objects:
    TSP (4) + contract floor (1) + grid (≤24) + tank (≤48).

    Args:
        excitations: List of excitation objects.
        reference_sample: Baseline commitment sample.
        late_hours: Hours for TSP constraints (default 20,21,22,23).
        contract_floor: Minimum EL module-hours (default 49).
        grid_import_limit_mw: Grid import cap in MW (default 15.0).
        tank_capacity_kg: Tank ceiling in kg (default 5000.0).
        tank_min_kg: Tank floor in kg (default 500.0).
        h2_initial_kg: Starting tank level (default 2500.0).

    Returns:
        Complete list of ``ResourceConstraint`` objects.
    """
    constraints: list[ResourceConstraint] = []
    constraints.extend(
        generate_tsp_constraints(excitations, reference_sample, late_hours=late_hours)
    )
    constraints.extend(
        generate_contract_floor_constraint(
            excitations, reference_sample, contract_floor=contract_floor
        )
    )
    constraints.extend(
        generate_grid_constraints(
            excitations,
            reference_sample,
            grid_import_limit_mw=grid_import_limit_mw,
        )
    )
    constraints.extend(
        generate_tank_constraints(
            excitations,
            reference_sample,
            tank_capacity_kg=tank_capacity_kg,
            tank_min_kg=tank_min_kg,
            h2_initial_kg=h2_initial_kg,
        )
    )
    return constraints
