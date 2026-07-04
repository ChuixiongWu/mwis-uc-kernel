#!/usr/bin/env python3
"""Unified-field tank channel with explicit delivery schedule.

Replaces the implicit ``{23: DEFAULT_CONTRACT_KG}`` hidden default in
``build_bottleneck_metric`` with a named ``DEFAULT_DELIVERY_SCHEDULE``
constant.  The tank channel is now explicitly parameterised by a delivery
schedule, validated against the contract target, and returned as a
``UnifiedField`` with diagnostic metadata.

See also:
    ``scripts/quantum_kernel/UNIFIED_FIELD_SCALING.md`` — Sec 3.1 (tank_kg channel)
    ``scripts/quantum_kernel/unified_field_contract.py`` — FieldChannel / UnifiedField
"""

from __future__ import annotations

import numpy as np

from scripts.quantum_kernel.effective_kernel import (
    DEFAULT_CONTRACT_KG,
    EL_POWER_MW,
    EL_RATE_KG_PER_MWH,
    T_HOURS,
)
from scripts.quantum_kernel.unified_field_contract import UnifiedField

# ---------------------------------------------------------------------------
# Named delivery-schedule default
# ---------------------------------------------------------------------------

#: Explicit default delivery schedule — single delivery of the full contract
#: at hour 23.  This preserves exactly the behaviour that was previously
#: encoded as ``{23: DEFAULT_CONTRACT_KG}`` inside ``build_bottleneck_metric()``.
DEFAULT_DELIVERY_SCHEDULE: dict[int, float] = {23: DEFAULT_CONTRACT_KG}

# ---------------------------------------------------------------------------
# Channel-building helpers
# ---------------------------------------------------------------------------


def _count_el_on_by_hour(
    sample: dict[str, int], t_hours: int = T_HOURS
) -> np.ndarray:
    """Count electrolyser modules ON at each hour."""
    counts = np.zeros(t_hours, dtype=float)
    for hour in range(t_hours):
        counts[hour] = sum(
            int(sample.get(f"u_EL_{module}_{hour}", 0)) for module in range(6)
        )
    return counts


def _delivery_array(
    delivery_kg_by_hour: dict[int, float] | None,
    t_hours: int = T_HOURS,
) -> np.ndarray:
    """Expand a sparse ``{hour: kg}`` dict into a dense (t_hours,) array."""
    source = delivery_kg_by_hour if delivery_kg_by_hour is not None else DEFAULT_DELIVERY_SCHEDULE
    return np.array(
        [float(source.get(hour, 0.0)) for hour in range(t_hours)], dtype=float
    )


def _validate_delivery_total(
    *,
    delivery_kg_by_hour: dict[int, float] | None,
    contract_kg: float,
) -> dict[str, float]:
    """Validate delivery schedule totals and build diagnostics dict.

    Returns a dict with keys ``delivery_hour``, ``delivery_kg_total``,
    ``contract_kg``, and ``mismatch_kg``.  A non-zero ``mismatch_kg``
    indicates the schedule does not satisfy the contract — this is
    recorded as an explicit diagnostic, never silently accepted.
    """
    source = delivery_kg_by_hour if delivery_kg_by_hour is not None else DEFAULT_DELIVERY_SCHEDULE
    delivery_hours = sorted(source.keys()) if source else []
    delivery_kg_total = sum(source.values()) if source else 0.0
    mismatch_kg = round(float(contract_kg) - delivery_kg_total, 6)

    return {
        "delivery_hour": delivery_hours if delivery_hours else [None],
        "delivery_kg_total": delivery_kg_total,
        "contract_kg": float(contract_kg),
        "mismatch_kg": mismatch_kg,
    }


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------


def build_tank_field(
    reference_sample: dict[str, int],
    *,
    delivery_kg_by_hour: dict[int, float] | None = None,
    contract_kg: float = DEFAULT_CONTRACT_KG,
    grid_capacity_mw: float | None = None,
) -> tuple[UnifiedField, dict[str, object]]:
    """Build a ``UnifiedField`` with tank and grid channels from a reference.

    The delivery schedule is **explicit** — there is no hidden default
    encoded inline.  When ``delivery_kg_by_hour`` is *None*, the
    ``DEFAULT_DELIVERY_SCHEDULE`` (hour-23 delivery of the full contract)
    is used.

    Args:
        reference_sample:  ``{u_EL_{mod}_{hour}: 0|1}`` dict.
        delivery_kg_by_hour:  Sparse ``{hour: kg}`` delivery schedule.
            Defaults to ``DEFAULT_DELIVERY_SCHEDULE``.
        contract_kg:  Target H₂ delivery contract (default 4500 kg).
        grid_capacity_mw:  Optional grid capacity for normalisation.

    Returns:
        A ``(unified_field, diagnostics)`` tuple.

        **unified_field** — ``UnifiedField`` with channels:

        * ``tank_kg`` — cumulative H₂ surplus pressure (24-array, unit ``kg``).
        * ``grid_mw`` — instantaneous grid load pressure (24-array, unit ``MW``).

        **diagnostics** — ``dict`` with keys:

        * ``delivery_hour`` — list of hours with deliveries (or ``[None]``).
        * ``delivery_kg_total`` — sum of all delivery entries.
        * ``contract_kg`` — target contract mass.
        * ``mismatch_kg`` — ``contract_kg − delivery_kg_total`` (0.0 = matched).

    Sign convention (per UFS-v1.0.0):
        Negative dot-product → positive relief → weight increases.
        Positive tank_pressure[t] → reference has surplus → deleting
        production is rewarded.  Negative → shortage → inserting is
        rewarded.
    """
    # ---- delivery -----------------------------------------------------------
    schedule = delivery_kg_by_hour if delivery_kg_by_hour is not None else DEFAULT_DELIVERY_SCHEDULE
    on_by_hour = _count_el_on_by_hour(reference_sample)
    production = on_by_hour * EL_POWER_MW * EL_RATE_KG_PER_MWH
    delivered = _delivery_array(schedule)
    tank_surplus = np.cumsum(production - delivered)
    kg_scale = EL_POWER_MW * EL_RATE_KG_PER_MWH
    tank_pressure = tank_surplus / kg_scale

    # ---- grid ---------------------------------------------------------------
    grid_load = on_by_hour * EL_POWER_MW
    if grid_capacity_mw is not None and grid_capacity_mw > 0:
        grid_pressure = grid_load / float(grid_capacity_mw)
    else:
        grid_pressure = (grid_load - float(np.mean(grid_load))) / EL_POWER_MW

    # ---- unified field ------------------------------------------------------
    unified = UnifiedField.from_channel_arrays(
        {
            "tank_kg": tank_pressure.astype(float),
            "grid_mw": grid_pressure.astype(float),
        },
        units={"tank_kg": "kg", "grid_mw": "MW"},
        dimensions={"tank_kg": "mass", "grid_mw": "power"},
    )

    # ---- diagnostics --------------------------------------------------------
    diag = _validate_delivery_total(
        delivery_kg_by_hour=delivery_kg_by_hour,
        contract_kg=contract_kg,
    )

    return unified, diag
