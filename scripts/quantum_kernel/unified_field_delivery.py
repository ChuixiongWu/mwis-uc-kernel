#!/usr/bin/env python3
"""Delivery channel: contract-distance measurement in physical kg units.

Provides the ``delivery_kg`` ``FieldChannel`` measuring relief or worsening of
contract-distance, especially around delivery windows.  Computes
``contract_distance_kg`` = actual_production_kg − contract_kg and emits
diagnostics labelling shortfall, exact-floor, or overproduction states.

Infeasible references are never silently treated as normal — they are always
flagged with ``contract_shortfall``.

Uses ``unified_field_contract.FieldChannel`` with name="delivery_kg",
unit="kg", dimension="mass".  The delivery scale is the full-day contract
(4500 kg), the largest physical scale among channels.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
for path in (ROOT, OUR_WORK):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.quantum_kernel.effective_kernel import (  # noqa: E402
    DEFAULT_CONTRACT_KG,
    EL_POWER_MW,
    EL_RATE_KG_PER_MWH,
    T_HOURS,
    count_el_on,
    kg_per_module_hour,
    min_module_hours_for_contract,
)
from scripts.quantum_kernel.unified_field_contract import (  # noqa: E402
    CHANNEL_DIMENSIONS,
    CHANNEL_UNITS,
    DEFAULT_SIGN_CONVENTION,
    FieldChannel,
)

# ---------------------------------------------------------------------------
# Physical constants (read-only, sourced from effective_kernel)
# ---------------------------------------------------------------------------

KG_PER_MODULE_HOUR: float = kg_per_module_hour()
"""H₂ produced by one fully dispatched EL module-hour (92.5 kg)."""

ZERO_EPS: float = 1e-9
"""Float tolerance for exact-floor / near-zero comparisons."""


# ---------------------------------------------------------------------------
# Core: H₂ mass from a commitment sample
# ---------------------------------------------------------------------------


def compute_schedule_h2_kg(
    sample: dict[str, int],
    *,
    kg_per_mh: float = KG_PER_MODULE_HOUR,
) -> float:
    """Maximum H₂ kg producible from a commitment schedule.

    Assumes every committed EL module-hour dispatches at full rated power.
    This is the *physical maximum* — the LP may dispatch less if storage or
    grid constraints bind.

    Args:
        sample: Commitment dict mapping ``"u_EL_{module}_{hour}"`` → 0/1.
        kg_per_mh: kg per module-hour.  Defaults to
            ``P_EL × η_EL = 92.5 kg``.
    """
    return float(count_el_on(sample)) * kg_per_mh


# ---------------------------------------------------------------------------
# Contract distance (signed, in kg)
# ---------------------------------------------------------------------------


def compute_contract_distance_kg(
    sample: dict[str, int],
    *,
    contract_kg: float = DEFAULT_CONTRACT_KG,
    kg_per_mh: float = KG_PER_MODULE_HOUR,
) -> float:
    """Signed contract distance: ``actual_kg − contract_kg``.

    * Positive  → overproduction (more H₂ than contract).
    * Negative  → shortfall (cannot physically meet contract).
    * Near-zero → at or very close to the contract floor.

    This is a pure-function, no-LP precheck — it uses the physical maximum,
    not the LP-dispatched production.
    """
    actual = compute_schedule_h2_kg(sample, kg_per_mh=kg_per_mh)
    return actual - contract_kg


# ---------------------------------------------------------------------------
# Contract diagnostics (comprehensive dict)
# ---------------------------------------------------------------------------


def contract_diagnostics(
    sample: dict[str, int],
    *,
    contract_kg: float = DEFAULT_CONTRACT_KG,
    delivery_hour: int | None = None,
    kg_per_mh: float = KG_PER_MODULE_HOUR,
) -> dict[str, Any]:
    """Full contract-distance diagnostics dict.

    Returns a dict with all fields required by the anti-overselection gate
    and downstream consumers (Tasks 11, 12, 15–18):

    * ``contract_kg`` — target contract mass.
    * ``actual_kg`` — maximum physical H₂ from the schedule.
    * ``contract_distance_kg`` — signed distance (actual − contract).
    * ``shortfall_kg`` — positive kg below contract; 0 if feasible.
    * ``excess_kg`` — positive kg above contract; 0 if at/below.
    * ``feasibility`` — ``"feasible"`` when ``actual >= contract``, else
      ``"infeasible"``.
    * ``min_module_hours_needed`` — absolute floor (ceil-division).
    * ``n_el_on_hours`` — total EL module-hours in the schedule.
    * ``delivery_hour`` — if supplied, the known delivery hour.
    * ``pre_delivery_kg`` — cumulative production up to (and including)
      the delivery hour (only when ``delivery_hour`` is set).
    * ``post_delivery_kg`` — remaining production after the delivery hour
      (only when ``delivery_hour`` is set).

    Infeasible references are **never** treated as normal — ``feasibility``
    is always ``"infeasible"`` and ``shortfall_kg`` is always positive when
    the contract cannot be met.
    """
    actual = compute_schedule_h2_kg(sample, kg_per_mh=kg_per_mh)
    distance = actual - contract_kg
    min_hours = min_module_hours_for_contract(contract_kg=contract_kg)
    n_on = count_el_on(sample)

    shortfall = max(0.0, contract_kg - actual)
    excess = max(0.0, actual - contract_kg)
    feasible = distance >= -ZERO_EPS

    diag: dict[str, Any] = {
        "contract_kg": contract_kg,
        "actual_kg": actual,
        "contract_distance_kg": distance,
        "shortfall_kg": shortfall,
        "excess_kg": excess,
        "feasibility": "feasible" if feasible else "infeasible",
        "min_module_hours_needed": min_hours,
        "n_el_on_hours": n_on,
    }

    # ── delivery-window awareness ──────────────────────────────────────
    if delivery_hour is not None:
        diag["delivery_hour"] = delivery_hour
        # Cumulative production up to and including the delivery hour.
        pre = 0.0
        for h in range(min(delivery_hour + 1, T_HOURS)):
            for m in range(6):
                pre += int(sample.get(f"u_EL_{m}_{h}", 0))
        pre_kg = pre * kg_per_mh
        post_kg = actual - pre_kg
        diag["pre_delivery_kg"] = pre_kg
        diag["post_delivery_kg"] = post_kg
        # Pre-delivery pressure: how much of the contract is covered by
        # production before/at the delivery hour.
        diag["pre_delivery_coverage_ratio"] = pre_kg / contract_kg if contract_kg > 0 else 0.0

    return diag


# ---------------------------------------------------------------------------
# Delivery metric (24-length pressure array)
# ---------------------------------------------------------------------------

def build_delivery_metric(
    sample: dict[str, int],
    *,
    delivery_kg_by_hour: dict[int, float] | None = None,
    contract_kg: float = DEFAULT_CONTRACT_KG,
    kg_per_mh: float = KG_PER_MODULE_HOUR,
) -> np.ndarray:
    """Build the 24-hour delivery-pressure metric array.

    Follows the same sign convention as the tank channel in
    ``resource_response.py``: **negative pressure = shortage/deficit**;
    **positive pressure = surplus/excess**.  This is required for the
    ``negative_dot_positive_relief`` convention to work correctly.

    ```
    delivered_cum[t] = Σ_{h=0}^{t} delivery[h]            [kg]
    surplus[t]       = delivered_cum[t] − contract_kg      [kg]
    pressure[t]      = surplus[t] / contract_kg            [dimensionless]
    ```

    * Negative pressure (t < delivery hour) → deficit: inserting production
      is rewarded (reduces shortage).
    * Zero or positive pressure → delivery already satisfied: deleting
      production may be rewarded (reduces excess).

    This is derived from the frozen spec in ``UNIFIED_FIELD_SCALING.md`` §3.4.
    The spec states ``deficit / Contract_kg``, but the sign-convention
    behaviour described there (positive response → negative dot product →
    positive relief) requires the metric to be **negative** when there is a
    delivery deficit, matching the tank-channel pattern where negative =
    shortage.  We use ``surplus / contract`` (= −deficit / contract) to
    satisfy the stated sign behaviour.
    """
    delivery = delivery_kg_by_hour or {T_HOURS - 1: contract_kg}
    delivered = np.array(
        [float(delivery.get(hour, 0.0)) for hour in range(T_HOURS)],
        dtype=float,
    )
    delivered_cum = np.cumsum(delivered)
    surplus = delivered_cum - contract_kg
    # Pressure: negative = deficit (shortage), positive = surplus (excess).
    pressure = surplus / contract_kg if contract_kg > 0 else np.zeros(T_HOURS)
    return pressure.astype(float)


def build_delivery_response(
    *,
    off_slots: list[Any] | tuple[Any, ...],
    on_slots: list[Any] | tuple[Any, ...],
    t_hours: int = T_HOURS,
    kg_per_mh: float = KG_PER_MODULE_HOUR,
) -> np.ndarray:
    """Build the 24-hour cumulative delivery-response array.

    Matches the tank response convention from ``resource_response.py``:
    deleting a module-hour reduces cumulative production from that hour
    onward; inserting increases it.  The response field is mapped against
    the delivery deficit metric via the relief dot-product.
    """
    response = np.zeros(t_hours, dtype=float)
    for slot in off_slots:
        response[slot.hour:] -= kg_per_mh
    for slot in on_slots:
        response[slot.hour:] += kg_per_mh
    return response


# ---------------------------------------------------------------------------
# Delivery channel construction
# ---------------------------------------------------------------------------


def build_delivery_channel(
    sample: dict[str, int],
    *,
    delivery_kg_by_hour: dict[int, float] | None = None,
    contract_kg: float = DEFAULT_CONTRACT_KG,
    kg_per_mh: float = KG_PER_MODULE_HOUR,
    sign_convention: str = DEFAULT_SIGN_CONVENTION,
) -> FieldChannel:
    """Build a ``FieldChannel`` with name="delivery_kg".

    The channel data is the per-hour delivery-pressure array (deficit /
    contract), consistent with the frozen scaling spec.  The channel carries
    physical metadata registered in ``CHANNEL_UNITS`` and
    ``CHANNEL_DIMENSIONS``.

    Args:
        sample: Commitment schedule.
        delivery_kg_by_hour: Optional sparse delivery schedule.
        contract_kg: Target daily contract mass.
        kg_per_mh: kg per module-hour.
        sign_convention: Canonical sign-convention label.

    Returns:
        A frozen ``FieldChannel`` suitable for unified-field assembly.
    """
    pressure = build_delivery_metric(
        sample,
        delivery_kg_by_hour=delivery_kg_by_hour,
        contract_kg=contract_kg,
        kg_per_mh=kg_per_mh,
    )
    return FieldChannel(
        name="delivery_kg",
        unit=CHANNEL_UNITS.get("delivery_kg", "kg"),
        dimension=CHANNEL_DIMENSIONS.get("delivery_kg", "mass"),
        data=pressure,
        sign_convention=sign_convention,
    )


# ---------------------------------------------------------------------------
# Delivery relief scoring
# ---------------------------------------------------------------------------


def delivery_relief(
    metric_delivery: np.ndarray,
    response_delivery: np.ndarray,
    delivery_scale_kg: float = DEFAULT_CONTRACT_KG,
) -> float:
    """Compute delivery-channel relief for a schedule excitation.

    Follows the frozen sign convention::

        delivery_relief = − dot(metric, response / delivery_scale)

    * Negative dot product (response opposes metric pressure) → positive
      relief → move weight **increases**.
    * Positive dot product (response amplifies pressure) → negative relief
      → move weight **decreases**.
    * Zero-scaling limit: ``delivery_scale → 0`` disables the channel
      (returns 0.0).

    Args:
        metric_delivery: 24-length delivery-pressure array (from
            ``build_delivery_metric``).
        response_delivery: 24-length cumulative production-displacement
            array (from ``build_delivery_response``).
        delivery_scale_kg: Normalization scale.  Defaults to the full-day
            contract (4500 kg), the largest physical scale among channels.
    """
    if delivery_scale_kg <= 0.0:
        return 0.0
    return -float(np.dot(metric_delivery, response_delivery / delivery_scale_kg))
