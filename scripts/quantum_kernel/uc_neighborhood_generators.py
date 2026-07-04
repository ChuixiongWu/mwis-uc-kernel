#!/usr/bin/env python3
"""UC neighbourhood move generators — 6 types beyond single/block shifts.

Each generator follows the same pattern as ``_generate_single_shifts()`` in
``unified_field_generators.py``: iterate candidate slots, compute price benefit,
build a response ``UnifiedField``, score via ``compute_unified_weight()``, and
wrap each move as a ``ResponseExcitation`` via ``wrap_response_excitation()``.

Move types
----------
1. **Cross-module unit-hour swap (2-opt)** — swap ``u_{i,t} ↔ u_{j,t}`` for
   i≠j at same hour.  Conservative; price benefit is zero but unified-field
   tank/grid/delivery channels contribute.  Literature: Smith et al. 2-opt swap.

2. **De-commitment window LS1** — de-commit module i for ``T_down = 4``
   consecutive hours.  Checks min-down-time.  Source: Todosijevic et al.
   (2016), Algorithm 6.

3. **De-commitment window LS2** — de-commit module i for 1 hour.  Simpler,
   higher move count.  Source: Todosijevic et al. (2016), Algorithm 7.

4. **k-unit exchange (k=2)** — de-commit 2 expensive modules, commit 2 cheap
   ones at the same hour(s).  Modules are ranked by average price across their
   ON hours.  Source: PyPSA modular exchange pattern.

5. **Delete/insert wrapper** — expose existing ``DeleteMove`` / ``InsertMove``
   through the unified-field pipeline.  Pure ON→OFF or OFF→ON excitations.

6. **Clustered integer move** — ``n_t → n_t ± 1`` at hour t for identical
   modules.  ``n_t`` is the total ON count at hour t.

Provides
--------
- ``generate_cross_module_swap_moves()``
- ``generate_dc_ls1_moves()``
- ``generate_dc_ls2_moves()``
- ``generate_k_exchange_moves()``
- ``generate_delete_insert_moves()``
- ``generate_clustered_integer_moves()``
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from scripts.quantum_kernel.effective_kernel import (
    EL_POWER_MW,
    N_EL,
    Slot,
    T_HOURS,
)
from scripts.quantum_kernel.resource_response import (
    ResponseExcitation,
)
from scripts.quantum_kernel.unified_field_contract import (
    UnifiedField,
    wrap_response_excitation,
)
from scripts.quantum_kernel.kernel_field_bridge import (
    _build_response_unified_field,
    _contiguous_windows,
    _hours_label,
)
from scripts.quantum_kernel.unified_field_weight import (
    UnifiedWeightResult,
    compute_unified_weight,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

T_DOWN: int = 4
"""Min-down-time window for LS1 de-commitment (Todosijevic 2016, Alg 6)."""

K_EXCHANGE: int = 2
"""Number of modules to exchange in k-unit exchange moves."""


# ---------------------------------------------------------------------------
# Helper: module average price ranking
# ---------------------------------------------------------------------------


def _module_avg_price(
    reference_sample: dict[str, int],
    prices: list[float],
) -> dict[int, float]:
    """Compute the average electricity price per module across its ON hours.

    Modules that are never ON get an average of ``max(prices) + 1`` so they
    sort as "cheapest" (we want to turn them ON, so a low avg is good).
    """
    max_price = float(max(prices)) if prices else 200.0
    avg: dict[int, float] = {}
    for m in range(N_EL):
        on_hours = [
            h
            for h in range(T_HOURS)
            if int(reference_sample.get(f"u_EL_{m}_{h}", 0))
        ]
        if on_hours:
            avg[m] = sum(float(prices[h]) for h in on_hours) / len(on_hours)
        else:
            # Module never ON → assign high avg (considered "expensive" to run
            # if turned on, but for ranking purposes we mark as cheap candidate)
            avg[m] = max_price + 1.0
    return avg


# ---------------------------------------------------------------------------
# 1. Cross-module unit-hour swap (2-opt)
# ---------------------------------------------------------------------------


def generate_cross_module_swap_moves(
    reference_sample: dict[str, int],
    prices: list[float],
    metric_uf: UnifiedField,
    budgets: dict[str, Any],
) -> tuple[list[ResponseExcitation], list[UnifiedWeightResult]]:
    """Generate cross-module unit-hour swap (2-opt) excitations.

    For every hour *t*, for every pair of modules (i, j) where module i is ON
    and module j is OFF, produce one conservative excitation::

        off_slots = (Slot(i, t),)    # turn module i OFF at hour t
        on_slots  = (Slot(j, t),)    # turn module j ON  at hour t

    The move is *conservative* (same-hour swap) — price benefit is zero.
    Unified-field tank, grid, and delivery channels provide the non-price
    scoring.

    Source: Smith et al. 2-opt swap pattern.
    """
    excitations: list[ResponseExcitation] = []
    weights: list[UnifiedWeightResult] = []

    for hour in range(T_HOURS):
        on_modules = [
            m
            for m in range(N_EL)
            if int(reference_sample.get(f"u_EL_{m}_{hour}", 0))
        ]
        off_modules = [
            m
            for m in range(N_EL)
            if not int(reference_sample.get(f"u_EL_{m}_{hour}", 0))
        ]

        for i in on_modules:
            for j in off_modules:
                off: tuple[Slot, ...] = (Slot(i, hour),)
                on: tuple[Slot, ...] = (Slot(j, hour),)

                # Same-hour swap → price benefit is zero
                price_benefit = EL_POWER_MW * (
                    float(prices[hour]) - float(prices[hour])
                )

                response_uf = _build_response_unified_field(off, on, budgets)

                weight_result = compute_unified_weight(
                    metric_uf, response_uf, price_benefit,
                    price_cap=budgets.get("price_cap"),
                )

                exc = wrap_response_excitation(
                    move_id=f"cm_swap_m{i}_to_m{j}_h{hour}",
                    unified=response_uf,
                    off_slots=off,
                    on_slots=on,
                    price_benefit=price_benefit,
                    weight=weight_result.total,
                )
                excitations.append(exc)
                weights.append(weight_result)

    return excitations, weights


# ---------------------------------------------------------------------------
# 2. De-commitment window LS1 (T_down = 4 consecutive hours)
# ---------------------------------------------------------------------------


def generate_dc_ls1_moves(
    reference_sample: dict[str, int],
    prices: list[float],
    metric_uf: UnifiedField,
    budgets: dict[str, Any],
    t_down: int = T_DOWN,
) -> tuple[list[ResponseExcitation], list[UnifiedWeightResult]]:
    """Generate de-commitment window LS1 excitations.

    For each module, find every contiguous ON window of length *t_down*.  Turn
    those slots OFF — pure de-commitment with no compensating ON slots::

        off_slots = (Slot(i, h), Slot(i, h+1), …, Slot(i, h+t_down-1))
        on_slots  = ()

    Price benefit = Σ (EL_POWER_MW × price[h]) over the window — the avoided
    electricity cost.

    Source: Todosijevic et al. (2016), Algorithm 6.
    """
    excitations: list[ResponseExcitation] = []
    weights: list[UnifiedWeightResult] = []

    for module in range(N_EL):
        on_slots_list = [
            Slot(module, h)
            for h in range(T_HOURS)
            if int(reference_sample.get(f"u_EL_{module}_{h}", 0))
        ]

        if len(on_slots_list) < t_down:
            continue

        windows = _contiguous_windows(on_slots_list, t_down)

        for window in windows:
            off: tuple[Slot, ...] = tuple(window)
            on: tuple[Slot, ...] = ()

            price_benefit = EL_POWER_MW * sum(
                float(prices[s.hour]) for s in off
            )

            response_uf = _build_response_unified_field(off, on, budgets)

            weight_result = compute_unified_weight(
                metric_uf, response_uf, price_benefit,
                price_cap=budgets.get("price_cap"),
            )

            exc = wrap_response_excitation(
                move_id=(
                    f"dc_ls1_m{module}"
                    f"_off{_hours_label(off)}"
                    f"_on"
                ),
                unified=response_uf,
                off_slots=off,
                on_slots=on,
                price_benefit=price_benefit,
                weight=weight_result.total,
            )
            excitations.append(exc)
            weights.append(weight_result)

    return excitations, weights


# ---------------------------------------------------------------------------
# 3. De-commitment window LS2 (1 hour)
# ---------------------------------------------------------------------------


def generate_dc_ls2_moves(
    reference_sample: dict[str, int],
    prices: list[float],
    metric_uf: UnifiedField,
    budgets: dict[str, Any],
) -> tuple[list[ResponseExcitation], list[UnifiedWeightResult]]:
    """Generate de-commitment window LS2 excitations.

    For every module-hour currently ON, produce a pure de-commitment
    excitation::

        off_slots = (Slot(module, hour),)
        on_slots  = ()

    Simpler than LS1; generates up to N_EL × T_HOURS = 144 candidate moves.

    Source: Todosijevic et al. (2016), Algorithm 7.
    """
    excitations: list[ResponseExcitation] = []
    weights: list[UnifiedWeightResult] = []

    for module in range(N_EL):
        for hour in range(T_HOURS):
            if not int(reference_sample.get(f"u_EL_{module}_{hour}", 0)):
                continue

            off: tuple[Slot, ...] = (Slot(module, hour),)
            on: tuple[Slot, ...] = ()

            price_benefit = EL_POWER_MW * float(prices[hour])

            response_uf = _build_response_unified_field(off, on, budgets)

            weight_result = compute_unified_weight(
                metric_uf, response_uf, price_benefit,
                price_cap=budgets.get("price_cap"),
            )

            exc = wrap_response_excitation(
                move_id=f"dc_ls2_m{module}_off{hour}_on",
                unified=response_uf,
                off_slots=off,
                on_slots=on,
                price_benefit=price_benefit,
                weight=weight_result.total,
            )
            excitations.append(exc)
            weights.append(weight_result)

    return excitations, weights


# ---------------------------------------------------------------------------
# 4. k-unit exchange (k=2)
# ---------------------------------------------------------------------------


def generate_k_exchange_moves(
    reference_sample: dict[str, int],
    prices: list[float],
    metric_uf: UnifiedField,
    budgets: dict[str, Any],
    k: int = K_EXCHANGE,
) -> tuple[list[ResponseExcitation], list[UnifiedWeightResult]]:
    """Generate k-unit exchange excitations.

    Modules are ranked by average electricity price across their ON hours
    (descending).  The *k* most expensive and *k* cheapest are identified.

    For each hour *t* where at least *k* expensive modules are ON **and** at
    least *k* cheap modules are OFF, produce one excitation::

        off_slots = k expensive-module slots at hour t  (turn OFF)
        on_slots  = k cheap-module slots at hour t      (turn ON)

    The move is conservative at the hour level (same-hour exchange), so the
    pure price benefit is zero.  Unified fields provide the ranking signal.

    Source: PyPSA modular exchange; k=2 per spec.
    """
    excitations: list[ResponseExcitation] = []
    weights: list[UnifiedWeightResult] = []

    if k < 1 or k > N_EL:
        raise ValueError(f"k must be in [1, {N_EL}], got {k}")

    avg_prices = _module_avg_price(reference_sample, prices)

    # Sort modules by average price: descending (expensive first)
    sorted_modules = sorted(
        range(N_EL), key=lambda m: avg_prices[m], reverse=True
    )
    expensive_set = set(sorted_modules[:k])
    cheap_set = set(sorted_modules[-k:])

    for hour in range(T_HOURS):
        exp_on = sorted(
            [m for m in expensive_set if int(reference_sample.get(f"u_EL_{m}_{hour}", 0))],
            key=lambda m: avg_prices[m],
            reverse=True,
        )
        chp_off = sorted(
            [m for m in cheap_set if not int(reference_sample.get(f"u_EL_{m}_{hour}", 0))],
            key=lambda m: avg_prices[m],
        )

        if len(exp_on) < k or len(chp_off) < k:
            continue

        # Take the top k expensive-ON and top k cheap-OFF
        exp_picks = exp_on[:k]
        chp_picks = chp_off[:k]

        off: tuple[Slot, ...] = tuple(Slot(m, hour) for m in exp_picks)
        on: tuple[Slot, ...] = tuple(Slot(m, hour) for m in chp_picks)

        # Same-hour k-for-k exchange → zero price benefit
        price_benefit = EL_POWER_MW * (
            k * float(prices[hour]) - k * float(prices[hour])
        )

        response_uf = _build_response_unified_field(off, on, budgets)

        weight_result = compute_unified_weight(
            metric_uf, response_uf, price_benefit,
            price_cap=budgets.get("price_cap"),
        )

        off_str = "_".join(str(m) for m in exp_picks)
        on_str = "_".join(str(m) for m in chp_picks)
        exc = wrap_response_excitation(
            move_id=f"kex_k{k}_m{off_str}_off{h}_m{on_str}_on{h}",
            unified=response_uf,
            off_slots=off,
            on_slots=on,
            price_benefit=price_benefit,
            weight=weight_result.total,
        )
        excitations.append(exc)
        weights.append(weight_result)

    return excitations, weights


# ---------------------------------------------------------------------------
# 5. Delete / Insert wrapper
# ---------------------------------------------------------------------------


def generate_delete_insert_moves(
    reference_sample: dict[str, int],
    prices: list[float],
    metric_uf: UnifiedField,
    budgets: dict[str, Any],
) -> tuple[list[ResponseExcitation], list[UnifiedWeightResult]]:
    """Generate delete and insert excitations through the unified-field pipeline.

    For each module-hour:
      - **Delete**: if the slot is ON, turn it OFF.  Price benefit = +cost
        (avoided purchase).  ``off_slots = (slot,)``, ``on_slots = ()``.
      - **Insert**: if the slot is OFF, turn it ON.  Price benefit = −cost
        (additional purchase).  ``off_slots = ()``, ``on_slots = (slot,)``.

    Exposes the spirit of ``DeleteMove`` / ``InsertMove`` from
    ``effective_kernel.py`` within the ``ResponseExcitation`` wrapper.

    Source: effective_kernel.py DeleteMove/InsertMove pattern.
    """
    excitations: list[ResponseExcitation] = []
    weights: list[UnifiedWeightResult] = []

    for module in range(N_EL):
        for hour in range(T_HOURS):
            if int(reference_sample.get(f"u_EL_{module}_{hour}", 0)):
                # ── Delete: turn OFF ──────────────────────────────────────
                off: tuple[Slot, ...] = (Slot(module, hour),)
                on: tuple[Slot, ...] = ()
                price_benefit = EL_POWER_MW * float(prices[hour])

                response_uf = _build_response_unified_field(off, on, budgets)

                weight_result = compute_unified_weight(
                    metric_uf, response_uf, price_benefit,
                    price_cap=budgets.get("price_cap"),
                )

                exc = wrap_response_excitation(
                    move_id=f"del_m{module}_off{hour}_on",
                    unified=response_uf,
                    off_slots=off,
                    on_slots=on,
                    price_benefit=price_benefit,
                    weight=weight_result.total,
                )
                excitations.append(exc)
                weights.append(weight_result)
            else:
                # ── Insert: turn ON ───────────────────────────────────────
                off: tuple[Slot, ...] = ()
                on: tuple[Slot, ...] = (Slot(module, hour),)
                price_benefit = -EL_POWER_MW * float(prices[hour])

                response_uf = _build_response_unified_field(off, on, budgets)

                weight_result = compute_unified_weight(
                    metric_uf, response_uf, price_benefit,
                    price_cap=budgets.get("price_cap"),
                )

                exc = wrap_response_excitation(
                    move_id=f"ins_m{module}_off_on{hour}",
                    unified=response_uf,
                    off_slots=off,
                    on_slots=on,
                    price_benefit=price_benefit,
                    weight=weight_result.total,
                )
                excitations.append(exc)
                weights.append(weight_result)

    return excitations, weights


# ---------------------------------------------------------------------------
# 6. Clustered integer move
# ---------------------------------------------------------------------------


def generate_clustered_integer_moves(
    reference_sample: dict[str, int],
    prices: list[float],
    metric_uf: UnifiedField,
    budgets: dict[str, Any],
) -> tuple[list[ResponseExcitation], list[UnifiedWeightResult]]:
    """Generate clustered-integer moves: ``n_t → n_t ± 1`` at each hour.

    All 6 modules are treated as identical.  For each hour *t*:

    - **n_t + 1**: turn ON one additional module (pick first available OFF slot).
      Price benefit = −EL_POWER_MW × price[t].

    - **n_t − 1**: turn OFF one module (pick first available ON slot).
      Price benefit = +EL_POWER_MW × price[t].

    ``n_t`` = total ON count at hour t across all 6 modules.

    Source: Unit-commitment integer neighbourhood (clustered formulation).
    """
    excitations: list[ResponseExcitation] = []
    weights: list[UnifiedWeightResult] = []

    for hour in range(T_HOURS):
        n_t = sum(
            1
            for m in range(N_EL)
            if int(reference_sample.get(f"u_EL_{m}_{hour}", 0))
        )

        # ── n_t + 1: turn ON one more module ──────────────────────────────
        if n_t < N_EL:
            off_modules = [
                m
                for m in range(N_EL)
                if not int(reference_sample.get(f"u_EL_{m}_{hour}", 0))
            ]
            if off_modules:
                m_on = off_modules[0]
                off: tuple[Slot, ...] = ()
                on: tuple[Slot, ...] = (Slot(m_on, hour),)
                price_benefit = -EL_POWER_MW * float(prices[hour])

                response_uf = _build_response_unified_field(off, on, budgets)

                weight_result = compute_unified_weight(
                    metric_uf, response_uf, price_benefit,
                    price_cap=budgets.get("price_cap"),
                )

                exc = wrap_response_excitation(
                    move_id=f"ci_plus1_nt{n_t}_h{hour}_m{m_on}",
                    unified=response_uf,
                    off_slots=off,
                    on_slots=on,
                    price_benefit=price_benefit,
                    weight=weight_result.total,
                )
                excitations.append(exc)
                weights.append(weight_result)

        # ── n_t − 1: turn OFF one module ──────────────────────────────────
        if n_t > 0:
            on_modules = [
                m
                for m in range(N_EL)
                if int(reference_sample.get(f"u_EL_{m}_{hour}", 0))
            ]
            if on_modules:
                m_off = on_modules[0]
                off: tuple[Slot, ...] = (Slot(m_off, hour),)
                on: tuple[Slot, ...] = ()
                price_benefit = EL_POWER_MW * float(prices[hour])

                response_uf = _build_response_unified_field(off, on, budgets)

                weight_result = compute_unified_weight(
                    metric_uf, response_uf, price_benefit,
                    price_cap=budgets.get("price_cap"),
                )

                exc = wrap_response_excitation(
                    move_id=f"ci_minus1_nt{n_t}_h{hour}_m{m_off}",
                    unified=response_uf,
                    off_slots=off,
                    on_slots=on,
                    price_benefit=price_benefit,
                    weight=weight_result.total,
                )
                excitations.append(exc)
                weights.append(weight_result)

    return excitations, weights
