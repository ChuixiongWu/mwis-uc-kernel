#!/usr/bin/env python3
"""Contract feasibility margin — per-move marginal contribution scoring channel.

Measures per-move marginal contribution to contract feasibility using simple
module-hour counting (no LP solves).  ON moves (add module-hours) on
below-floor days get positive margin; OFF moves (remove module-hours) get
negative.  Well-above-floor moves get near-zero.

Integrates as a ``feasibility_margin`` channel key in
:func:`~unified_field_weight.compute_unified_weight` via the standard relief
formula ``relief = −dot(metric, response / scale)``.

Contract floor: 49 EL module-hours (matching DEFAULT_CONTRACT_FLOOR_HOURS in
``resource_constraints.py``).

Provides:
  - ``compute_feasibility_margin()`` — scalar margin from on/off slots
  - ``count_module_hours()`` — count total EL ON hours from a reference sample
  - ``build_feasibility_metric()`` — 24h metric array for ``compute_unified_weight()``
  - ``build_feasibility_response()`` — 24h response array for ``compute_unified_weight()``
"""

from __future__ import annotations

import numpy as np

#: Absolute contract floor in EL module-hours (matching resource_constraints).
CONTRACT_FLOOR_HOURS: int = 49

#: Number of electrolyser modules (matching effective_kernel.N_EL).
N_MODULES: int = 6

#: Planning horizon in hours (matching effective_kernel.T_HOURS).
T_HOURS: int = 24


# ---------------------------------------------------------------------------
# Core scalar computation
# ---------------------------------------------------------------------------


def compute_feasibility_margin(
    on_slots: tuple | list,
    off_slots: tuple | list,
    reference_module_hours: float | int,
    contract_floor_hours: float = CONTRACT_FLOOR_HOURS,
) -> float:
    """Compute per-move marginal contribution to contract feasibility.

    Uses simple module-hour counting — no LP solves.  The margin is the
    product of (a) the reference deficit below the contract floor, and
    (b) the net ON-hour change of the move, normalised by the contract
    floor.

    Args:
        on_slots: Sequence of ``Slot``-like objects (must have ``.hour``).
        off_slots: Sequence of ``Slot``-like objects (must have ``.hour``).
        reference_module_hours: Total EL module-hours ON in the current
            commitment schedule.
        contract_floor_hours: Minimum module-hours for daily H₂ contract.
            Default 49.

    Returns:
        Signed float — positive when the move helps feasibility (ON moves
        below the floor), negative when it hurts (OFF moves below the
        floor), near-zero when already above the floor.
    """
    delta = float(len(on_slots) - len(off_slots))
    deficit = max(0.0, contract_floor_hours - float(reference_module_hours))
    return deficit * delta / contract_floor_hours


# ---------------------------------------------------------------------------
# Reference sample helpers
# ---------------------------------------------------------------------------


def count_module_hours(
    reference_sample: dict[str, int],
    n_modules: int = N_MODULES,
    n_hours: int = T_HOURS,
) -> int:
    """Count total EL module-hours ON in a commitment sample.

    Args:
        reference_sample: Dict keyed by ``"u_EL_{module}_{hour}"`` with
            values 0 or 1.
        n_modules: Number of electrolyser modules.  Default 6.
        n_hours: Planning horizon in hours.  Default 24.

    Returns:
        Integer total of all EL module-hours where ``u_EL = 1``.
    """
    total = 0
    for m in range(n_modules):
        for h in range(n_hours):
            total += int(reference_sample.get(f"u_EL_{m}_{h}", 0))
    return total


# ---------------------------------------------------------------------------
# Unified-field metric / response array builders
# ---------------------------------------------------------------------------


def build_feasibility_metric(
    reference_module_hours: float | int,
    contract_floor_hours: float = CONTRACT_FLOOR_HOURS,
    n_hours: int = T_HOURS,
) -> np.ndarray:
    """Build 24h metric array encoding contract feasibility deficit pressure.

    Each element is ``−deficit`` (negative when below floor, zero when
    above), where ``deficit = max(0, contract_floor − reference)``.

    When fed through the standard relief formula
    ``relief = −dot(metric, response / scale)`` with
    ``scale = contract_floor_hours``, this yields:

        ``relief = deficit × delta / contract_floor``

    which is positive for ON moves below the floor and negative for OFF
    moves below the floor.

    Args:
        reference_module_hours: Total EL module-hours ON.
        contract_floor_hours: Contract floor (default 49).
        n_hours: Number of hours in the planning horizon (default 24).

    Returns:
        Shape ``(n_hours,)`` float64 array — uniform deficit pressure.
    """
    deficit = max(0.0, contract_floor_hours - float(reference_module_hours))
    return np.full(n_hours, -deficit, dtype=float)


def build_feasibility_response(
    on_slots: tuple | list,
    off_slots: tuple | list,
    n_hours: int = T_HOURS,
) -> np.ndarray:
    """Build 24h response array encoding per-hour module-hour changes.

    Each ON slot contributes ``+1`` at its hour; each OFF slot contributes
    ``−1`` at its hour.

    Args:
        on_slots: Sequence of ``Slot``-like objects (must have ``.hour``).
        off_slots: Sequence of ``Slot``-like objects (must have ``.hour``).
        n_hours: Number of hours (default 24).

    Returns:
        Shape ``(n_hours,)`` float64 array.
    """
    response = np.zeros(n_hours, dtype=float)
    for slot in on_slots:
        response[int(slot.hour)] += 1.0
    for slot in off_slots:
        response[int(slot.hour)] -= 1.0
    return response
