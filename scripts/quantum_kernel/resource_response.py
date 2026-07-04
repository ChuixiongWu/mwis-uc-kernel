#!/usr/bin/env python3
"""Resource-response excitation kernel prototype.

This module keeps LP repair out of the inner loop.  A schedule excitation is
mapped to deterministic resource-response fields: cumulative H2 tank response
and instantaneous grid-load response.  A reference bottleneck metric then turns
that field into an MWIS-ready node weight.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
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
    EL_POWER_MW,
    EL_RATE_KG_PER_MWH,
    Slot,
    T_HOURS,
    build_cheapest_fill_reference,
    build_chronological_fill_reference,
    load_prices_for_day,
)
from scripts.quantum_kernel.unified_field_tank import (  # noqa: E402
    DEFAULT_DELIVERY_SCHEDULE,
)


def _count_el_on_by_hour(sample: dict[str, int], t_hours: int = T_HOURS) -> np.ndarray:
    counts = np.zeros(t_hours, dtype=float)
    for hour in range(t_hours):
        counts[hour] = sum(int(sample.get(f"u_EL_{module}_{hour}", 0)) for module in range(6))
    return counts


def _compute_grid_pressure(
    on_by_hour: np.ndarray,
    *,
    capacity_mw: float | None = None,
    capacity_source: str = "parameter",
    el_power_mw: float = EL_POWER_MW,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute grid pressure from EL module count, using physical headroom.

    **Primary path (capacity available):**
        headroom_hour = capacity_mw - load_mw   (MW)
        grid_pressure = load_mw / capacity_mw    (dimensionless utilisation)

    Low headroom → high pressure → positive field value → relief from
    moving away = weight increase.  This matches the sign convention in
    ``ResourceMetric`` and the unified-field ``negative_dot_positive_relief``
    contract.

    **Fallback path (capacity absent):**
        Mean-centered:  grid_pressure = (load_mw - mean(load)) / el_power_mw
        Diagnostic ``fallback_mode: true, capacity_missing: true`` is emitted.

    Parameters
    ----------
    on_by_hour : shape (24,) float
        Number of EL modules ON per hour.
    capacity_mw : float or None
        Grid connection capacity in MW.  When ``None`` or ≤ 0, the
        mean-centered fallback is used.
    capacity_source : str
        Label documenting where *capacity_mw* came from.  Expected values:
        ``"parameter"`` (explicit kwarg), ``"lp_repair_grid_cap"`` (from
        C5 dual/LP config), ``"wind_capacity_mw"`` (d.config), or ``"none"``
        (fallback).  Stored in diagnostics for traceability.
    el_power_mw : float
        Per-module electrolyser rated power (default ``EL_POWER_MW = 5.0``).

    Returns
    -------
    grid_pressure : np.ndarray
        shape (24,) float — per-hour grid pressure.
    diagnostics : dict
        Keys: ``capacity_mw``, ``capacity_source``, ``fallback_mode``,
        ``capacity_missing``, ``headroom_mw`` (list[float] or None),
        ``headroom_min_mw``, ``headroom_max_mw``, and fallback-specific
        entries when capacity is absent.
    """
    grid_load = on_by_hour * el_power_mw

    if capacity_mw is not None and capacity_mw > 0:
        headroom_mw = float(capacity_mw) - grid_load
        grid_pressure = grid_load / float(capacity_mw)
        diagnostics: dict[str, Any] = {
            "capacity_mw": float(capacity_mw),
            "capacity_source": capacity_source,
            "fallback_mode": False,
            "capacity_missing": False,
            "headroom_mw": [float(h) for h in headroom_mw],
            "headroom_min_mw": float(np.min(headroom_mw)),
            "headroom_max_mw": float(np.max(headroom_mw)),
            "headroom_note": (
                "headroom_hour = capacity_mw - load_mw; "
                "low headroom → high utilisation/pressure; "
                "pressure = load_mw / capacity_mw = 1 − headroom / capacity"
            ),
        }
    else:
        grid_pressure = (grid_load - float(np.mean(grid_load))) / el_power_mw
        diagnostics = {
            "capacity_mw": None,
            "capacity_source": "none",
            "fallback_mode": True,
            "capacity_missing": True,
            "headroom_mw": None,
            "headroom_min_mw": None,
            "headroom_max_mw": None,
            "fallback_method": "mean_centered",
            "fallback_normalization_mw": float(el_power_mw),
            "fallback_note": (
                "grid_pressure = (load − mean(load)) / P_EL; "
                "no physical capacity headroom available"
            ),
        }

    return grid_pressure.astype(float), diagnostics


@dataclass(frozen=True)
class ResourceMetric:
    """Per-hour bottleneck pressure for resource-response scoring.

    Positive entries mean excess pressure on that resource, so a positive
    response worsens it and a negative response relieves it.  Negative entries
    mean shortage pressure.  The first prototype uses only tank inventory and
    grid load channels.

    Attributes:
        tank_kg: Per-hour tank inventory pressure (kg-equivalent module-hours).
        grid_mw: Per-hour grid load pressure (dimensionless utilisation ratio
            when capacity is known, or mean-centred module-count deviation
            when capacity is absent).
        grid_diagnostics: Optional dict with ``capacity_mw``, ``capacity_source``,
            ``fallback_mode``, ``capacity_missing``, ``headroom_mw``, and
            related fields.  ``None`` when not populated (e.g. manual
            construction in tests).
    """

    tank_kg: np.ndarray
    grid_mw: np.ndarray
    grid_diagnostics: dict[str, Any] | None = None


@dataclass(frozen=True)
class ResponseExcitation:
    """MWIS-ready resource-response excitation node."""

    move_id: str
    off_slots: tuple[Slot, ...]
    on_slots: tuple[Slot, ...]
    price_benefit: float
    response: dict[str, np.ndarray]
    weight: float

    @property
    def touched_slots(self) -> set[Slot]:
        return set(self.off_slots) | set(self.on_slots)

    @property
    def dual_score(self) -> None:
        return None

    def to_json(self) -> dict[str, Any]:
        return {
            "move_id": self.move_id,
            "move_type": "resource_response",
            "off_slots": [{"module": s.module, "hour": s.hour} for s in self.off_slots],
            "on_slots": [{"module": s.module, "hour": s.hour} for s in self.on_slots],
            "price_benefit": self.price_benefit,
            "weight": self.weight,
            "response": {k: [float(x) for x in v] for k, v in self.response.items()},
        }


def build_bottleneck_metric(
    reference_sample: dict[str, int],
    *,
    delivery_kg_by_hour: dict[int, float] | None = None,
    grid_capacity_mw: float | None = None,
    grid_capacity_source: str = "parameter",
) -> ResourceMetric:
    """Build a static reference bottleneck-pressure metric.

    The tank channel is a cumulative surplus pressure: positive values mean the
    reference has accumulated H2 surplus by that hour, so deleting production is
    rewarded; negative values mean shortage pressure, so inserting production is
    rewarded.

    The grid channel is instantaneous load pressure from EL module count.
    When *grid_capacity_mw* is provided (> 0), the metric uses physical
    headroom::

        headroom_hour = capacity_mw − load_mw   [MW]
        grid_pressure = load_mw / capacity_mw    [dimensionless]

    Low headroom → high pressure → positive field value → relief from
    moving away = weight increase.  This matches the ``ResourceMetric`` sign
    convention and the unified-field ``negative_dot_positive_relief`` contract.

    When *grid_capacity_mw* is ``None`` or ≤ 0, the metric falls back to
    mean-centered module-count deviation and emits ``fallback_mode: true``
    in ``grid_diagnostics``.

    The default delivery schedule is ``DEFAULT_DELIVERY_SCHEDULE`` —
    single delivery of the full contract at hour 23.

    Parameters
    ----------
    reference_sample : dict
        Commitment dictionary ``{u_EL_{m}_{t}: 0|1, ...}``.
    delivery_kg_by_hour : dict or None
        Hour → cumulative H2 delivery in kg.
    grid_capacity_mw : float or None
        Grid connection capacity in MW.  Source documented via
        *grid_capacity_source*.
    grid_capacity_source : str
        Label documenting where *grid_capacity_mw* came from.  Suggested:
        ``"parameter"`` (explicit kwarg), ``"lp_repair_grid_cap"``
        (from C5 LP config), ``"wind_capacity_mw"`` (from d.config).
        Stored in ``grid_diagnostics`` for traceability.

    Returns
    -------
    ResourceMetric
        Per-hour bottleneck pressures with ``grid_diagnostics`` dict
        attached (contains capacity_mw, capacity_source, fallback_mode,
        headroom_mw, etc.).
    """

    delivery = delivery_kg_by_hour or DEFAULT_DELIVERY_SCHEDULE
    on_by_hour = _count_el_on_by_hour(reference_sample)
    production = on_by_hour * EL_POWER_MW * EL_RATE_KG_PER_MWH
    delivered = np.array([float(delivery.get(hour, 0.0)) for hour in range(T_HOURS)], dtype=float)
    tank_surplus = np.cumsum(production - delivered)
    kg_scale = EL_POWER_MW * EL_RATE_KG_PER_MWH
    tank_pressure = tank_surplus / kg_scale

    grid_pressure, grid_diagnostics = _compute_grid_pressure(
        on_by_hour,
        capacity_mw=grid_capacity_mw,
        capacity_source=grid_capacity_source,
    )

    return ResourceMetric(
        tank_kg=tank_pressure.astype(float),
        grid_mw=grid_pressure.astype(float),
        grid_diagnostics=grid_diagnostics,
    )


def _slot_tuple(slots: list[Slot] | tuple[Slot, ...]) -> tuple[Slot, ...]:
    return tuple(slots)


def response_fields(
    *,
    off_slots: list[Slot] | tuple[Slot, ...],
    on_slots: list[Slot] | tuple[Slot, ...],
    t_hours: int = T_HOURS,
) -> dict[str, np.ndarray]:
    """Return deterministic Green-response fields for one excitation."""

    tank = np.zeros(t_hours, dtype=float)
    grid = np.zeros(t_hours, dtype=float)
    kg_per_module_hour = EL_POWER_MW * EL_RATE_KG_PER_MWH

    for slot in off_slots:
        tank[slot.hour:] -= kg_per_module_hour
        grid[slot.hour] -= EL_POWER_MW
    for slot in on_slots:
        tank[slot.hour:] += kg_per_module_hour
        grid[slot.hour] += EL_POWER_MW
    return {"tank_kg": tank, "grid_mw": grid}


def response_weight(
    excitation: ResponseExcitation,
    metric: ResourceMetric,
    *,
    tank_scale_kg: float | None = None,
    grid_scale_mw: float | None = None,
) -> float:
    """Score one response field against a reference bottleneck metric."""

    tank_scale = tank_scale_kg or (EL_POWER_MW * EL_RATE_KG_PER_MWH)
    grid_scale = grid_scale_mw or EL_POWER_MW
    tank_relief = -float(np.dot(metric.tank_kg, excitation.response["tank_kg"] / tank_scale))
    grid_relief = -float(np.dot(metric.grid_mw, excitation.response["grid_mw"] / grid_scale))
    return float(excitation.price_benefit + tank_relief + grid_relief)


def build_shift_excitation(
    move_id: str,
    *,
    off_slots: list[Slot] | tuple[Slot, ...],
    on_slots: list[Slot] | tuple[Slot, ...],
    prices: list[float],
    metric: ResourceMetric | None = None,
) -> ResponseExcitation:
    """Build a single or composite production-shift excitation."""

    off = _slot_tuple(off_slots)
    on = _slot_tuple(on_slots)
    price_benefit = EL_POWER_MW * (
        sum(float(prices[s.hour]) for s in off) - sum(float(prices[s.hour]) for s in on)
    )
    response = response_fields(off_slots=off, on_slots=on)
    provisional = ResponseExcitation(
        move_id=move_id,
        off_slots=off,
        on_slots=on,
        price_benefit=float(price_benefit),
        response=response,
        weight=float(price_benefit),
    )
    if metric is None:
        return provisional
    return ResponseExcitation(
        move_id=move_id,
        off_slots=off,
        on_slots=on,
        price_benefit=float(price_benefit),
        response=response,
        weight=response_weight(provisional, metric),
    )


def generate_response_shift_excitations(
    sample: dict[str, int],
    prices: list[float],
    metric: ResourceMetric,
    *,
    max_off_per_module: int = 8,
    max_on_per_module: int = 8,
) -> list[ResponseExcitation]:
    """Generate same-module response-scored shift excitations."""

    excitations: list[ResponseExcitation] = []
    for module in range(6):
        on_slots = [Slot(module, h) for h in range(T_HOURS) if int(sample.get(f"u_EL_{module}_{h}", 0))]
        off_slots = [Slot(module, h) for h in range(T_HOURS) if not int(sample.get(f"u_EL_{module}_{h}", 0))]
        on_slots = sorted(on_slots, key=lambda s: prices[s.hour], reverse=True)[:max_off_per_module]
        off_slots = sorted(off_slots, key=lambda s: prices[s.hour])[:max_on_per_module]
        for off in on_slots:
            for on in off_slots:
                if off.hour == on.hour:
                    continue
                excitations.append(
                    build_shift_excitation(
                        f"rr_m{module}_off{off.hour}_on{on.hour}",
                        off_slots=[off],
                        on_slots=[on],
                        prices=prices,
                        metric=metric,
                    )
                )
    return sorted(excitations, key=lambda e: e.weight, reverse=True)


def _contiguous_windows(slots: list[Slot], block_len: int) -> list[tuple[Slot, ...]]:
    by_hour = {slot.hour: slot for slot in slots}
    windows: list[tuple[Slot, ...]] = []
    for start in range(T_HOURS - block_len + 1):
        hours = range(start, start + block_len)
        if all(hour in by_hour for hour in hours):
            windows.append(tuple(by_hour[hour] for hour in hours))
    return windows


def _hours_label(slots: tuple[Slot, ...]) -> str:
    return "_".join(str(slot.hour) for slot in slots)


def generate_block_shift_excitations(
    sample: dict[str, int],
    prices: list[float],
    metric: ResourceMetric,
    *,
    block_len: int = 2,
    max_blocks_per_module: int = 4,
) -> list[ResponseExcitation]:
    """Generate contiguous same-module block-shift excitations."""

    blocks: list[ResponseExcitation] = []
    for module in range(6):
        on_slots = [Slot(module, h) for h in range(T_HOURS) if int(sample.get(f"u_EL_{module}_{h}", 0))]
        off_slots = [Slot(module, h) for h in range(T_HOURS) if not int(sample.get(f"u_EL_{module}_{h}", 0))]
        on_blocks = sorted(
            _contiguous_windows(on_slots, block_len),
            key=lambda window: sum(prices[slot.hour] for slot in window),
            reverse=True,
        )[:max_blocks_per_module]
        off_blocks = sorted(
            _contiguous_windows(off_slots, block_len),
            key=lambda window: sum(prices[slot.hour] for slot in window),
        )[:max_blocks_per_module]
        for off_block in on_blocks:
            for on_block in off_blocks:
                if set(off_block) & set(on_block):
                    continue
                blocks.append(
                    build_shift_excitation(
                        f"rr_block_m{module}_off{_hours_label(off_block)}_on{_hours_label(on_block)}",
                        off_slots=off_block,
                        on_slots=on_block,
                        prices=prices,
                        metric=metric,
                    )
                )
    return sorted(blocks, key=lambda e: e.weight, reverse=True)


def apply_response_excitations(
    sample: dict[str, int],
    excitations: list[ResponseExcitation] | tuple[ResponseExcitation, ...],
) -> dict[str, int]:
    """Apply compatible response excitations to a commitment sample copy."""

    updated = dict(sample)
    touched: set[Slot] = set()
    for excitation in excitations:
        conflict = touched & excitation.touched_slots
        if conflict:
            labels = ", ".join(sorted(slot.label for slot in conflict))
            raise ValueError(f"incompatible response excitation touches slot(s): {labels}")
        touched.update(excitation.touched_slots)
        for slot in excitation.off_slots:
            if updated.get(slot.key, 0) != 1:
                raise ValueError(f"response excitation source is not ON: {slot.key}")
            updated[slot.key] = 0
        for slot in excitation.on_slots:
            if updated.get(slot.key, 0) != 0:
                raise ValueError(f"response excitation target is not OFF: {slot.key}")
            updated[slot.key] = 1
    return updated


def _metric_summary(metric: ResourceMetric) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "tank_min": float(np.min(metric.tank_kg)),
        "tank_max": float(np.max(metric.tank_kg)),
        "grid_min": float(np.min(metric.grid_mw)),
        "grid_max": float(np.max(metric.grid_mw)),
    }
    if metric.grid_diagnostics is not None:
        summary["grid_diagnostics"] = metric.grid_diagnostics
    return summary


def summarize_reference_response(
    name: str,
    reference_sample: dict[str, int],
    prices: list[float],
    *,
    max_off_per_module: int = 3,
    max_on_per_module: int = 3,
    max_blocks_per_module: int = 3,
) -> dict[str, Any]:
    """Summarise response-kernel structure for one reference, without LP."""

    metric = build_bottleneck_metric(reference_sample)
    response_excitations = generate_response_shift_excitations(
        reference_sample,
        prices,
        metric,
        max_off_per_module=max_off_per_module,
        max_on_per_module=max_on_per_module,
    )
    block_excitations = generate_block_shift_excitations(
        reference_sample,
        prices,
        metric,
        block_len=2,
        max_blocks_per_module=max_blocks_per_module,
    )
    price_top = max(response_excitations, key=lambda e: e.price_benefit) if response_excitations else None
    response_top = response_excitations[0] if response_excitations else None
    block_top = block_excitations[0] if block_excitations else None
    return {
        "reference": name,
        "metric_summary": _metric_summary(metric),
        "n_response_excitations": len(response_excitations),
        "n_block_excitations": len(block_excitations),
        "top_price_move_id": price_top.move_id if price_top else None,
        "top_response_move_id": response_top.move_id if response_top else None,
        "top_block_move_id": block_top.move_id if block_top else None,
        "response_top_differs_from_price_top": bool(price_top and response_top and price_top.move_id != response_top.move_id),
    }


def _grid_field_channel(metric: ResourceMetric) -> dict[str, Any] | None:
    """Wrap the grid_mw array as a FieldChannel-safe JSON dict.

    Uses a deferred import to avoid circular dependency with
    ``unified_field_contract`` (which imports ``ResponseExcitation`` from
    this module inside a function).
    """
    from scripts.quantum_kernel.unified_field_contract import (  # noqa: E402
        CHANNEL_UNITS,
        CHANNEL_DIMENSIONS,
        DEFAULT_SIGN_CONVENTION,
    )
    return {
        "name": "grid_mw",
        "unit": CHANNEL_UNITS.get("grid_mw", "MW"),
        "dimension": CHANNEL_DIMENSIONS.get("grid_mw", "power"),
        "sign_convention": DEFAULT_SIGN_CONVENTION,
        "data": [float(x) for x in metric.grid_mw],
    }


def demo_payload(day: str = "2026-04-09") -> dict[str, Any]:
    """Return a small deterministic artifact for CLI/manual QA."""

    prices = load_prices_for_day(day)
    reference = build_chronological_fill_reference(target_on_hours=12)
    metric = build_bottleneck_metric(reference, delivery_kg_by_hour={18: 450.0})
    excitation = build_shift_excitation(
        "demo_shift_m0_off8_on23",
        off_slots=[Slot(0, 8)],
        on_slots=[Slot(0, 23)],
        prices=prices,
        metric=metric,
    )
    excitations = generate_response_shift_excitations(reference, prices, metric, max_off_per_module=3, max_on_per_module=3)
    block_excitations = generate_block_shift_excitations(reference, prices, metric, block_len=2, max_blocks_per_module=3)
    price_top = max(excitations, key=lambda e: e.price_benefit) if excitations else None
    response_top = excitations[0] if excitations else None
    block_top = block_excitations[0] if block_excitations else None
    from scripts.quantum_kernel.effective_kernel import build_move_conflict_graph, solve_exact_mwis_graph

    graph = build_move_conflict_graph(excitations[:20])
    solve = solve_exact_mwis_graph(graph)
    return {
        "method": "resource_response_kernel_v0",
        "day": day,
        "channels": ["tank_kg", "grid_mw"],
        "metric_summary": _metric_summary(metric),
        "grid_diagnostics": metric.grid_diagnostics,
        "grid_channel": _grid_field_channel(metric),
        "reference_summaries": [
            summarize_reference_response("chrono_80", build_chronological_fill_reference(80), prices),
            summarize_reference_response("chrono_114", build_chronological_fill_reference(114), prices),
            summarize_reference_response("cheapest_80", build_cheapest_fill_reference(prices, 80), prices),
        ],
        "n_excitations": 1,
        "top_price_move_id": price_top.move_id if price_top else None,
        "top_response_move_id": response_top.move_id if response_top else None,
        "n_generated_response_excitations": len(excitations),
        "n_generated_block_excitations": len(block_excitations),
        "top_block_move_id": block_top.move_id if block_top else None,
        "n_mwis_selected": solve.get("n_selected", 0),
        "mwis_objective": solve.get("objective"),
        "excitations": [excitation.to_json()],
        "note": "Pure response-field prototype; no LP solve or per-move LP oracle used.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", default="2026-04-09")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    payload = demo_payload(day=args.day)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {output}")
    print(json.dumps({"method": payload["method"], "n_excitations": payload["n_excitations"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
