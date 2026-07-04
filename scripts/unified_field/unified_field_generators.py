#!/usr/bin/env python3
"""Unified-field excitation generators for single-shift and block-shift moves.

Consumes ``UnifiedField`` metric/response channels, ``compute_unified_weight()``
for per-excitation scoring, and ``prune_excitations()`` for principled
active-space truncation.  Block excitations remain indivisible composite MWIS
nodes — one excitation == one node, regardless of how many hours it spans.

Provides:
  - ``GeneratorResult`` — dataclass with excitations, weight breakdowns,
    pruning result, budget fields, and generated/kept counts.
  - ``generate_unified_excitations()`` — the central generator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from scripts.quantum_kernel.effective_kernel import (
    EL_POWER_MW,
    Slot,
    T_HOURS,
)
from scripts.quantum_kernel.resource_response import (
    ResponseExcitation,
    response_fields,
)
from scripts.quantum_kernel.unified_field_contract import (
    UnifiedField,
    wrap_response_excitation,
)
from scripts.quantum_kernel.unified_field_weight import (
    UnifiedWeightResult,
    compute_unified_weight,
)
from scripts.unified_field.unified_field_pruning import (
    PruningConfig,
    PruningResult,
    prune_excitations,
)
from scripts.quantum_kernel.unified_field_tank import build_tank_field
from scripts.quantum_kernel.unified_field_delivery import (
    build_delivery_channel,
    build_delivery_response,
)
from scripts.quantum_kernel.feasibility_margin import (
    build_feasibility_metric,
    build_feasibility_response,
    count_module_hours,
)

# ---------------------------------------------------------------------------
# GeneratorResult dataclass
# ---------------------------------------------------------------------------


@dataclass
class GeneratorResult:
    """Complete output of ``generate_unified_excitations()``.

    Attributes:
        excitations: All generated excitations (before pruning).  Each is a
            ``ResponseExcitation`` whose ``.weight`` is the unified-field total.
        weights: Per-excitation ``UnifiedWeightResult`` giving price, channel,
            and penalty breakdowns.  Same length as *excitations*.
        pruning_result: ``PruningResult`` from ``prune_excitations()``.
            ``None`` when no pruning config was supplied.
        budgets: Dict of budget parameters actually used.
        generated_counts: Dict with ``n_single_off``, ``n_single_on``,
            ``n_block_off``, ``n_block_on``, and ``total``.
        kept_count: Number of excitations surviving pruning
            (``len(pruning_result.kept)``).
        diagnostics: Additional metadata dict.
    """

    excitations: list
    weights: list[UnifiedWeightResult]
    pruning_result: PruningResult | None
    budgets: dict
    generated_counts: dict
    kept_count: int
    diagnostics: dict = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict for artifact export."""
        return {
            "excitation_count": len(self.excitations),
            "kept_count": self.kept_count,
            "generated_counts": dict(self.generated_counts),
            "budgets": _json_safe_budgets(self.budgets),
            "pruning": self.pruning_result.to_dict() if self.pruning_result else None,
            "weights_summary": _weights_summary(self.weights),
            "excitations": [e.to_json() for e in self.excitations],
            "diagnostics": self.diagnostics,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _contiguous_windows(
    slots: list[Slot], block_len: int
) -> list[tuple[Slot, ...]]:
    """Return all contiguous windows of *block_len* from *slots*."""
    by_hour = {slot.hour: slot for slot in slots}
    windows: list[tuple[Slot, ...]] = []
    for start in range(T_HOURS - block_len + 1):
        hours = range(start, start + block_len)
        if all(hour in by_hour for hour in hours):
            windows.append(tuple(by_hour[hour] for hour in hours))
    return windows


def _hours_label(slots: tuple[Slot, ...]) -> str:
    return "_".join(str(slot.hour) for slot in slots)


def _json_safe_budgets(budgets: dict) -> dict:
    """Convert budget values to JSON-safe types."""
    safe: dict[str, Any] = {}
    for k, v in budgets.items():
        if isinstance(v, np.ndarray):
            safe[k] = v.tolist()
        elif hasattr(v, "to_json"):
            safe[k] = v.to_json()
        elif isinstance(v, dict):
            safe[k] = _json_safe_budgets(v)
        elif isinstance(v, (list, tuple)):
            safe[k] = [
                x.tolist() if isinstance(x, np.ndarray) else x for x in v
            ]
        else:
            safe[k] = v
    return safe


def _weights_summary(weights: list[UnifiedWeightResult]) -> dict:
    """Aggregate summary across all per-excitation weight breakdowns."""
    if not weights:
        return {"n": 0}
    totals = [w.total for w in weights]
    prices = [w.price_benefit for w in weights]
    field_totals = [w.field_total for w in weights]
    return {
        "n": len(weights),
        "price_benefit_mean": float(np.mean(prices)),
        "price_benefit_min": float(np.min(prices)),
        "price_benefit_max": float(np.max(prices)),
        "field_total_mean": float(np.mean(field_totals)),
        "total_mean": float(np.mean(totals)),
        "total_min": float(np.min(totals)),
        "total_max": float(np.max(totals)),
    }


# ---------------------------------------------------------------------------
# Metric and response UnifiedField builders
# ---------------------------------------------------------------------------


def _build_metric_unified_field(
    reference_sample: dict[str, int],
    budgets: dict,
) -> UnifiedField:
    """Build a metric ``UnifiedField`` with all available channels."""

    metric_uf, _tank_diag = build_tank_field(
        reference_sample,
        delivery_kg_by_hour=budgets.get("delivery_kg_by_hour"),
        contract_kg=budgets.get("contract_kg", 4500.0),
        grid_capacity_mw=budgets.get("grid_capacity_mw"),
    )

    # Merge channels from tank_field into a plain dict we can extend
    all_arrays = dict(metric_uf.to_response_dict())

    # ---- delivery_kg channel ------------------------------------------------
    delivery_ch = build_delivery_channel(
        reference_sample,
        delivery_kg_by_hour=budgets.get("delivery_kg_by_hour"),
        contract_kg=budgets.get("contract_kg", 4500.0),
    )
    all_arrays["delivery_kg"] = delivery_ch.data

    # ---- feasibility_margin channel -----------------------------------------
    ref_module_hours = count_module_hours(reference_sample)
    all_arrays["feasibility_margin"] = build_feasibility_metric(ref_module_hours)

    # ---- battery_mwh channel (optional) -------------------------------------
    soc_profile = budgets.get("soc_profile_mwh")
    if soc_profile is not None:
        from scripts.quantum_kernel.unified_field_battery import (
            compute_battery_soc_pressure,
        )

        battery_pressure = compute_battery_soc_pressure(np.asarray(soc_profile))
        all_arrays["battery_mwh"] = battery_pressure

    return UnifiedField.from_channel_arrays(all_arrays)


def _build_response_unified_field(
    off_slots: tuple[Slot, ...],
    on_slots: tuple[Slot, ...],
    budgets: dict,
) -> UnifiedField:
    """Build a response ``UnifiedField`` with all available channels."""

    # Base channels: tank_kg + grid_mw
    resp = response_fields(off_slots=list(off_slots), on_slots=list(on_slots))

    # ---- delivery_kg channel ------------------------------------------------
    delivery_resp = build_delivery_response(
        off_slots=list(off_slots), on_slots=list(on_slots)
    )
    resp["delivery_kg"] = delivery_resp

    # ---- feasibility_margin channel -----------------------------------------
    resp["feasibility_margin"] = build_feasibility_response(
        on_slots=list(on_slots), off_slots=list(off_slots)
    )

    # ---- battery_mwh channel (optional) -------------------------------------
    soc_profile = budgets.get("soc_profile_mwh")
    if soc_profile is not None:
        from scripts.quantum_kernel.unified_field_battery import (
            build_battery_response_field,
        )

        battery_resp = build_battery_response_field(
            off_slots=off_slots, on_slots=on_slots
        )
        resp["battery_mwh"] = battery_resp

    return UnifiedField.from_channel_arrays(resp)


# ---------------------------------------------------------------------------
# Single-shift excitation generator
# ---------------------------------------------------------------------------


def _generate_single_shifts(
    reference_sample: dict[str, int],
    prices: list[float],
    metric_uf: UnifiedField,
    budgets: dict,
) -> tuple[list[ResponseExcitation], list[UnifiedWeightResult]]:
    """Generate 1-ON ↔ 1-OFF per-module shift excitations.

    For each module, every ON slot is an OFF candidate and every OFF slot is an
    ON candidate.  Same-hour pairs are skipped.
    """

    excitations: list[ResponseExcitation] = []
    weights: list[UnifiedWeightResult] = []

    for module in range(6):
        on_candidates = [
            Slot(module, h)
            for h in range(T_HOURS)
            if int(reference_sample.get(f"u_EL_{module}_{h}", 0))
        ]
        off_candidates = [
            Slot(module, h)
            for h in range(T_HOURS)
            if not int(reference_sample.get(f"u_EL_{module}_{h}", 0))
        ]

        for off_slot in on_candidates:  # slot we can turn OFF
            for on_slot in off_candidates:  # slot we can turn ON
                if off_slot.hour == on_slot.hour:
                    continue

                off = (off_slot,)
                on = (on_slot,)

                # price benefit
                price_benefit = EL_POWER_MW * (
                    float(prices[off_slot.hour]) - float(prices[on_slot.hour])
                )

                # response UnifiedField
                response_uf = _build_response_unified_field(off, on, budgets)

                # unified weight
                weight_result = compute_unified_weight(
                    metric_uf, response_uf, price_benefit,
                    price_cap=budgets.get("price_cap"),
                )

                exc = wrap_response_excitation(
                    move_id=f"rr_m{module}_off{off_slot.hour}_on{on_slot.hour}",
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
# Block-shift excitation generator
# ---------------------------------------------------------------------------


def _generate_block_shifts(
    reference_sample: dict[str, int],
    prices: list[float],
    metric_uf: UnifiedField,
    budgets: dict,
    max_block_length: int,
) -> tuple[list[ResponseExcitation], list[UnifiedWeightResult]]:
    """Generate contiguous same-module block-shift excitations.

    For each module, contiguous ON (OFF) windows form OFF (ON) block candidates.
    Pairs of same-length ON/OFF blocks produce one composite excitation — a
    single indivisible MWIS node.  Length 1 is excluded (already covered by
    single-shift generator).
    """

    excitations: list[ResponseExcitation] = []
    weights: list[UnifiedWeightResult] = []

    if max_block_length < 2:
        return excitations, weights

    for module in range(6):
        on_slots = [
            Slot(module, h)
            for h in range(T_HOURS)
            if int(reference_sample.get(f"u_EL_{module}_{h}", 0))
        ]
        off_slots = [
            Slot(module, h)
            for h in range(T_HOURS)
            if not int(reference_sample.get(f"u_EL_{module}_{h}", 0))
        ]

        for length in range(2, max_block_length + 1):
            on_blocks = _contiguous_windows(on_slots, length)
            off_blocks = _contiguous_windows(off_slots, length)

            # Sort by total price: prefer turning OFF expensive hours, ON cheap hours
            on_blocks = sorted(
                on_blocks,
                key=lambda w: sum(prices[s.hour] for s in w),
                reverse=True,
            )
            off_blocks = sorted(
                off_blocks,
                key=lambda w: sum(prices[s.hour] for s in w),
            )

            for off_block in on_blocks:  # a contiguous ON window → turn OFF
                for on_block in off_blocks:  # a contiguous OFF window → turn ON
                    # Block-pair must be disjoint
                    if set(off_block) & set(on_block):
                        continue

                    # price benefit
                    price_benefit = EL_POWER_MW * (
                        sum(float(prices[s.hour]) for s in off_block)
                        - sum(float(prices[s.hour]) for s in on_block)
                    )

                    # response UnifiedField
                    response_uf = _build_response_unified_field(
                        off_block, on_block, budgets
                    )

                    # unified weight — ONE weight for the whole composite block
                    weight_result = compute_unified_weight(
                        metric_uf, response_uf, price_benefit,
                        price_cap=budgets.get("price_cap"),
                    )

                    exc = wrap_response_excitation(
                        move_id=f"rr_block_m{module}_off{_hours_label(off_block)}_on{_hours_label(on_block)}",
                        unified=response_uf,
                        off_slots=off_block,
                        on_slots=on_block,
                        price_benefit=price_benefit,
                        weight=weight_result.total,
                    )
                    excitations.append(exc)
                    weights.append(weight_result)

    return excitations, weights


# ---------------------------------------------------------------------------
# Central generator
# ---------------------------------------------------------------------------


def generate_unified_excitations(
    reference_sample: dict[str, int],
    *,
    budgets: dict[str, Any] | None = None,
    pruning_config: PruningConfig | None = None,
) -> GeneratorResult:
    """Generate single-shift and block-shift excitations with unified-field scoring.

    For each excitation:
      1. Build the corresponding ``UnifiedField`` (metric and response channels).
      2. Compute the unified weight via ``compute_unified_weight()``.
      3. Attach the weight to the ``ResponseExcitation`` node.
      4. Store the full ``UnifiedWeightResult`` for per-channel breakdown.

    After generation, applies ``prune_excitations()`` for budget-constrained,
    physically viable active-space selection.

    Args:
        reference_sample: Commitment dict ``{u_EL_{m}_{t}: 0|1, ...}``.
        budgets: Optional dict with generation/pruning parameters:
            - ``prices``: 24h price list (required for price_benefit).
            - ``delivery_kg_by_hour``: sparse delivery schedule.
            - ``contract_kg``: H₂ contract target (default 4500).
            - ``grid_capacity_mw``: connection capacity for grid pressure.
            - ``soc_profile_mwh``: 24h SOC trajectory for battery channel.
            - ``tank_initial_kg``: initial tank mass for pruning.
            - ``tank_floor_kg`` / ``tank_ceiling_kg``: tank bounds.
        pruning_config: ``PruningConfig`` with flags and active-space budgets.
            Defaults to ``PruningConfig()`` (top_k=80, max_block_length=4, …).

    Returns:
        ``GeneratorResult`` with full excitation list, per-excitation weight
        breakdowns, pruning outcome, budget fields, and generation counts.

    Composite MWIS node invariant:
        A block-shift excitation (e.g., module 3 turns OFF hours 10-13 and ON
        hours 18-21) is ONE ``ResponseExcitation`` node.  Its weight is the
        single unified-field score for the whole composite move.  It is NEVER
        split into single-hour sub-nodes for the MWIS graph.
    """
    budgets = dict(budgets) if budgets else {}
    pruning_config = pruning_config or PruningConfig()

    prices = list(budgets.get("prices", [10.0] * T_HOURS))
    if len(prices) != T_HOURS:
        raise ValueError(f"prices must have {T_HOURS} elements, got {len(prices)}")

    max_block_length = int(pruning_config.max_block_length)

    # ── Build metric UnifiedField once ──────────────────────────────────────
    metric_uf = _build_metric_unified_field(reference_sample, budgets)

    # ── Generate single-shift excitations ───────────────────────────────────
    single_excs, single_weights = _generate_single_shifts(
        reference_sample, prices, metric_uf, budgets
    )

    # ── Generate block-shift excitations (composite MWIS nodes) ─────────────
    block_excs, block_weights = _generate_block_shifts(
        reference_sample, prices, metric_uf, budgets, max_block_length
    )

    all_excitations = single_excs + block_excs
    all_weights = single_weights + block_weights

    # ── Build reference_data for pruning ────────────────────────────────────
    ref_data: dict[str, Any] = {
        "reference_sample": reference_sample,
        "delivery_kg_by_hour": budgets.get("delivery_kg_by_hour"),
        "contract_kg": budgets.get("contract_kg", 4500.0),
        "tank_initial_kg": budgets.get("tank_initial_kg", 2500.0),
        "tank_floor_kg": budgets.get("tank_floor_kg", 0.0),
        "tank_ceiling_kg": budgets.get("tank_ceiling_kg", 5000.0),
        "grid_capacity_mw": budgets.get("grid_capacity_mw"),
        "kg_per_module_hour": budgets.get("kg_per_module_hour", EL_POWER_MW * 18.5),
        "el_power_mw": budgets.get("el_power_mw", EL_POWER_MW),
    }

    # ── Apply pruning ───────────────────────────────────────────────────────
    pruning_result = prune_excitations(
        all_excitations, pruning_config, reference_data=ref_data
    )

    # ── Generation counts ───────────────────────────────────────────────────
    generated_counts = {
        "n_single_off": len(single_excs),      # all single-shift carry 1 OFF slot
        "n_single_on": len(single_excs),       # all single-shift carry 1 ON  slot
        "n_block_off": len(block_excs),         # composite block count
        "n_block_on": len(block_excs),          # composite block count
        "total": len(all_excitations),
    }

    # ── Diagnostics ─────────────────────────────────────────────────────────
    diagnostics: dict[str, Any] = {
        "metric_channels": metric_uf.channel_names(),
        "generation_method": "unified_field_generator_v1",
        "composite_mwis_node_count": len(block_excs),
    }

    return GeneratorResult(
        excitations=all_excitations,
        weights=all_weights,
        pruning_result=pruning_result,
        budgets=budgets,
        generated_counts=generated_counts,
        kept_count=pruning_result.after_count,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# PruningResult.to_dict helper (monkey-patch style — add if missing)
# ---------------------------------------------------------------------------


def _ensure_pruning_to_dict():
    """Add a ``to_dict()`` method to ``PruningResult`` if not already present."""
    if hasattr(PruningResult, "to_dict"):
        return

    def _to_dict(self: PruningResult) -> dict[str, Any]:
        return {
            "before_count": self.before_count,
            "after_count": self.after_count,
            "prune_reasons": dict(self.prune_reasons),
            "budgets_applied": dict(self.budgets_applied),
            "diagnostics": dict(self.diagnostics),
        }

    PruningResult.to_dict = _to_dict


_ensure_pruning_to_dict()
