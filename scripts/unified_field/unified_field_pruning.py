#!/usr/bin/env python3
"""Principled pruning before MWIS: constraint-distance, budget, and top-K truncation.

Replaces the hidden ``candidates[:80]`` truncation in
``resource_response_validation.py`` with documented, per-excitation pruning
reasons.  Every pruned excitation carries an explicit reason tag; every
active-space budget (top-K, per-module caps, hourly cap) is recorded in the
pruning result.

Budgets are treated as **computational/hardware active-space truncation**,
NOT physical rules (per UNIFIED_FIELD_SCALING.md §6).

Provides:
  - ``PruningConfig`` — all prune flags and budget parameters
  - ``PruningResult`` — before/after counts, reason breakdown, kept/pruned lists
  - ``prune_excitations()`` — the central pruning function
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Physical constants (mirrored from effective_kernel.py — frozen)
# ---------------------------------------------------------------------------

N_EL: int = 6
T_HOURS: int = 24
EL_POWER_MW: float = 5.0
EL_RATE_KG_PER_MWH: float = 18.5
KG_PER_MODULE_HOUR: float = EL_POWER_MW * EL_RATE_KG_PER_MWH  # 92.5 kg
DEFAULT_CONTRACT_KG: float = 4500.0
DEFAULT_TANK_FLOOR_KG: float = 0.0
DEFAULT_TANK_CEILING_KG: float = 5000.0
DEFAULT_TANK_INITIAL_KG: float = 2500.0
DEFAULT_GRID_CAPACITY_MW: float | None = None


# ---------------------------------------------------------------------------
# PruningConfig
# ---------------------------------------------------------------------------


@dataclass
class PruningConfig:
    """All prune-enable flags and active-space budget parameters.

    Every budget is a computational/hardware truncation (UNIFIED_FIELD_SCALING.md §6),
    NOT a physical rule.
    """

    # -- Top-K budget ----------------------------------------------------------
    top_k: int = 80
    """Max excitations to keep after flag pruning (ranked by weight descending)."""

    # -- Block budget ----------------------------------------------------------
    max_block_length: int = 4
    """Max consecutive hours in a single block excitation."""

    # -- Per-module move budgets -----------------------------------------------
    max_off_per_module: int = 3
    """Max OFF moves admitted per module per day."""

    max_on_per_module: int = 3
    """Max ON moves admitted per module per day."""

    # -- Hourly ON-count cap ---------------------------------------------------
    max_hourly_on: int = 5
    """Max modules turning ON in any single hour (physical module-count cap)."""

    # -- Prune-enable flags ----------------------------------------------------
    enable_tank_floor_prune: bool = True
    """Prune excitations that would push the H2 tank below its floor (0 kg)."""

    enable_tank_ceiling_prune: bool = True
    """Prune excitations that would push the H2 tank above its ceiling capacity."""

    enable_grid_capacity_prune: bool = True
    """Prune excitations that would push grid load above the connection capacity."""

    enable_contract_prune: bool = True
    """Prune excitations that would cause an H2 delivery shortfall."""


# ---------------------------------------------------------------------------
# PruningResult
# ---------------------------------------------------------------------------


@dataclass
class PruningResult:
    """Complete result of one pruning pass.

    Attributes:
        kept: Surviving excitations (unmodified originals).
        pruned: Pruned excitations with reason tags.
            Each entry is ``{"excitation": exc, "reason": str}``.
        before_count: Number of excitations before pruning.
        after_count: Number of excitations after pruning (= ``len(kept)``).
        prune_reasons: Counts by prune-reason tag.
        budgets_applied: Active-space budget values actually applied.
        diagnostics: Additional diagnostics dict (includes ``status`` when empty).
    """

    kept: list
    pruned: list
    before_count: int
    after_count: int
    prune_reasons: dict[str, int] = field(default_factory=dict)
    budgets_applied: dict[str, int] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Excitation normalisation helpers
# ---------------------------------------------------------------------------


def _normalize_excitation(exc: Any) -> tuple[list, list]:
    """Extract ``(off_slots, on_slots)`` lists from any supported excitation type.

    Supports:
      - ``ResponseExcitation`` (has ``off_slots``/``on_slots`` tuples of ``Slot``)
      - ``PairSwapMove`` (has ``off_slot``/``on_slot`` single ``Slot``)
      - ``DeleteMove`` (has ``slot``, ``on_slot`` property → None)
      - ``InsertMove`` (has ``slot``, ``on_slot`` property → self.slot)
    """
    # ResponseExcitation (plural off_slots / on_slots)
    if hasattr(exc, "off_slots") and hasattr(exc, "on_slots"):
        return list(exc.off_slots), list(exc.on_slots)

    # PairSwapMove (singular off_slot + on_slot)
    if hasattr(exc, "off_slot") and hasattr(exc, "on_slot"):
        # PairSwapMove has both as real Slot instances
        on_slot_val = exc.on_slot
        # Distinguish: DeleteMove.on_slot returns None, InsertMove.on_slot returns slot
        if on_slot_val is None:
            # DeleteMove
            return [exc.off_slot] if hasattr(exc, "off_slot") else [exc.slot], []
        # PairSwapMove or InsertMove
        off_slot_val = getattr(exc, "off_slot", None)
        if off_slot_val is not None:
            return [off_slot_val], [on_slot_val]

    # InsertMove (has slot + on_slot property returning slot)
    if hasattr(exc, "slot") and hasattr(exc, "on_slot"):
        on_slot_val = exc.on_slot
        if on_slot_val is not None:
            return [], [exc.slot]

    # DeleteMove (has slot, on_slot property returns None)
    if hasattr(exc, "slot"):
        on_slot_val = getattr(exc, "on_slot", None)
        if on_slot_val is None:
            return [exc.slot], []

    # Generic fallback: try touched_slots heuristic
    if hasattr(exc, "touched_slots"):
        return [], []

    raise TypeError(f"Cannot normalise excitation of type {type(exc).__name__}: {exc!r}")


def _excitation_weight(exc: Any) -> float:
    """Return the unified/price weight of an excitation, defaulting to 0.0."""
    return float(getattr(exc, "weight", 0.0))


def _excitation_move_id(exc: Any) -> str:
    """Return the move_id of an excitation or a fallback string."""
    return str(getattr(exc, "move_id", id(exc)))


def _excitation_slot_hour(slot: Any) -> int:
    """Return the hour attribute of a Slot-like object."""
    return int(getattr(slot, "hour", -1))


# ---------------------------------------------------------------------------
# Reference-level computation helpers
# ---------------------------------------------------------------------------


def _compute_reference_levels(reference_data: dict[str, Any]) -> dict[str, Any]:
    """Build per-hour reference tank levels, grid loads, and on-by-hour.

    Args:
        reference_data: Dict with keys:
            - ``reference_sample`` (dict[str,int]): commitment schedule.
            - ``delivery_kg_by_hour`` (dict[int,float] | None): hourly delivery.
            - ``tank_initial_kg`` (float | None): initial tank mass.
            - ``kg_per_module_hour`` (float): production rate.
            - ``el_power_mw`` (float): per-module grid load.

    Returns:
        Dict with ``on_by_hour``, ``tank_kg``, ``grid_mw``, ``ref_on_hours``.
    """
    sample: dict[str, int] = reference_data.get("reference_sample", {})
    delivery: dict[int, float] = reference_data.get("delivery_kg_by_hour") or {23: DEFAULT_CONTRACT_KG}
    tank_initial: float = float(reference_data.get("tank_initial_kg", DEFAULT_TANK_INITIAL_KG))
    kg_per_hour: float = float(reference_data.get("kg_per_module_hour", KG_PER_MODULE_HOUR))
    el_mw: float = float(reference_data.get("el_power_mw", EL_POWER_MW))

    on_by_hour = [0.0] * T_HOURS
    for hour in range(T_HOURS):
        on_by_hour[hour] = sum(
            int(sample.get(f"u_EL_{module}_{hour}", 0)) for module in range(N_EL)
        )

    production = [on_by_hour[h] * kg_per_hour for h in range(T_HOURS)]
    delivery_arr = [float(delivery.get(h, 0.0)) for h in range(T_HOURS)]

    cum_prod = 0.0
    cum_del = 0.0
    tank_kg = [0.0] * T_HOURS
    grid_mw = [0.0] * T_HOURS

    for h in range(T_HOURS):
        cum_prod += production[h]
        cum_del += delivery_arr[h]
        tank_kg[h] = tank_initial + cum_prod - cum_del
        grid_mw[h] = on_by_hour[h] * el_mw

    ref_on_hours = int(sum(on_by_hour))

    return {
        "on_by_hour": on_by_hour,
        "tank_kg": tank_kg,
        "grid_mw": grid_mw,
        "ref_on_hours": ref_on_hours,
    }


def _excitation_tank_delta(
    off_slots: list, on_slots: list, kg_per_hour: float
) -> list[float]:
    """Compute per-hour tank-mass delta caused by an excitation.

    Turning OFF a module at hour *h_off* reduces cumulative production by
    *kg_per_hour* for all hours *t ≥ h_off*.  Turning ON increases it.
    """
    delta = [0.0] * T_HOURS
    for slot in off_slots:
        h = _excitation_slot_hour(slot)
        if 0 <= h < T_HOURS:
            for t in range(h, T_HOURS):
                delta[t] -= kg_per_hour
    for slot in on_slots:
        h = _excitation_slot_hour(slot)
        if 0 <= h < T_HOURS:
            for t in range(h, T_HOURS):
                delta[t] += kg_per_hour
    return delta


def _excitation_grid_delta(
    off_slots: list, on_slots: list, el_mw: float
) -> list[float]:
    """Compute per-hour grid-load delta caused by an excitation."""
    delta = [0.0] * T_HOURS
    for slot in off_slots:
        h = _excitation_slot_hour(slot)
        if 0 <= h < T_HOURS:
            delta[h] -= el_mw
    for slot in on_slots:
        h = _excitation_slot_hour(slot)
        if 0 <= h < T_HOURS:
            delta[h] += el_mw
    return delta


# ---------------------------------------------------------------------------
# Pruning stage functions
# ---------------------------------------------------------------------------


def _prune_tank_floor(
    excitations: list,
    ref_levels: dict[str, Any],
    config: PruningConfig,
    reference_data: dict[str, Any],
) -> tuple[list, list]:
    """Prune excitations that push the H2 tank below its floor."""
    if not config.enable_tank_floor_prune:
        return excitations[:], []

    floor_kg: float = float(reference_data.get("tank_floor_kg", DEFAULT_TANK_FLOOR_KG))
    kg_per_hour: float = float(reference_data.get("kg_per_module_hour", KG_PER_MODULE_HOUR))
    ref_tank: list[float] = ref_levels["tank_kg"]

    kept: list = []
    pruned: list = []

    for exc in excitations:
        off_slots, on_slots = _normalize_excitation(exc)
        delta = _excitation_tank_delta(off_slots, on_slots, kg_per_hour)
        violates = any(
            ref_tank[h] + delta[h] < floor_kg for h in range(T_HOURS)
        )
        if violates:
            pruned.append({"excitation": exc, "reason": "tank_floor"})
        else:
            kept.append(exc)

    return kept, pruned


def _prune_tank_ceiling(
    excitations: list,
    ref_levels: dict[str, Any],
    config: PruningConfig,
    reference_data: dict[str, Any],
) -> tuple[list, list]:
    """Prune excitations that push the H2 tank above its ceiling."""
    if not config.enable_tank_ceiling_prune:
        return excitations[:], []

    ceiling_kg: float = float(reference_data.get("tank_ceiling_kg", DEFAULT_TANK_CEILING_KG))
    kg_per_hour: float = float(reference_data.get("kg_per_module_hour", KG_PER_MODULE_HOUR))
    ref_tank: list[float] = ref_levels["tank_kg"]

    kept: list = []
    pruned: list = []

    for exc in excitations:
        off_slots, on_slots = _normalize_excitation(exc)
        delta = _excitation_tank_delta(off_slots, on_slots, kg_per_hour)
        violates = any(
            ref_tank[h] + delta[h] > ceiling_kg for h in range(T_HOURS)
        )
        if violates:
            pruned.append({"excitation": exc, "reason": "tank_ceiling"})
        else:
            kept.append(exc)

    return kept, pruned


def _prune_grid_capacity(
    excitations: list,
    ref_levels: dict[str, Any],
    config: PruningConfig,
    reference_data: dict[str, Any],
) -> tuple[list, list]:
    """Prune excitations that push grid load above connection capacity."""
    if not config.enable_grid_capacity_prune:
        return excitations[:], []

    capacity_mw: float | None = reference_data.get("grid_capacity_mw")
    if capacity_mw is None or capacity_mw <= 0:
        return excitations[:], []

    el_mw: float = float(reference_data.get("el_power_mw", EL_POWER_MW))
    ref_grid: list[float] = ref_levels["grid_mw"]

    kept: list = []
    pruned: list = []

    for exc in excitations:
        off_slots, on_slots = _normalize_excitation(exc)
        delta = _excitation_grid_delta(off_slots, on_slots, el_mw)
        violates = any(
            ref_grid[h] + delta[h] > capacity_mw for h in range(T_HOURS)
        )
        if violates:
            pruned.append({"excitation": exc, "reason": "grid_capacity"})
        else:
            kept.append(exc)

    return kept, pruned


def _prune_contract(
    excitations: list,
    ref_levels: dict[str, Any],
    config: PruningConfig,
    reference_data: dict[str, Any],
) -> tuple[list, list]:
    """Prune excitations that cause an H2 delivery shortfall.

    A shortfall occurs when post-excitation total EL module-hours fall below
    the contract floor (ceil(contract_kg / kg_per_module_hour)).
    """
    if not config.enable_contract_prune:
        return excitations[:], []

    contract_kg: float = float(reference_data.get("contract_kg", DEFAULT_CONTRACT_KG))
    kg_per_hour: float = float(reference_data.get("kg_per_module_hour", KG_PER_MODULE_HOUR))
    contract_floor: int = math.ceil(contract_kg / kg_per_hour)
    ref_on_hours: int = ref_levels["ref_on_hours"]

    kept: list = []
    pruned: list = []

    for exc in excitations:
        off_slots, on_slots = _normalize_excitation(exc)
        net_change = len(on_slots) - len(off_slots)
        new_on_hours = ref_on_hours + net_change
        if new_on_hours < contract_floor:
            pruned.append({"excitation": exc, "reason": "contract"})
        else:
            kept.append(exc)

    return kept, pruned


def _apply_top_k(
    excitations: list, config: PruningConfig
) -> tuple[list, list]:
    """Keep the top K excitations ranked by unified weight (descending).

    Truncation is a computational/hardware budget (UFS §6.1), not a physical rule.
    """
    # top_k < 0 → no limit; top_k == 0 → keep none; else truncate
    if config.top_k < 0 or len(excitations) <= config.top_k:
        return excitations[:], []

    # Sort by weight descending
    sorted_exc = sorted(excitations, key=_excitation_weight, reverse=True)
    kept = sorted_exc[: config.top_k]
    pruned = [
        {"excitation": exc, "reason": "top_k"}
        for exc in sorted_exc[config.top_k :]
    ]
    return kept, pruned


def _apply_per_module_budgets(
    excitations: list, config: PruningConfig
) -> tuple[list, list]:
    """Apply per-module OFF and ON move-count caps.

    Caps are computational/hardware budgets (UFS §6.2), not physical rules.
    When a module exceeds its budget, the lowest-weight excess moves are pruned.
    """
    max_off: int = config.max_off_per_module
    max_on: int = config.max_on_per_module

    if max_off < 0 and max_on < 0:
        return excitations[:], []

    # Count OFF/ON moves per module
    off_by_module: dict[int, list] = {}
    on_by_module: dict[int, list] = {}

    for exc in excitations:
        off_slots, on_slots = _normalize_excitation(exc)
        for slot in off_slots:
            mod = int(getattr(slot, "module", -1))
            if mod >= 0:
                off_by_module.setdefault(mod, []).append(exc)
        for slot in on_slots:
            mod = int(getattr(slot, "module", -1))
            if mod >= 0:
                on_by_module.setdefault(mod, []).append(exc)

    pruned_ids: set[int] = set()

    # Prune excess OFF moves (lowest weight first)
    if max_off >= 0:
        for mod, exc_list in off_by_module.items():
            if len(exc_list) > max_off:
                # Sort by weight ascending (weakest first to prune)
                sorted_list = sorted(exc_list, key=_excitation_weight)
                for exc in sorted_list[: len(exc_list) - max_off]:
                    pruned_ids.add(id(exc))

    # Prune excess ON moves (lowest weight first)
    if max_on >= 0:
        for mod, exc_list in on_by_module.items():
            if len(exc_list) > max_on:
                sorted_list = sorted(exc_list, key=_excitation_weight)
                for exc in sorted_list[: len(exc_list) - max_on]:
                    pruned_ids.add(id(exc))

    kept: list = []
    pruned: list = []
    for exc in excitations:
        if id(exc) in pruned_ids:
            pruned.append({"excitation": exc, "reason": "per_module_budget"})
        else:
            kept.append(exc)

    return kept, pruned


def _apply_hourly_on_cap(
    excitations: list, config: PruningConfig
) -> tuple[list, list]:
    """Prune lowest-weight ON excitations when an hour exceeds the ON-count cap.

    The hourly ON-count cap is a physical module-count limit (UFS §6.3).
    """
    max_on: int = config.max_hourly_on
    if max_on <= 0:
        return excitations[:], []

    # Count ON moves per hour (how many excitations turn a module ON at hour h)
    on_by_hour: dict[int, list] = {}
    for exc in excitations:
        _off, on_slots = _normalize_excitation(exc)
        for slot in on_slots:
            h = _excitation_slot_hour(slot)
            if 0 <= h < T_HOURS:
                on_by_hour.setdefault(h, []).append(exc)

    pruned_ids: set[int] = set()
    for h, exc_list in on_by_hour.items():
        if len(exc_list) > max_on:
            # Prune lowest-weight first
            sorted_list = sorted(exc_list, key=_excitation_weight)
            for exc in sorted_list[: len(exc_list) - max_on]:
                pruned_ids.add(id(exc))

    kept: list = []
    pruned: list = []
    for exc in excitations:
        if id(exc) in pruned_ids:
            pruned.append({"excitation": exc, "reason": "hourly_on_cap"})
        else:
            kept.append(exc)

    return kept, pruned


def _apply_block_length_prune(
    excitations: list, config: PruningConfig
) -> tuple[list, list]:
    """Prune block excitations whose length exceeds max_block_length.

    Block length is measured as the span of hours covered by contiguous
    on_slots or off_slots.  Excitations with any block longer than
    ``max_block_length`` are pruned.
    """
    if config.max_block_length <= 0:
        return excitations[:], []

    max_len: int = config.max_block_length
    kept: list = []
    pruned: list = []

    for exc in excitations:
        off_slots, on_slots = _normalize_excitation(exc)

        # Compute max contiguous span in off_slots
        off_hours = sorted({_excitation_slot_hour(s) for s in off_slots})
        off_max_contig = _max_contiguous_span(off_hours)

        # Compute max contiguous span in on_slots
        on_hours = sorted({_excitation_slot_hour(s) for s in on_slots})
        on_max_contig = _max_contiguous_span(on_hours)

        if off_max_contig > max_len or on_max_contig > max_len:
            pruned.append({"excitation": exc, "reason": "block_length"})
        else:
            kept.append(exc)

    return kept, pruned


def _max_contiguous_span(sorted_hours: list[int]) -> int:
    """Return the longest run of consecutive hours in a sorted list."""
    if not sorted_hours:
        return 0
    max_run = 1
    current_run = 1
    for i in range(1, len(sorted_hours)):
        if sorted_hours[i] == sorted_hours[i - 1] + 1:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1
    return max_run


# ---------------------------------------------------------------------------
# Core pruning function
# ---------------------------------------------------------------------------


def _merge_reasons(pruned_lists: list[list]) -> list:
    """Merge multiple pruned lists, avoiding double-tagging."""
    seen_ids: set[int] = set()
    merged: list = []
    for plist in pruned_lists:
        for entry in plist:
            eid = id(entry["excitation"])
            if eid not in seen_ids:
                seen_ids.add(eid)
                merged.append(entry)
    return merged


def prune_excitations(
    excitations: list,
    pruning_config: PruningConfig | None = None,
    metric: Any = None,
    reference_data: dict[str, Any] | None = None,
) -> PruningResult:
    """Apply principled pruning to a list of schedule excitations.

    Pruning pipeline (in order):

    1. **Block-length prune** — remove block excitations exceeding max_block_length.
    2. **Tank-floor prune** — remove excitations pushing tank below floor (0 kg).
    3. **Tank-ceiling prune** — remove excitations pushing tank above ceiling.
    4. **Grid-capacity prune** — remove excitations exceeding grid connection capacity.
    5. **Contract prune** — remove excitations causing H2 delivery shortfall.
    6. **Top-K truncation** — keep top K excitations ranked by weight (descending).
    7. **Per-module budget caps** — cap OFF/ON moves per module.
    8. **Hourly ON-count cap** — cap modules turning ON per hour.

    Every pruned excitation carries a ``reason`` tag.  Empty input or
    all-pruned output returns ``PruningResult`` with ``diagnostics["status"] =
    "no_excitations"`` (NOT an exception).

    Args:
        excitations: List of excitation objects.  Supports ``ResponseExcitation``,
            ``PairSwapMove``, ``DeleteMove``, and ``InsertMove`` types.
        pruning_config: ``PruningConfig`` with flags and budgets.
            Defaults to a fresh ``PruningConfig()``.
        metric: Optional metric (``ResourceMetric`` or ``UnifiedField``) for
            future unified-weight ranking.  Currently unused; weight is taken
            from each excitation's ``.weight`` attribute.
        reference_data: Dict with physical reference data.  Keys:
            - ``reference_sample`` (dict[str,int]): commitment schedule (required).
            - ``tank_floor_kg`` (float): tank lower bound (default 0.0).
            - ``tank_ceiling_kg`` (float): tank upper bound (default 5000.0).
            - ``tank_initial_kg`` (float): initial tank mass (default 2500.0).
            - ``grid_capacity_mw`` (float | None): grid connection capacity.
            - ``contract_kg`` (float): H2 delivery contract (default 4500.0).
            - ``kg_per_module_hour`` (float): production rate (default 92.5).
            - ``el_power_mw`` (float): per-module power (default 5.0).
            - ``delivery_kg_by_hour`` (dict[int,float] | None): hourly delivery.

    Returns:
        ``PruningResult`` with kept/pruned lists, counts, reason breakdown,
        budgets applied, and diagnostics.
    """
    config = pruning_config or PruningConfig()
    ref_data = reference_data or {}
    before_count = len(excitations)

    # ── Empty input guard ──────────────────────────────────────────────────
    if before_count == 0:
        return PruningResult(
            kept=[],
            pruned=[],
            before_count=0,
            after_count=0,
            prune_reasons={},
            budgets_applied={
                "top_k": config.top_k,
                "max_block_length": config.max_block_length,
                "max_off_per_module": config.max_off_per_module,
                "max_on_per_module": config.max_on_per_module,
                "max_hourly_on": config.max_hourly_on,
            },
            diagnostics={
                "status": "no_excitations",
                "empty_input": True,
            },
        )

    # ── Compute reference levels once ──────────────────────────────────────
    ref_levels = _compute_reference_levels(ref_data)

    # ── Pipeline ───────────────────────────────────────────────────────────
    working = list(excitations)
    all_pruned: list[list] = []

    # Stage 0: Block-length prune
    working, pruned_blocks = _apply_block_length_prune(working, config)
    all_pruned.append(pruned_blocks)

    # Stage 1: Tank-floor prune
    working, pruned_floor = _prune_tank_floor(working, ref_levels, config, ref_data)
    all_pruned.append(pruned_floor)

    # Stage 2: Tank-ceiling prune
    working, pruned_ceiling = _prune_tank_ceiling(working, ref_levels, config, ref_data)
    all_pruned.append(pruned_ceiling)

    # Stage 3: Grid-capacity prune
    working, pruned_grid = _prune_grid_capacity(working, ref_levels, config, ref_data)
    all_pruned.append(pruned_grid)

    # Stage 4: Contract prune
    working, pruned_contract = _prune_contract(working, ref_levels, config, ref_data)
    all_pruned.append(pruned_contract)

    # Stage 5: Top-K truncation
    working, pruned_topk = _apply_top_k(working, config)
    all_pruned.append(pruned_topk)

    # Stage 6: Per-module budget caps
    working, pruned_module_budget = _apply_per_module_budgets(working, config)
    all_pruned.append(pruned_module_budget)

    # Stage 7: Hourly ON-count cap
    working, pruned_hourly = _apply_hourly_on_cap(working, config)
    all_pruned.append(pruned_hourly)

    # ── Assemble result ────────────────────────────────────────────────────
    merged_pruned = _merge_reasons(all_pruned)

    # Count reasons
    reason_counts: dict[str, int] = {}
    for entry in merged_pruned:
        reason = entry["reason"]
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    after_count = len(working)

    diagnostics: dict[str, Any] = {}
    if after_count == 0:
        diagnostics["status"] = "no_excitations"
        diagnostics["all_pruned"] = True

    return PruningResult(
        kept=working,
        pruned=merged_pruned,
        before_count=before_count,
        after_count=after_count,
        prune_reasons=reason_counts,
        budgets_applied={
            "top_k": config.top_k,
            "max_block_length": config.max_block_length,
            "max_off_per_module": config.max_off_per_module,
            "max_on_per_module": config.max_on_per_module,
            "max_hourly_on": config.max_hourly_on,
        },
        diagnostics=diagnostics,
    )
