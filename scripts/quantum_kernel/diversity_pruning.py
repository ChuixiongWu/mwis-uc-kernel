#!/usr/bin/env python3
"""Diversity-preserving top-K pruning stage for quantum warm-start kernel.

Selects exactly *k* excitations (default 50) while enforcing structural
diversity across modules, time segments, move types, and late-hour directions.
Operates on the FULL post-physical-pruning list — an ADDITIONAL stage after
``prune_excitations()`` from ``unified_field_pruning.py``.

Diversity criteria (applied first, then weight-based fill):
  1. Per-module:       >=2 moves touching each module (6 modules → 12 minimum).
  2. Per-hour-segment: >=1 move per segment (early 0-7, mid 8-15, late 16-23).
  3. Per-move-type:    >=1 move of each type present in the candidate pool.
  4. Direction:        both off_early→on_late AND off_late→on_early for
                       late-hour (16-23) moves.
  5. Remaining slots:  filled by highest-weight excitations.

Returns exactly <= *k* excitations (may be fewer if input is smaller than *k*).

References:
    - ``unified_field_pruning.py`` — upstream pruning pipeline
    - ``resource_response.py`` — ``ResponseExcitation`` structure
    - ``effective_kernel.py`` — ``Slot`` with ``.hour`` and ``.module``
    - ``kernel_repair_late_hour_counter.py`` — late-hour move_id parsing pattern

Wave 1 — parallel with T1, T3.  Blocks: T4, T5, T7, T9.
"""

from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# Time-segment boundaries
# ---------------------------------------------------------------------------

# Early:   0-7
# Mid:     8-15
# Late:   16-23

_SEGMENT_EARLY: tuple[int, int] = (0, 7)
_SEGMENT_MID: tuple[int, int] = (8, 15)
_SEGMENT_LATE: tuple[int, int] = (16, 23)


def _hour_segment(hour: int) -> str:
    """Classify an hour into a time segment label."""
    if _SEGMENT_EARLY[0] <= hour <= _SEGMENT_EARLY[1]:
        return "early"
    if _SEGMENT_MID[0] <= hour <= _SEGMENT_MID[1]:
        return "mid"
    return "late"


# ---------------------------------------------------------------------------
# Move-type classification from move_id prefix
# ---------------------------------------------------------------------------

# Ordered longest-prefix-first so that ``rr_block`` matches before ``rr_m``.
_MOVE_TYPE_PREFIX_MAP: list[tuple[str, str]] = [
    ("rr_block", "block_shift"),
    ("rr_m", "single_shift"),
    ("cross_swap", "cross_swap"),
    ("decommit", "decommit"),
    ("k_exchange", "k_exchange"),
    ("del", "delete"),
    ("ins", "insert"),
    ("m", "pair_swap"),
    # Future move-type prefixes added here will be auto-classified.
]


def _classify_move_type(exc: Any) -> str:
    """Return the move type string from the move_id prefix.

    Examples:
        ``"rr_block_m0_off0_1_2_on3_4_5"``  → ``"block_shift"``
        ``"rr_m0_off8_on23"``                → ``"single_shift"``
        ``"cross_swap_m0_m1_h12"``           → ``"cross_swap"``
        ``"del_m0_h8"``                      → ``"delete"``

    Falls back to ``"unknown"`` when no prefix matches.
    """
    move_id: str = str(getattr(exc, "move_id", ""))
    if not move_id:
        return "unknown"
    for prefix, label in _MOVE_TYPE_PREFIX_MAP:
        if move_id.startswith(prefix):
            return label
    return "unknown"


# ---------------------------------------------------------------------------
# Metadata extraction helpers
# ---------------------------------------------------------------------------


def _excitation_slot_hour(slot: Any) -> int:
    """Return the hour attribute of a Slot-like object."""
    return int(getattr(slot, "hour", -1))


def _excitation_slot_module(slot: Any) -> int:
    """Return the module attribute of a Slot-like object."""
    return int(getattr(slot, "module", -1))


def _extract_modules(exc: Any) -> set[int]:
    """Return the set of module numbers touched by an excitation.

    Combines module numbers from both ``off_slots`` and ``on_slots``.
    """
    modules: set[int] = set()
    for slot in getattr(exc, "off_slots", ()):
        m = _excitation_slot_module(slot)
        if m >= 0:
            modules.add(m)
    for slot in getattr(exc, "on_slots", ()):
        m = _excitation_slot_module(slot)
        if m >= 0:
            modules.add(m)
    return modules


def _extract_on_hours(exc: Any) -> list[int]:
    """Return the list of ON-slot hour numbers for an excitation."""
    on_slots = getattr(exc, "on_slots", ())
    return [int(s.hour) for s in on_slots if hasattr(s, "hour")]


def _extract_off_hours(exc: Any) -> list[int]:
    """Return the list of OFF-slot hour numbers for an excitation."""
    off_slots = getattr(exc, "off_slots", ())
    return [int(s.hour) for s in off_slots if hasattr(s, "hour")]


def _excitation_weight(exc: Any) -> float:
    """Return the unified/price weight of an excitation, defaulting to 0.0."""
    return float(getattr(exc, "weight", 0.0))


# ---------------------------------------------------------------------------
# Direction classification
# ---------------------------------------------------------------------------


def _classify_direction(exc: Any) -> str:
    """Classify the shift direction for late-hour moves.

    Examines OFF-slot hours vs ON-slot hours relative to the early (0-7) and
    late (16-23) segments:

    - ``"off_early_on_late"``: all OFF hours in early, all ON hours in late.
    - ``"off_late_on_early"``: all OFF hours in late, all ON hours in early.
    - ``"other"``: everything else (including mid-segment or mixed moves).

    Mid-segment hours (8-15) are excluded from both early and late checks,
    so a move with OFF at hour 10 and ON at hour 22 is ``"other"``, not
    ``"off_early_on_late"``.
    """
    off_hours = _extract_off_hours(exc)
    on_hours = _extract_on_hours(exc)

    if not off_hours or not on_hours:
        return "other"

    off_early = all(
        _SEGMENT_EARLY[0] <= h <= _SEGMENT_EARLY[1] for h in off_hours
    )
    on_early = all(
        _SEGMENT_EARLY[0] <= h <= _SEGMENT_EARLY[1] for h in on_hours
    )
    off_late = all(
        _SEGMENT_LATE[0] <= h <= _SEGMENT_LATE[1] for h in off_hours
    )
    on_late = all(
        _SEGMENT_LATE[0] <= h <= _SEGMENT_LATE[1] for h in on_hours
    )

    if off_early and on_late:
        return "off_early_on_late"
    if off_late and on_early:
        return "off_late_on_early"
    return "other"


# ---------------------------------------------------------------------------
# ON-hour segment classification (per excitation)
# ---------------------------------------------------------------------------


def _on_hour_segments(on_hours: list[int]) -> set[str]:
    """Return the set of time segments spanned by a list of ON hours."""
    return {_hour_segment(h) for h in on_hours}


# ---------------------------------------------------------------------------
# Diversity pruning algorithm
# ---------------------------------------------------------------------------


def diversity_prune_excitations(
    excitations: list,
    weights: list | None = None,
    *,
    k: int = 50,
    diversity_first: bool = True,
) -> tuple[list, dict[str, Any]]:
    r"""Select a diverse top-K subset of excitations.

    Operates on the FULL post-physical-pruning list as an ADDITIONAL stage
    after ``prune_excitations()``.  Does NOT modify the original list.

    Algorithm (``diversity_first=True``):
        1. Build per-excitation metadata: modules, ON hours, move type, direction.
        2. **Per-module phase**: for each module with candidates, select the 2
           highest-weight excitations that touch it.
        3. **Per-hour-segment phase**: for each of {early, mid, late}, if no
           selected excitation covers that segment, add the highest-weight
           excitation whose ON hours fall in that segment.
        4. **Per-move-type phase**: for each move type present in candidates, if
           no selected excitation has that type, add the highest-weight one.
        5. **Direction phase**: if neither ``off_early_on_late`` nor
           ``off_late_on_early`` is represented, add the highest-weight
           excitation of each missing direction.
        6. **Weight fill**: fill remaining slots (up to *k*) with the
           highest-weight excitations not yet selected.

    When ``diversity_first=False``, performs a pure weight-sorted top-K
    selection with no diversity enforcement (used for ablation baselines).

    Args:
        excitations: List of excitation objects.  Must support:
            ``.off_slots``, ``.on_slots`` (tuples of ``Slot``),
            ``.move_id`` (str), ``.weight`` (float).
        weights: Optional parallel list of ``UnifiedWeightResult`` or float
            weights.  If provided, ``weights[i].total`` (or ``weights[i]``
            as float) is used instead of ``excitations[i].weight``.
            Defaults to ``None`` (use ``.weight`` attribute).
        k: Maximum number of excitations to return (default 50).
        diversity_first: If True, enforce diversity criteria before
            weight-based fill.  If False, pure weight-sorted top-K.

    Returns:
        ``(selected_excitations, report)`` where:

        - *selected_excitations*: list of exactly ``min(k, n)`` excitations.
        - *report*: dict with keys:

          * ``total_input`` — number of input excitations.
          * ``total_selected`` — number of selected excitations.
          * ``k_target`` — the *k* parameter.
          * ``diversity_enabled`` — whether diversity criteria were applied.
          * ``diversity_filled`` — number of slots filled by diversity criteria.
          * ``weight_filled`` — number of slots filled by pure weight ranking.
          * ``modules_covered`` — list of module indices present in output.
          * ``segments_covered`` — list of segment labels present in output.
          * ``move_types_covered`` — list of move type labels present in output.
          * ``directions_covered`` — list of direction labels present in output.
          * ``module_coverage`` — dict module → count in output.
          * ``segment_coverage`` — dict segment → count in output.
          * ``move_type_coverage`` — dict type → count in output.
          * ``direction_coverage`` — dict direction → count in output.
          * ``diversity_satisfied`` — bool, all criteria met.
    """
    n = len(excitations)
    if n == 0 or k <= 0:
        return [], {
            "total_input": n,
            "total_selected": 0,
            "k_target": k,
            "diversity_enabled": diversity_first,
            "diversity_filled": 0,
            "weight_filled": 0,
            "modules_covered": [],
            "segments_covered": [],
            "move_types_covered": [],
            "directions_covered": [],
            "module_coverage": {},
            "segment_coverage": {},
            "move_type_coverage": {},
            "direction_coverage": {},
            "diversity_satisfied": False,
            "status": "no_excitations" if n == 0 else "k_zero",
        }

    # ── Resolve weights ──────────────────────────────────────────────────
    resolved_weights: list[float] = []
    if weights is not None:
        for w in weights:
            if hasattr(w, "total"):
                resolved_weights.append(float(w.total))
            else:
                resolved_weights.append(float(w))
    else:
        resolved_weights = [_excitation_weight(e) for e in excitations]

    # ── Build metadata for each excitation ───────────────────────────────
    metadata: list[dict[str, Any]] = []
    for i, exc in enumerate(excitations):
        on_hours = _extract_on_hours(exc)
        meta: dict[str, Any] = {
            "index": i,
            "weight": resolved_weights[i],
            "modules": _extract_modules(exc),
            "on_hours": on_hours,
            "on_segments": _on_hour_segments(on_hours),
            "move_type": _classify_move_type(exc),
            "direction": _classify_direction(exc),
        }
        metadata.append(meta)

    # ── Select ───────────────────────────────────────────────────────────
    selected_indices: set[int] = set()

    # Pre-initialise grouping dicts (may be only partially filled if k is small)
    by_module: dict[int, list[int]] = {}
    by_segment: dict[str, list[int]] = {}
    by_type: dict[str, list[int]] = {}
    by_direction: dict[str, list[int]] = {}

    for meta in metadata:
        for m in meta["modules"]:
            by_module.setdefault(m, []).append(meta["index"])
        for seg in meta["on_segments"]:
            by_segment.setdefault(seg, []).append(meta["index"])
        by_type.setdefault(meta["move_type"], []).append(meta["index"])
        if meta["direction"] != "other":
            by_direction.setdefault(meta["direction"], []).append(meta["index"])

    if diversity_first:
        # --- Phase 1: Per-module diversity (>=2 per module) -----------------
        # Target 2 per module, but never exceed k total
        for mod, indices in by_module.items():
            if len(selected_indices) >= k:
                break
            sorted_indices = sorted(indices, key=lambda idx: resolved_weights[idx], reverse=True)
            for idx in sorted_indices:
                if len(selected_indices) >= k:
                    break
                selected_indices.add(idx)
                # Count how many from this module are already selected
                mod_selected = sum(
                    1 for sidx in selected_indices
                    if mod in metadata[sidx]["modules"]
                )
                if mod_selected >= 2:
                    break

        # --- Phase 2: Per-hour-segment diversity (>=1 per segment) -----------
        if len(selected_indices) < k:
            for seg in ("early", "mid", "late"):
                if len(selected_indices) >= k:
                    break
                candidates = by_segment.get(seg, [])
                if not candidates:
                    continue
                already_covered = any(idx in selected_indices for idx in candidates)
                if not already_covered:
                    best = max(candidates, key=lambda idx: resolved_weights[idx])
                    selected_indices.add(best)

        # --- Phase 3: Per-move-type diversity (>=1 per type) -----------------
        if len(selected_indices) < k:
            for mtype, indices in by_type.items():
                if len(selected_indices) >= k:
                    break
                already_covered = any(idx in selected_indices for idx in indices)
                if not already_covered:
                    best = max(indices, key=lambda idx: resolved_weights[idx])
                    selected_indices.add(best)

        # --- Phase 4: Direction diversity ------------------------------------
        if len(selected_indices) < k:
            for direction in ("off_early_on_late", "off_late_on_early"):
                if len(selected_indices) >= k:
                    break
                candidates = by_direction.get(direction, [])
                if not candidates:
                    continue
                already_covered = any(idx in selected_indices for idx in candidates)
                if not already_covered:
                    best = max(candidates, key=lambda idx: resolved_weights[idx])
                    selected_indices.add(best)

        diversity_filled = len(selected_indices)

        # --- Phase 5: Weight-fill to k ---------------------------------------
        remaining_candidates = sorted(
            [m for m in metadata if m["index"] not in selected_indices],
            key=lambda m: m["weight"],
            reverse=True,
        )
        while len(selected_indices) < k and remaining_candidates:
            selected_indices.add(remaining_candidates.pop(0)["index"])

        weight_filled = len(selected_indices) - diversity_filled
    else:
        # Pure weight-sorted top-K (no diversity)
        sorted_meta = sorted(metadata, key=lambda m: m["weight"], reverse=True)
        for m in sorted_meta[:k]:
            selected_indices.add(m["index"])
        diversity_filled = 0
        weight_filled = len(selected_indices)

    # ── Build output list (preserve original order) ──────────────────────
    selected = [excitations[i] for i in range(n) if i in selected_indices]

    # ── Compute coverage statistics ──────────────────────────────────────
    cov_modules: set[int] = set()
    cov_segments: set[str] = set()
    cov_types: set[str] = set()
    cov_directions: set[str] = set()
    mod_counts: dict[int, int] = {}
    seg_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}
    dir_counts: dict[str, int] = {}

    for i in selected_indices:
        meta = metadata[i]
        for m in meta["modules"]:
            cov_modules.add(m)
            mod_counts[m] = mod_counts.get(m, 0) + 1
        for seg in meta["on_segments"]:
            cov_segments.add(seg)
            seg_counts[seg] = seg_counts.get(seg, 0) + 1
        t = meta["move_type"]
        cov_types.add(t)
        type_counts[t] = type_counts.get(t, 0) + 1
        d = meta["direction"]
        cov_directions.add(d)
        dir_counts[d] = dir_counts.get(d, 0) + 1

    # ── Determine whether all criteria are satisfied ─────────────────────
    # Per-module: each module with any candidate must appear >=2 times
    all_modules_present = set(by_module.keys()) if diversity_first else set()
    modules_ok = all(mod_counts.get(m, 0) >= 2 for m in all_modules_present)

    # Per-segment: each segment with any candidate must appear
    all_segments_present = set(by_segment.keys()) if diversity_first else set()
    segments_ok = all(seg in cov_segments for seg in all_segments_present)

    # Per-type: each type with any candidate must appear
    all_types_present = set(by_type.keys()) if diversity_first else set()
    types_ok = all(t in cov_types for t in all_types_present)

    # Direction: both late-hour directions present (if candidates exist)
    dirs_ok = True
    if diversity_first:
        needed_dirs = set(by_direction.keys())
        for d in ("off_early_on_late", "off_late_on_early"):
            if d in needed_dirs and d not in cov_directions:
                dirs_ok = False

    criteria_satisfied = modules_ok and segments_ok and types_ok and dirs_ok

    # ── Determine status ──────────────────────────────────────────────────
    if n == 0:
        status = "no_excitations"
    elif len(selected) < k:
        status = "insufficient_candidates"
    else:
        status = "ok"

    report: dict[str, Any] = {
        "total_input": n,
        "total_selected": len(selected),
        "k_target": k,
        "diversity_enabled": diversity_first,
        "diversity_filled": diversity_filled,
        "weight_filled": weight_filled,
        "modules_covered": sorted(cov_modules),
        "segments_covered": sorted(cov_segments),
        "move_types_covered": sorted(cov_types),
        "directions_covered": sorted(cov_directions),
        "module_coverage": {str(k): v for k, v in sorted(mod_counts.items())},
        "segment_coverage": dict(sorted(seg_counts.items())),
        "move_type_coverage": dict(sorted(type_counts.items())),
        "direction_coverage": dict(sorted(dir_counts.items())),
        "diversity_satisfied": criteria_satisfied,
        "status": status,
    }

    return selected, report
