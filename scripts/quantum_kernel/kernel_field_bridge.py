#!/usr/bin/env python3
"""Neutral bridge module for Hybrid → unified_field dependencies.

Provides a stable API surface for all Hybrid-needed and A/B-needed symbols.
Imports the original modules from their archive location (``bak/unified_field/``)
and re-exports via a thin wrapper.  This keeps the Hybrid hot path and A/B
scripts insulated from archive moves.

Symbols re-exported from ``scripts.unified_field.unified_field_graph``:
    - ``_excitations_conflict``   → conflict detection between two excitations
    - ``_extract_on_hours``       → extract ON-hour set from an excitation
    - ``_DEFAULT_TSP_LATE_HOURS`` → (20, 21, 22, 23)
    - ``_parse_on_hours_from_move_id`` → parse ON hours from a move_id string
    - ``ResourceConstraint``      → resource constraint dataclass
    - ``GraphResult``             → graph construction result dataclass

Symbols re-exported from ``scripts.unified_field.unified_field_generators``:
    - ``_build_metric_unified_field``  → build metric ``UnifiedField`` from reference + budgets
    - ``_build_response_unified_field``→ build response-field excitations
    - ``_contiguous_windows``          → contiguous hour window iterator
    - ``_hours_label``                 → hour label formatter
    - ``GeneratorResult``              → generator output dataclass
"""

from __future__ import annotations

from scripts.unified_field.unified_field_graph import (
    GraphResult,
    ResourceConstraint,
    _DEFAULT_TSP_LATE_HOURS,
    _excitations_conflict,
    _extract_on_hours,
    _parse_on_hours_from_move_id,
)
from scripts.unified_field.unified_field_generators import (
    GeneratorResult,
    _build_metric_unified_field,
    _build_response_unified_field,
    _contiguous_windows,
    _hours_label,
)

__all__ = [
    "_excitations_conflict",
    "_extract_on_hours",
    "_DEFAULT_TSP_LATE_HOURS",
    "_build_metric_unified_field",
    "_build_response_unified_field",
    "_contiguous_windows",
    "_hours_label",
    "_parse_on_hours_from_move_id",
    "GeneratorResult",
    "GraphResult",
    "ResourceConstraint",
]
