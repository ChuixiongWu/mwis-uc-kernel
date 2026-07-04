#!/usr/bin/env python3
"""Shared workflow contracts for quantum-kernel experiments.

Defines five dataclasses (:class:`KernelSpec`, :class:`SampleSet`,
:class:`UCSchedule`, :class:`Scorecard`, :class:`WorkflowRun`) with
JSON serialization that transparently handles tuples (serialised as
lists, restored on deserialization).

Usage
-----
    spec = KernelSpec.from_json('{"day": "2026-04-09", ...}')
    print(spec.to_json(indent=2))
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from typing import Any, get_args, get_origin, get_type_hints


# ── helpers ──────────────────────────────────────────────────────────────────


def _prepare(obj: Any) -> Any:
    """Recursively convert tuples to lists for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _prepare(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_prepare(v) for v in obj]
    return obj


def _restore(obj: Any, tp: Any = None) -> Any:
    """Recursively restore lists → tuples where the type hint says ``tuple``.

    ``tp`` is the annotated type for the current position (obtained from
    the dataclass field annotation).  It is recursively decomposed so that
    e.g. ``list[tuple[int, int]]`` correctly converts inner lists to tuples
    while keeping the outer container as a list.
    """
    if tp is None or tp is Any:
        return obj

    origin = get_origin(tp)

    # tuple[X, Y]  ->  convert list back to tuple
    if origin is tuple:
        if isinstance(obj, list):
            args = get_args(tp)
            if args and args[-1] is not ...:
                return tuple(
                    _restore(v, args[i] if i < len(args) else args[-1])
                    for i, v in enumerate(obj)
                )
            return tuple(_restore(v) for v in obj)
        return obj

    # list[X]  ->  recurse into elements
    if origin is list:
        if isinstance(obj, list):
            (arg,) = get_args(tp) or (Any,)
            return [_restore(v, arg) for v in obj]
        return obj

    # dict[K, V]  ->  recurse into values
    if origin is dict:
        if isinstance(obj, dict):
            (_, v_tp) = get_args(tp) or (Any, Any)
            return {k: _restore(v, v_tp) for k, v in obj.items()}
        return obj

    return obj


_SENTINEL = object()


def _from_dict(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    """Build a kwargs dict for a dataclass *cls* with tuple restoration."""
    hints = get_type_hints(cls)
    restored: dict[str, Any] = {}
    for f in fields(cls):
        raw = data.get(f.name, _SENTINEL)
        if raw is _SENTINEL:
            if f.default is not dataclasses.MISSING:
                restored[f.name] = f.default
            elif f.default_factory is not dataclasses.MISSING:
                restored[f.name] = f.default_factory()
            else:
                restored[f.name] = None
        else:
            restored[f.name] = _restore(raw, hints.get(f.name, Any))
    return restored


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ── contracts ────────────────────────────────────────────────────────────────


@dataclass
class KernelSpec:
    """A MWIS kernel specification on a King graph.

    Carries enough information to reconstruct the King graph and submit
    it to a quantum (or classical) solver.
    """

    day: str
    selector: str
    n_mod: int
    t_window: int
    start_hour: int
    hours: list[int]
    score: float
    nodes: list[tuple[int, int]]
    king_graph_edges: list[tuple[int, int]]
    weights: dict[str, float]
    positions: dict[str, tuple[float, float]]
    tw_bound: int
    diagnostics: dict[str, Any]

    # ── serialization ────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return _prepare(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KernelSpec:
        return cls(**_from_dict(cls, data))

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> KernelSpec:
        return cls.from_dict(json.loads(raw))


@dataclass
class SampleSet:
    """Collection of independent samples (shots) from a quantum or heuristic solver.

    Each entry in ``solutions`` is a dict with keys ``selected_nodes`` (list of str)
    and ``objective`` (float).  Summary statistics provide aggregate quality metrics.
    """

    solutions: list[dict[str, Any]]
    valid_rate: float
    best_ratio: float
    shots: int
    wall_time_s: float

    def to_dict(self) -> dict[str, Any]:
        return _prepare(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SampleSet:
        return cls(**_from_dict(cls, data))

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> SampleSet:
        return cls.from_dict(json.loads(raw))


@dataclass
class UCSchedule:
    """A feasible (or candidate) unit-commitment schedule from the LP repair step.

    ``commitments`` maps variable names (e.g. ``"u_EL_0_0"``) to binary
    on/off values.  The remaining fields summarise economic and physical
    outcomes of the schedule.
    """

    commitments: dict[str, int]
    profit: float
    h2_kg: float
    feasible: bool

    def to_dict(self) -> dict[str, Any]:
        return _prepare(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UCSchedule:
        return cls(**_from_dict(cls, data))

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> UCSchedule:
        return cls.from_dict(json.loads(raw))


@dataclass
class Scorecard:
    """Route / schedule evaluation metrics produced by the LP repairer.

    Fields mirror the ``lp_summary`` section of repair artifacts.  Numeric
    fields may be ``None`` when the LP did not reach an optimal status.
    """

    dispatch_gross_margin_gbp: float | None
    h2_produced_kg_expected: float | None
    h2_sold_total_kg_expected: float | None
    max_c7_residual: float | None
    max_c8_violation: float | None
    lp_status: str
    n_el_on: int
    n_fc_on: int

    def to_dict(self) -> dict[str, Any]:
        return _prepare(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scorecard:
        return cls(**_from_dict(cls, data))

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> Scorecard:
        return cls.from_dict(json.loads(raw))


@dataclass
class WorkflowRun:
    """Assembly metadata that ties together a full experiment run.

    Records the experiment parameters, the time of the run, and optional
    references to the four sub-contracts that constitute the pipeline:
    kernel selection → sampling → UC scheduling → scoring.
    """

    day: str
    selector: str
    n_mod: int
    t_window: int
    start_hour: int
    periphery_policy: str
    lp_solve_seconds: float | None = None
    n_lp_variables: int | None = None
    timestamp: str | None = None

    def __post_init__(self) -> None:
        if self.timestamp is None:
            object.__setattr__(self, "timestamp", _now_iso())

    def to_dict(self) -> dict[str, Any]:
        return _prepare(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkflowRun:
        return cls(**_from_dict(cls, data))

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> WorkflowRun:
        return cls.from_dict(json.loads(raw))
