"""Task 6 — LP shadow-price move scoring (FROZEN pre-registered formula).

This module is the single experimental variable of the LP-shadow-price
falsification test: it is a *drop-in* substitution of LP shadow prices for the
static price difference used by the price-only proxy in
``effective_kernel.py`` (line 346: ``EL_POWER_MW*(price_off-price_on)``). The
functional form is kept identical; only ``price`` is swapped for the per-hour
shadow price (``dualfield.c5`` / ``dualfield.c7``).

It is a **PURE** function of ``(move, DualField)`` — no LP solve, no I/O, no
global state — and is therefore fully unit-testable with synthetic duals.

Frozen move-value formula (``PREREGISTRATION.md`` §1, restated in
``.omo/notepads/quantum-kernel-push/decisions.md`` Task 1)::

    value(move) = Σ_t [ EL_POWER_MW · C5_dual_t · Δon_t
                        + η_EL · EL_POWER_MW · C7_dual_t · Δon_t ]

with ``EL_POWER_MW = 5.0`` and ``η_EL = 18.5 kg/MWh`` (README:82). ``Δon_t``:

- ``delete``     : −1 at the deleted module-hour, 0 elsewhere.
- ``insert``     : +1 at the inserted module-hour, 0 elsewhere.
- ``pair_swap``  : −1 at the off-hour and +1 at the on-hour, 0 elsewhere.

For a pair_swap this collapses to::

    score = EL_POWER_MW*(c5[on_h]-c5[off_h]) + η_EL*EL_POWER_MW*(c7[on_h]-c7[off_h])

The per-hour ``dualfield.c5[h]`` / ``dualfield.c7[h]`` arrays are ALREADY in
margin-sense (sign-flipped) and probability-weighted by Task 5. We do **not**
re-flip the sign or re-weight by ``pi`` here.

Frozen sign mapping (``PREREGISTRATION.md`` §1.2): a **positive** ``value(move)``
predicts ``Δmargin > 0`` (the move is predicted to raise the full-LP gross
margin); a **negative** value predicts ``Δmargin < 0``.

Zero-dual handling (``PREREGISTRATION.md`` §4): when every hour contributing to
a move is in ``dualfield.zero_dual_hours`` the move carries **no signal** — its
score's basis is non-binding. Such moves are flagged ``no_signal=True`` and must
be **excluded** from Gate-1 sign-agreement counting (they are neither agreeing
nor disagreeing). The ``no_signal`` flag is a property of the contributing
hours' binding state, independent of the exact numeric score value.
"""

from __future__ import annotations

from typing import Any, NamedTuple

# --------------------------------------------------------------------------- #
# Physical constants (frozen; sourced from data files + README:82, NOT a solve)
# Restated in PREREGISTRATION.md §0 and notepad decisions.md Task 1.
# --------------------------------------------------------------------------- #
EL_POWER_MW: float = 5.0   # per-module electrolyser power, P_EL = 5 MW
ETA_EL: float = 18.5       # electrolyser hydrogen yield, η_EL = 18.5 kg/MWh


class ScoredMove(NamedTuple):
    """One scored move.

    Tuple-compatible with the pre-registration's ``(move_id, dual_score, sign)``
    contract (the first three positional fields), extended with the ``no_signal``
    flag required by ``PREREGISTRATION.md`` §4. Downstream (Tasks 9/13/15) may
    unpack the leading 3-tuple or read ``.no_signal`` to exclude non-binding
    moves from sign-agreement counting.

    Fields
    ------
    move_id : str
        Stable identifier of the move.
    dual_score : float
        ``value(move)`` under the frozen formula, in £.
    sign : int
        ``sign(dual_score)`` ∈ {−1, 0, +1}. Positive predicts Δmargin > 0
        (frozen mapping). ``0`` means the first-order estimate is exactly zero.
    no_signal : bool
        ``True`` when every contributing hour is in
        ``dualfield.zero_dual_hours`` (non-binding basis). Such moves are
        excluded from Gate-1 sign-agreement counting and are NOT a confident
        sign even if ``sign`` happens to be non-zero.
    """

    move_id: str
    dual_score: float
    sign: int
    no_signal: bool


# --------------------------------------------------------------------------- #
# Robust move accessors — support BOTH effective_kernel move dataclasses
# (PairSwapMove / DeleteMove / InsertMove) AND loaded-record dicts from
# fixtures_dual.load_selected_moves. Returns a list of (hour, Δon) contributions.
# --------------------------------------------------------------------------- #


def _slot_hour(slot: Any) -> int:
    """Extract the HOUR index from a slot.

    A slot is either an ``effective_kernel.Slot`` dataclass (``.hour``) or a
    ``(module, hour)`` 2-tuple/list (loaded-record shape, hour = index 1) or a
    ``{"module":..., "hour":...}`` dict.
    """
    if hasattr(slot, "hour"):
        return int(slot.hour)
    if isinstance(slot, dict):
        return int(slot["hour"])
    # (module, hour) tuple/list
    return int(slot[1])


def _move_id(move: Any) -> str:
    """Read the move identifier from a dataclass or dict."""
    if isinstance(move, dict):
        return str(move.get("move_id", "<unknown>"))
    return str(getattr(move, "move_id", "<unknown>"))


def _contributions(move: Any) -> list[tuple[int, float]]:
    """Return the move's per-hour on-indicator deltas as ``[(hour, Δon), ...]``.

    Detects the move family structurally so it works for the frozen
    effective_kernel dataclasses and for loader dicts without importing the
    heavy ``effective_kernel`` module (keeping this a pure, light-weight unit):

    - pair_swap : has both an off-slot and an on-slot  -> [(off, −1), (on, +1)]
    - insert    : on-only (off-slot absent/None)        -> [(on, +1)]
    - delete    : off-only (on-slot absent/None)        -> [(off, −1)]

    An explicit ``move_type`` (dict key or attribute) is honoured first when
    present; otherwise the family is inferred from which slots are populated.
    """
    # --- gather off / on slots and an optional explicit type ---------------- #
    if isinstance(move, dict):
        move_type = move.get("move_type")
        off_slot = move.get("off") if "off" in move else move.get("off_slot")
        on_slot = move.get("on") if "on" in move else move.get("on_slot")
        # single-slot dicts (delete/insert) may use a bare "slot" key
        if off_slot is None and on_slot is None and "slot" in move:
            slot = move["slot"]
            if move_type == "delete":
                off_slot = slot
            elif move_type == "insert":
                on_slot = slot
            else:  # ambiguous bare slot without type -> treat as insert (+1)
                on_slot = slot
    else:
        move_type = getattr(move, "move_type", None)
        # PairSwapMove exposes off_slot + on_slot; Delete/Insert expose `slot`
        # plus an `on_slot` property (None for delete, self.slot for insert).
        off_slot = getattr(move, "off_slot", None)
        on_slot = getattr(move, "on_slot", None)
        slot = getattr(move, "slot", None)
        if off_slot is None and on_slot is None and slot is not None:
            # bare single-slot dataclass with no on_slot info: fall back on type
            if move_type == "delete":
                off_slot = slot
            else:
                on_slot = slot

    contribs: list[tuple[int, float]] = []
    if off_slot is not None:
        contribs.append((_slot_hour(off_slot), -1.0))
    if on_slot is not None:
        contribs.append((_slot_hour(on_slot), +1.0))

    if not contribs:
        raise ValueError(
            f"cannot determine on-indicator deltas for move {move!r}: "
            "no off/on/slot information found"
        )
    return contribs


def _sign(value: float) -> int:
    """Three-way sign of a float: −1 / 0 / +1 (exact, per frozen mapping)."""
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def score_move(move: Any, dualfield: Any) -> float:
    """Return the frozen-formula dual score ``value(move)`` in £.

    Pure function of ``(move, DualField)``. Implements verbatim::

        value = Σ_t [ EL_POWER_MW · c5[t] · Δon_t
                      + η_EL · EL_POWER_MW · c7[t] · Δon_t ]

    using the per-hour, margin-sense, pi-weighted duals ``dualfield.c5`` and
    ``dualfield.c7`` (Task 5 output). Positive predicts Δmargin > 0.

    Parameters
    ----------
    move
        A ``PairSwapMove`` / ``DeleteMove`` / ``InsertMove`` dataclass instance,
        or a loaded-record dict (``{"off": (m,h), "on": (m,h), ...}``), or a
        single-slot dict with an explicit ``move_type``.
    dualfield
        A ``DualField`` (or any object exposing 24-length ``c5`` and ``c7``).

    Returns
    -------
    float
        ``value(move)`` in £.
    """
    c5 = dualfield.c5
    c7 = dualfield.c7
    score = 0.0
    for hour, delta in _contributions(move):
        # EL_POWER_MW MW added to the C5 power balance and
        # η_EL·EL_POWER_MW = 92.5 kg/h added to the C7 H2-tank balance per on-hour.
        score += delta * (
            EL_POWER_MW * float(c5[hour])
            + ETA_EL * EL_POWER_MW * float(c7[hour])
        )
    return float(score)


def _is_no_signal(move: Any, dualfield: Any) -> bool:
    """True when EVERY contributing hour is in ``dualfield.zero_dual_hours``.

    Per ``PREREGISTRATION.md`` §4 the move then carries no signal: its score's
    basis is a non-binding constraint set. This is a property of the
    contributing hours' binding state, decided independently of the numeric
    score value.
    """
    zero_hours = set(int(h) for h in getattr(dualfield, "zero_dual_hours", []) or [])
    if not zero_hours:
        return False
    contrib_hours = [h for h, _ in _contributions(move)]
    return all(h in zero_hours for h in contrib_hours)


def score_moves(moves: Any, dualfield: Any) -> list[ScoredMove]:
    """Score a sequence of moves against one ``DualField``.

    Returns a list of :class:`ScoredMove` ``(move_id, dual_score, sign,
    no_signal)``. The leading three fields satisfy the pre-registration's
    ``(move_id, dual_score, sign)`` contract; ``no_signal`` flags moves whose
    every contributing hour is in ``dualfield.zero_dual_hours`` (excluded from
    Gate-1 sign-agreement counting — not a confident sign).

    Pure function: no LP, no I/O.
    """
    scored: list[ScoredMove] = []
    for move in moves:
        value = score_move(move, dualfield)
        no_signal = _is_no_signal(move, dualfield)
        scored.append(
            ScoredMove(
                move_id=_move_id(move),
                dual_score=value,
                sign=_sign(value),
                no_signal=no_signal,
            )
        )
    return scored


# --------------------------------------------------------------------------- #
# TEST-ONLY helper (not part of the production scoring path).
# Builds a minimal pair_swap move so the frozen-formula assertion can be
# exercised with synthetic duals without importing the heavy effective_kernel.
# Mirrors the PairSwapMove duck-type: ``.off_slot.hour`` / ``.on_slot.hour``.
# --------------------------------------------------------------------------- #


class _DemoSlot(NamedTuple):  # test-only
    module: int
    hour: int


class _DemoPairSwap(NamedTuple):  # test-only
    move_id: str
    off_slot: _DemoSlot
    on_slot: _DemoSlot


def _demo_pairswap(on_hour: int, off_hour: int, module: int = 0) -> _DemoPairSwap:
    """TEST-ONLY: construct a minimal pair_swap move (on/off at given hours).

    Structurally identical (for scoring purposes) to
    ``effective_kernel.PairSwapMove``: scoring reads ``off_slot.hour`` and
    ``on_slot.hour``. Not used by production code.
    """
    return _DemoPairSwap(
        move_id=f"demo_m{module}_off{off_hour}_on{on_hour}",
        off_slot=_DemoSlot(module, off_hour),
        on_slot=_DemoSlot(module, on_hour),
    )
