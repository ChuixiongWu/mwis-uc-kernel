#!/usr/bin/env python3
"""Non-destructive LP shadow-price capture (Task 5).

The production pipeline (``repair.build_repair_payload``) runs ``lp_repair``
and then immediately collapses the raw result through ``summarize_lp``, which
keeps only the objective/violation scalars and **discards** the
``lp_sensitivity`` block (the HiGHS dual/marginal arrays).  This module is the
*single source of truth* for marginal values used by all downstream scoring
(Task 6 ``score_move``, Task 7 ``label_hours``, Task 8 baseline, Tasks 10/11).

Two functions:

- ``solve_with_sensitivity`` — replicates the exact ``repair.py`` call path
  (``serialized_lp`` guard + ``setup_case_for_day`` + ``lp_repair``) **without**
  the ``summarize_lp`` drop, returning the RAW ``lp_repair`` dict including
  ``lp_sensitivity``.  It does NOT edit ``lp_repair.py`` or ``repair.py`` — it
  wraps them.
- ``extract_duals`` — slices the C5/C7 equality marginals, probability-weights
  them across scenarios, sign-flips them into *margin-sense* duals (per the
  frozen PREREGISTRATION sign mapping §1.1/§1.2), and returns a populated
  ``DualField``.

FROZEN CONTRACT (PREREGISTRATION.md §1.1/§1.2, decisions.md Task 1) — obeyed
verbatim:

    M5 = eqlin.marginals.values[0      : T*S].reshape(T, S)   # C-order
    M7 = eqlin.marginals.values[2*T*S  : 3*T*S].reshape(T, S) # C-order
    C5_dual_t = - sum_s pi[s] * M5[t, s]
    C7_dual_t = - sum_s pi[s] * M7[t, s]
    c8        = ineqlin.marginals.values[0 : S]

Sign convention (MANDATORY leading minus):
    The LP minimises ``J = -gross_margin`` (see lp_repair ``sign_convention``).
    The reported ``eqlin.marginals`` are therefore minimisation marginals of J.
    By the envelope theorem  d(J*)/db = marginal, and since gross_margin = -J,
        d(gross_margin*)/db = -(minimisation marginal).
    The leading minus signs above convert raw minimisation marginals into
    margin-sense duals, so a POSITIVE dual means "raises gross margin".
    ``score_move`` (Task 6) relies on this orientation.

INDEXING-CONTRACT VERIFICATION (PREREGISTRATION.md §5):
    The prereg COMMITS to a t-major / s-minor C-order layout for the C5/C7
    equality rows.  This was confirmed against the REAL constraint builder in
    ``lp_repair.py``: both the C5 block (lines ~366-389) and the C7 block
    (lines ~414-438) iterate ``for t in range(T): for s in range(S): ... row += 1``,
    so equality row index ``r = t*S + s`` maps to ``(t, s)`` — exactly C-order
    (t-major, s-minor).  ``numpy.reshape(T, S)`` (C-order default) reproduces
    this mapping.  The committed contract MATCHES the real layout; no
    discrepancy to record as a threat-to-validity for Task 5.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

# ── sys.path wiring (mirrors repair.py so quantum_energy.* resolves) ───────
THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
PACKAGE = ROOT / "q100_green_h2_commitment_v1"
SRC = PACKAGE / "src"
for _p in (ROOT, OUR_WORK, SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Reuse the EXACT production call path (case dir constant + case setup + solver)
# without replicating any of it by hand.  These imports do NOT trigger a solve.
from scripts.quantum_kernel.lp_guard import serialized_lp  # noqa: E402
from scripts.quantum_kernel.repair import (  # noqa: E402
    DATA_Q192,
    lp_repair,
    setup_case_for_day,
)
from scripts.tests.fixtures_dual import DualField  # noqa: E402

# ── Documented tolerances / heuristics ─────────────────────────────────────
# zero_dual_hours: an hour is treated as carrying "no signal" when its
# margin-sense expected C5 dual is within this absolute band of zero
# (units: GBP / MWh).  A non-binding power-balance hour produces a zero
# marginal (PREREGISTRATION §4); 1e-9 keeps genuine micro-marginals while
# rejecting numerical dust from HiGHS.
ZERO_DUAL_TOL: float = 1e-9

# degenerate flag (heuristic, threat-to-validity ONLY — never flips a Gate
# pass/fail per PREREGISTRATION §5).  LP degeneracy with a non-unique optimal
# basis commonly prices a large fraction of the C5/C7 equality constraints at
# (near-)zero.  Flag when more than DEGENERATE_FRACTION of the 2*T*S C5/C7
# marginals fall within DEGENERATE_TOL of zero, or when the solver itself
# reports the sensitivity block as unavailable.
DEGENERATE_TOL: float = 1e-7
DEGENERATE_FRACTION: float = 0.5


def solve_with_sensitivity(
    sample: dict[str, int],
    day: str,
    *,
    delivery_min_kg: float | None = None,
    delivery_max_kg: float | None = None,
    fix_terminal_state: bool = False,
) -> dict[str, Any]:
    """Run ``lp_repair`` for *day* and return the RAW result, including duals.

    Replicates ``repair.build_repair_payload``'s call path
    (``serialized_lp`` -> ``setup_case_for_day`` -> ``lp_repair``) but does NOT
    pass the result through ``summarize_lp``, so the ``lp_sensitivity`` block
    (HiGHS marginals) survives.  ``lp_repair.py`` and ``repair.py`` are wrapped,
    not modified.

    Parameters
    ----------
    sample
        EL/FC commitment dict (``u_EL_{i}_{t}`` / ``u_FC_{j}_{t}``).
    day
        Day key (e.g. ``"2026-04-09"``); selects ``prices_n2ex_{day}.csv`` and
        ``STABLE/<day>/build_meta.json`` via ``setup_case_for_day``.
    delivery_min_kg, delivery_max_kg
        C8 delivery bounds; ``None`` => contract default / unbounded above
        (passed straight through to ``lp_repair``).
    fix_terminal_state
        Default ``False`` (rolling-horizon mode, matching
        ``build_repair_payload``).  ``True`` enforces the cyclic terminal
        equalities.

    Returns
    -------
    dict
        The raw ``lp_repair`` payload.  Always contains ``status``
        (``"optimal"`` | ``"infeasible"``) and ``lp_sensitivity`` (present even
        on an infeasible solve, though its marginal arrays may be ``None``).
    """
    # serialized_lp: exclusive lock + snapshot/restore of shared mutable files
    # + day-switch guard (Task 3).  setup_case_for_day writes prices.csv /
    # initial_state.csv for `day`; lp_repair reads DATA_Q192.
    with serialized_lp(day):
        setup_case_for_day(day)
        lp_result = lp_repair(
            DATA_Q192,
            sample,
            fix_terminal_state=fix_terminal_state,
            delivery_min_kg=delivery_min_kg,
            delivery_max_kg=delivery_max_kg,
        )
    return lp_result


def _marginal_values(group: Any) -> np.ndarray | None:
    """Return the flat marginals array of an lp_sensitivity group, or None.

    Defensive against the several shapes ``lp_repair._array_payload`` can emit:
    ``None`` (infeasible / unavailable) or ``{"shape": [...], "values": [...]}``.
    """
    if not isinstance(group, dict):
        return None
    marginals = group.get("marginals")
    if not isinstance(marginals, dict):
        return None
    values = marginals.get("values")
    if values is None:
        return None
    return np.asarray(values, dtype=float)


def extract_duals(lp_result: dict[str, Any], pi: Any) -> DualField:
    """Extract margin-sense C5/C7 (and C8) duals from a raw lp_repair result.

    Implements PREREGISTRATION.md §1.1/§1.2 verbatim (see module docstring).

    On any non-``optimal`` status or missing/empty sensitivity block, returns a
    ``DualField`` with ``status`` propagated and all dual arrays ``None`` (no
    crash) so callers can skip the move cleanly — never silently swallowed.

    Parameters
    ----------
    lp_result
        Raw dict from ``solve_with_sensitivity`` / ``lp_repair`` (or a synthetic
        ``{"lp_sensitivity": synthetic_lp_sensitivity(), "status": "optimal"}``).
    pi
        Scenario probability weights, ``len == S``, ``sum == 1`` (``CaseData.pi``
        from ``scenarios.csv`` ``probability`` column, sorted by ``scenario_id``;
        see ``quantum_energy/io.py`` ~line 190).

    Returns
    -------
    DualField
        ``c5`` / ``c7`` shape ``(T,)``, ``c5_raw`` / ``c7_raw`` shape ``(T, S)``,
        ``c8`` shape ``(S,)`` or ``None``, plus ``status``, ``degenerate`` and
        ``zero_dual_hours``.
    """
    status = str(lp_result.get("status", "unknown"))
    sens = lp_result.get("lp_sensitivity")

    # ── Guard: no usable sensitivity (infeasible / failed solve) ──────────
    if status != "optimal" or not isinstance(sens, dict):
        return DualField(
            c5=None,
            c7=None,
            c5_raw=None,
            c7_raw=None,
            c8=None,
            status=status,
            degenerate=False,
            zero_dual_hours=[],
        )

    dimensions = sens.get("dimensions", {}) or {}
    T = int(dimensions["T"])
    S = int(dimensions["S"])

    groups = sens.get("groups", {}) or {}
    eq_values = _marginal_values(groups.get("eqlin"))

    # eqlin marginals can be absent even when status=="optimal" for some solver
    # modes — treat as "no usable duals", do not crash.
    if eq_values is None or eq_values.size < 3 * T * S:
        return DualField(
            c5=None,
            c7=None,
            c5_raw=None,
            c7_raw=None,
            c8=None,
            status=status,
            degenerate=False,
            zero_dual_hours=[],
        )

    # ── Frozen slices + C-order (t-major, s-minor) reshape ────────────────
    # Confirmed against the real lp_repair constraint builder: row = t*S + s.
    M5 = eq_values[0 : T * S].reshape(T, S)              # C5 power-balance
    M7 = eq_values[2 * T * S : 3 * T * S].reshape(T, S)  # C7 H2-tank dynamics

    pi_arr = np.asarray(pi, dtype=float).reshape(-1)
    if pi_arr.size != S:
        raise ValueError(
            f"pi length {pi_arr.size} does not match S={S} from lp_sensitivity"
        )

    # ── Probability-weighted, sign-flipped to margin-sense (MANDATORY minus)
    # C5_dual_t = - sum_s pi[s] * M5[t, s] ; same for C7.
    c5_dual = -(M5 * pi_arr[None, :]).sum(axis=1)  # shape (T,)
    c7_dual = -(M7 * pi_arr[None, :]).sum(axis=1)  # shape (T,)

    # ── C8 delivery-minimum inequality marginals: first S rows ────────────
    ineq_values = _marginal_values(groups.get("ineqlin"))
    if ineq_values is not None and ineq_values.size >= S:
        c8 = ineq_values[0:S].copy()
    else:
        c8 = None

    # ── zero_dual_hours: non-binding power-balance hours (no signal) ───────
    zero_dual_hours = [t for t in range(T) if abs(float(c5_dual[t])) <= ZERO_DUAL_TOL]

    # ── degeneracy heuristic (threat-to-validity flag only) ───────────────
    c5c7 = np.concatenate([M5.ravel(), M7.ravel()])
    near_zero_fraction = (
        float(np.mean(np.abs(c5c7) <= DEGENERATE_TOL)) if c5c7.size else 0.0
    )
    solver_unavailable = not bool(sens.get("available", True))
    degenerate = bool(near_zero_fraction > DEGENERATE_FRACTION or solver_unavailable)

    return DualField(
        c5=c5_dual,
        c7=c7_dual,
        c5_raw=M5,
        c7_raw=M7,
        c8=c8,
        status=status,
        degenerate=degenerate,
        zero_dual_hours=zero_dual_hours,
    )
