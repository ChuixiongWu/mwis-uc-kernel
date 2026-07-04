#!/usr/bin/env python3
"""Task 15 — Gate-2 conditional greedy add-one LP margin search.

Gate-2 runs **only if Gate-1 PRIMARY passes** (PREREGISTRATION.md §3).
Since Gate-1 verdict is FAIL (Task 13), this script records a not_run
status and exits.  No LP is solved, no candidates are generated.

For the skeleton (future PASS path), the greedy add-one-by-funnel
algorithm would use:
  - T6  dual scores  (score_move on chrono_114 baseline DualField)
  - T7  bottleneck labels  (label_hours → safe_insert / redundant_ON)
  - T14 validation funnel  (screen → Tier 0/1/2 filtering)
  - T8  baseline LP margin: £10197.896675 (chrono_114 reference)

Single-instance disclaimer (PREREGISTRATION.md §3): any Gate-2 pass
is an existence proof on ONE day / ONE 100-scenario draw, NOT a
generalisation claim.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# ── path wiring ────────────────────────────────────────────────────────────
THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
SRC = ROOT / "q100_green_h2_commitment_v1" / "src"
for _p in (ROOT, OUR_WORK, str(SRC)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RESULTS_DIR = THIS_DIR / "results"
GATE1_ARTIFACT = RESULTS_DIR / "gate1_sign_eval.json"
GATE2_ARTIFACT = RESULTS_DIR / "gate2_margin.json"

# Frozen constants (PREREGISTRATION.md §0, §3)
REFERENCE_MARGIN_GBP = 10197.896675
PREREG_CITE = "PREREGISTRATION.md §3: Gate-2 runs only if Gate-1 PRIMARY passes"
SINGLE_INSTANCE_DISCLAIMER = (
    "Gate-2 is run on one day and one 100-scenario realisation. "
    "A pass is an existence proof that LP shadow prices can drive a "
    "margin-improving refinement on this instance. It is NOT a "
    "generalisation claim across days, price paths, or scenario draws."
)


# ── helpers ─────────────────────────────────────────────────────────────────

def _load_gate1_verdict() -> dict[str, Any]:
    """Return the Gate-1 verdict record (verdict, metrics, thresholds, …)."""
    if not GATE1_ARTIFACT.exists():
        raise FileNotFoundError(
            f"Gate-1 artifact not found: {GATE1_ARTIFACT}. "
            "Run Task 13 (gate1_eval.py) first."
        )
    with open(GATE1_ARTIFACT) as fh:
        return json.load(fh)


def _write_not_run(gate1_record: dict[str, Any]) -> None:
    """Write a gate2_margin.json recording that Gate-2 was skipped."""
    payload: dict[str, Any] = {
        "status": "not_run",
        "reason": "gate1_failed",
        "gate1_verdict": gate1_record.get("verdict", "UNKNOWN"),
        "gate1_artifact": str(GATE1_ARTIFACT.relative_to(ROOT)),
        "prereg_cite": PREREG_CITE,
        "single_instance_disclaimer": SINGLE_INSTANCE_DISCLAIMER,
        "reference_margin_gbp": REFERENCE_MARGIN_GBP,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(GATE2_ARTIFACT, "w") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")


# ── skeleton for future PASS path ───────────────────────────────────────────

def _greedy_add_one_by_funnel(
    labels: dict[int, str],
    dualfield: Any,
    day: str = "2026-04-09",
) -> dict[str, Any]:
    """SKELETON — greedy add-one LP search (NOT executed when Gate-1 FAILED).

    Algorithm outline:
      1. Start from chrono_114 reference schedule.
      2. Rank OFF-hours labelled ``safe_insert`` by descending dual score.
      3. Greedily add the highest-dual-score compatible move:
         a. Build a candidate sample (toggle one module-hour).
         b. Run Tier-1 partial_milp (``run_partial_milp``).
         c. If feasible & improves, run full LP (``solve_with_sensitivity``).
         d. If margin improves vs reference, keep the move; else discard.
      4. Repeat until no improving move remains.
      5. Final margin vs £10197.90.

    Single-instance disclaimer applies — this is one day, one draw.

    This function is a *stub* and will raise NotImplementedError until
    Gate-1 PRIMARY passes and the full Gate-2 apparatus is wired.
    """
    raise NotImplementedError(
        "Gate-2 greedy add-one search is only available when Gate-1 "
        "PRIMARY passes. Gate-1 verdict is FAIL — see gate2_margin.json."
    )


# ── main entry point ────────────────────────────────────────────────────────

def run_gate2() -> int:
    """Decide and act based on Gate-1 verdict.

    Returns 0 (exit code) in all cases except unexpected errors.
    """
    gate1 = _load_gate1_verdict()
    verdict = gate1.get("verdict", "UNKNOWN")

    if verdict == "PASS":
        # Gate-1 PRIMARY passed → Gate-2 is eligible.
        # This path is a stub for future experiments.
        print("[gate2_margin] Gate-1 PRIMARY PASSED — Gate-2 eligible.")
        print("[gate2_margin] SKELETON: greedy add-one-by-funnel not yet wired.")
        print("[gate2_margin] Writing provisional 'eligible' status.")
        _write_not_run(gate1)  # overwritten later by real run
        return 0

    # Gate-1 FAIL (or UNKNOWN) → Gate-2 must NOT run.
    print(f"[gate2_margin] Gate-1 verdict = {verdict}")
    print("[gate2_margin] PREREGISTRATION.md §3: Gate-2 runs only if "
          "Gate-1 PRIMARY passes.")
    print("[gate2_margin] Condition NOT met — writing not_run status.")
    _write_not_run(gate1)
    print(f"[gate2_margin] Wrote {GATE2_ARTIFACT}")
    return 0


# ── direct execution ────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.exit(run_gate2())
