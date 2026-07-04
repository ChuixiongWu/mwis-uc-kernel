#!/usr/bin/env python3
"""Task 13 — Gate-1 falsification evaluation (HEADLINE result).

Loads the per-move ground truth (Task 11, 34 records), scores every move
against the chrono_114 baseline DualField (Task 8), builds a confusion table,
and applies the FROZEN Gate-1 rule from PREREGISTRATION.md to produce a
binding PASS or FAIL verdict.

PRIMARY (frozen, both conditions required):
  (a) Overall sign-agreement ≥ 80% on scored moves (excl. no_signal and zero-Δ).
  (b) On the price-wrong subset (price-only sign ≠ LP sign), dual sign must
      agree with LP sign on ≥ 100% of those moves.

SECONDARY (diagnostic only — MUST NOT overturn PRIMARY):
  Sum of dual_scores for the chrono_114 12-move bundle is negative.

Output: ``scripts/quantum_kernel/results/gate1_sign_eval.json``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

# ── sys.path wiring ───────────────────────────────────────────────────────
THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
SRC = ROOT / "q100_green_h2_commitment_v1" / "src"
for _p in (ROOT, OUR_WORK, str(SRC)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.quantum_kernel.dual_scoring import (  # noqa: E402
    EL_POWER_MW,
    ETA_EL,
    ScoredMove,
    _contributions,
    _is_no_signal,
    _move_id,
    _sign,
    score_move,
)
from scripts.quantum_kernel.lp_sensitivity_capture import extract_duals  # noqa: E402
from scripts.quantum_kernel.repair import DATA_Q192  # noqa: E402
from scripts.tests.fixtures_dual import DualField, load_selected_moves  # noqa: E402
from quantum_energy.io import load_case  # noqa: E402

# ── Constants ──────────────────────────────────────────────────────────────
GROUND_TRUTH_PATH = (
    OUR_WORK / "quantum_kernel" / "results" / "per_move_ground_truth.json"
)
BASELINE_PATH = (
    OUR_WORK / "quantum_kernel" / "results" / "reproduce_baseline_chrono114.json"
)
CHRONO114_MOVES_PATH = (
    OUR_WORK
    / "quantum_kernel"
    / "results"
    / "effective_kernel_chronological_fill114_pairswap_lp.json"
)
OUTPUT_PATH = OUR_WORK / "quantum_kernel" / "results" / "gate1_sign_eval.json"

# Frozen thresholds (PREREGISTRATION.md §2.1 — MUST NOT change)
X_PCT: float = 80.0   # overall sign-agreement floor (%)
Y_PCT: float = 100.0  # price-wrong subset dual-right floor (%)


# ── Move-ID parsing ────────────────────────────────────────────────────────
_MOVE_ID_RE = re.compile(r"^m(\d+)_off(\d+)_on(\d+)$")


def _parse_move_id(move_id: str) -> tuple[int, int, int] | None:
    """Parse ``m{module}_off{off_hour}_on{on_hour}`` → (module, off_h, on_h)."""
    m = _MOVE_ID_RE.match(move_id)
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _move_from_ground_truth(record: dict[str, Any]) -> dict[str, Any]:
    """Build a move dict consumable by ``_contributions`` / ``score_move``.

    Uses the parsed ``move_id`` (module, off_hour, on_hour).  If the record
    carries explicit ``off`` / ``on`` keys those take priority.
    """
    mid = record["move_id"]
    move: dict[str, Any] = {"move_id": mid}

    # Prefer explicit off/on keys when present
    if "off" in record and "on" in record:
        move["off"] = record["off"]
        move["on"] = record["on"]
        return move
    if "off_slot" in record or "on_slot" in record:
        if "off_slot" in record:
            move["off"] = record["off_slot"]
        if "on_slot" in record:
            move["on"] = record["on_slot"]
        return move

    # Fall back to move_id parsing
    parsed = _parse_move_id(mid)
    if parsed is None:
        raise ValueError(f"cannot parse move_id {mid!r} into off/on hours")

    module, off_h, on_h = parsed
    move["off"] = (module, off_h)
    move["on"] = (module, on_h)
    return move


# ── Baseline DualField loading ─────────────────────────────────────────────
def _load_baseline_dualfield() -> DualField:
    """Load the chrono_114 baseline duals from the Task 8 artifact."""
    baseline = json.loads(BASELINE_PATH.read_text())

    # The T8 artifact has lp_sensitivity in the full _highs_diagnostics schema,
    # which extract_duals expects natively.
    lp_result = {
        "lp_sensitivity": baseline["lp_sensitivity"],
        "status": baseline.get("solver_status", baseline.get("status", "optimal")),
    }

    case = load_case(DATA_Q192)
    pi = case.pi

    return extract_duals(lp_result, pi)


# ── Per-move sensitivity wrapping (compact → full schema) ──────────────────
def _wrap_compact_sensitivity(sensitivity: dict[str, Any]) -> dict[str, Any]:
    """Convert Task-11 compact sensitivity to the ``_highs_diagnostics`` schema
    expected by ``extract_duals``."""
    return {
        "dimensions": sensitivity["dimensions"],
        "groups": {
            "eqlin": {
                "marginals": {
                    "values": sensitivity["eqlin_marginals"],
                }
            },
            "ineqlin": {
                "marginals": {
                    "values": sensitivity.get("ineqlin_marginals", []),
                }
            },
        },
        "available": True,
    }


# ── Core evaluation ────────────────────────────────────────────────────────
def _sign_label(val: int) -> str:
    """Map ±1 → 'positive'/'negative', 0 → 'zero'."""
    if val > 0:
        return "positive"
    if val < 0:
        return "negative"
    return "zero"


def evaluate_gate1() -> dict[str, Any]:
    """Run the full Gate-1 evaluation and return the result dict."""

    # ── 1. Load data ──────────────────────────────────────────────────────
    gt = json.loads(GROUND_TRUTH_PATH.read_text())
    records: list[dict[str, Any]] = gt["records"]

    print(f"Loaded {len(records)} ground-truth records")

    # Baseline DualField (chrono_114 reference — T8 artifact)
    baseline_dual = _load_baseline_dualfield()
    print(f"Baseline DualField: status={baseline_dual.status}, "
          f"zero_dual_hours={baseline_dual.zero_dual_hours}, "
          f"degenerate={baseline_dual.degenerate}")

    # Load the 12 chrono_114 moves for the secondary aggregate check
    chrono114_moves = load_selected_moves(str(CHRONO114_MOVES_PATH))
    print(f"chrono_114 selected moves: {len(chrono114_moves)}")

    # ── 2. Score every record against the baseline DualField ──────────────
    pi = load_case(DATA_Q192).pi

    table: list[dict[str, Any]] = []
    unusable: list[str] = []

    for rec in records:
        mid = rec["move_id"]

        # Build move consumable by score_move
        try:
            move = _move_from_ground_truth(rec)
        except (ValueError, KeyError) as e:
            unusable.append(mid)
            print(f"  SKIP {mid}: cannot build move — {e}")
            continue

        # Score against baseline DualField
        dual_score = score_move(move, baseline_dual)
        no_signal = _is_no_signal(move, baseline_dual)
        sign_dual = _sign(dual_score)

        # Ground-truth signs from the record
        sign_priceonly = int(rec["sign_priceonly"])
        sign_lp = int(rec["sign_LP_actual"])

        price_agree = (sign_priceonly == sign_lp)
        dual_agree = (sign_dual == sign_lp)

        table.append({
            "move_id": mid,
            "reference": rec.get("reference", "unknown"),
            "sign_priceonly": sign_priceonly,
            "sign_dual": sign_dual,
            "sign_LP_actual": sign_lp,
            "price_agree": bool(price_agree),
            "dual_agree": bool(dual_agree),
            "no_signal": bool(no_signal),
            "dual_score": float(dual_score),
            "delta_margin_gbp": rec.get("delta_margin_gbp"),
        })

        # ── Also extract per-move duals for stability comparison ──────────
        sens = rec.get("sensitivity")
        if sens and rec.get("solver_status") == "optimal":
            try:
                wrapped = _wrap_compact_sensitivity(sens)
                per_move_lp = {
                    "lp_sensitivity": wrapped,
                    "status": rec["solver_status"],
                }
                per_move_dual = extract_duals(per_move_lp, pi)
                per_move_score = score_move(move, per_move_dual)
                per_move_sign = _sign(per_move_score)
                table[-1]["per_move_dual_score"] = float(per_move_score)
                table[-1]["per_move_sign_dual"] = per_move_sign
            except Exception as e:
                table[-1]["per_move_error"] = str(e)

    print(f"Scored: {len(table)}, Unusable: {len(unusable)}")

    # ── 3. Build confusion table for PRIMARY rule ─────────────────────────
    # Denominator: no_signal=False AND sign_LP_actual is non-zero (exclude zero-Δ)
    scored = [
        r
        for r in table
        if not r.get("no_signal") and r["sign_LP_actual"] != 0
    ]
    no_signal_count = len(table) - len(scored)

    # Price-wrong subset: records where price_agree=False
    price_wrong = [r for r in scored if not r["price_agree"]]

    overall_agree = sum(1 for r in scored if r["dual_agree"])
    overall_rate = overall_agree / len(scored) if scored else 0.0

    pw_agree = sum(1 for r in price_wrong if r["dual_agree"])
    pw_rate = pw_agree / len(price_wrong) if price_wrong else 1.0

    # ── 4. Apply PRIMARY rule (FROZEN, both conditions required) ──────────
    cond_a = (overall_rate * 100.0) >= X_PCT  # overall ≥ 80%
    cond_b = (pw_rate * 100.0) >= Y_PCT       # price-wrong subset ≥ 100%
    verdict = "PASS" if (cond_a and cond_b) else "FAIL"

    metrics = {
        "primary_overall_agreement_pct": round(overall_rate * 100.0, 2),
        "primary_discriminating_agreement_pct": round(pw_rate * 100.0, 2),
        "scored_moves": len(scored),
        "no_signal_excluded": no_signal_count,
        "price_wrong_subset": len(price_wrong),
        "price_only_agreement_pct": round(
            sum(1 for r in scored if r["price_agree"]) / len(scored) * 100.0
            if scored else 0.0,
            2,
        ),
        "condition_a_passes": bool(cond_a),
        "condition_b_passes": bool(cond_b),
    }

    print(f"\nPRIMARY metrics:")
    print(f"  Scored moves:         {len(scored)}")
    print(f"  No-signal excluded:   {no_signal_count}")
    print(f"  Overall dual-agree:   {overall_rate:.1%} (need ≥ {X_PCT}%)  "
          f"{'✓' if cond_a else '✗'}")
    print(f"  Price-only agree:     "
          f"{sum(1 for r in scored if r['price_agree'])}/{len(scored)} "
          f"({metrics['price_only_agreement_pct']:.1f}%)")
    print(f"  Price-wrong subset:   {len(price_wrong)} moves")
    print(f"  Dual-right on PW:     {pw_rate:.1%} (need ≥ {Y_PCT}%)  "
          f"{'✓' if cond_b else '✗'}")
    print(f"  VERDICT:              {verdict}")

    # ── 5. SECONDARY: chrono_114 12-move bundle aggregate ─────────────────
    secondary_scores: list[float] = []
    for cmove in chrono114_moves:
        s = score_move(cmove, baseline_dual)
        secondary_scores.append(s)

    aggregate_dual = float(sum(secondary_scores))
    aggregate_negative = bool(aggregate_dual < 0.0)

    secondary = {
        "aggregate_dual_score": aggregate_dual,
        "aggregate_negative": aggregate_negative,
        "note": "diagnostic only; does not overturn PRIMARY",
        "num_moves": len(chrono114_moves),
        "per_move_scores": [round(float(s), 6) for s in secondary_scores],
    }

    print(f"\nSECONDARY (diagnostic):")
    print(f"  Aggregate dual score: £{aggregate_dual:.2f}")
    print(f"  Negative:             {aggregate_negative}")

    # ── 6. Assemble result ────────────────────────────────────────────────
    result = {
        "table": table,
        "thresholds": {
            "X_pct": X_PCT,
            "Y_pct": Y_PCT,
            "source": "PREREGISTRATION.md",
        },
        "metrics": metrics,
        "secondary": secondary,
        "verdict": verdict,
    }

    if verdict == "FAIL":
        result["negative_result_valid"] = True
        print("\n  ⚠ NEGATIVE RESULT — valid, publishable negative deliverable")

    return result


# ── Main ────────────────────────────────────────────────────────────────────
def main() -> None:
    result = evaluate_gate1()

    # Write output
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2, default=_json_default))
    print(f"\nOutput written to {OUTPUT_PATH}")

    # Exit code reflects verdict (for CI/pipeline use)
    if result["verdict"] == "FAIL":
        sys.exit(1)
    else:
        sys.exit(0)


def _json_default(obj: Any) -> Any:
    """Handle numpy types in JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


if __name__ == "__main__":
    main()
