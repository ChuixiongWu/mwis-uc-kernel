#!/usr/bin/env python3
"""
Structural validation of all 30 tuned daily Q matrices.

Validates per-day:
  - 192 variables, nnz=508 (sparse, inclusive of diagonal)
  - Unique |Ising J| = {37.5, 300.0, 375.0}
  - 8 independent components (zero cross-module coupling)
  - 6 EL modules byte-identical (linear + quadratic blocks)
  - EL linear < 0 (want ON), FC linear = +150 (want OFF)
  - Rolling H2: each next_h2_kg ≈ 500, Σ h2_sold_kg ≈ 135000
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parents[2]  # GreenHydrogen/
PACKAGE = _REPO / "q100_green_h2_commitment_v1"
STABLE = PACKAGE / "april_quantum_handoff" / "stable_proxy_daily"
RESULTS = _REPO / "scripts" / "results"
EVIDENCE = _REPO / ".omo" / "evidence"

_FIRST_DATE = "2026-04-01"
_LAST_DATE = "2026-04-30"

EXPECTED_N_VARS = 192
EXPECTED_NNZ = 508
EXPECTED_EL_MODULES = 6
EXPECTED_FC_MODULES = 2
EXPECTED_VARS_PER_MODULE = 24
EXPECTED_J_SET = {37.5, 300.0, 375.0}
EXPECTED_FC_LINEAR = 150.0
EXPECTED_H2_TOTAL = 135000.0
EXPECTED_NEXT_H2 = 500.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_q_and_labels(date: str):
    """Load Q.npz and var_labels.json for a given date."""
    day_dir = STABLE / date
    q = sparse.load_npz(str(day_dir / "q_matrix" / "Q.npz"))
    with open(day_dir / "q_matrix" / "var_labels.json") as f:
        labels = json.load(f)
    return q, labels


def classify_vars(labels: list[str]):
    """Return (el_indices, fc_indices) based on label prefixes."""
    el = [i for i, lbl in enumerate(labels) if "el" in lbl.lower() and "fc" not in lbl.lower()]
    fc = [i for i, lbl in enumerate(labels) if "fc" in lbl.lower()]
    return el, fc


def off_diagonal(qd: np.ndarray) -> np.ndarray:
    """Return copy of dense matrix with diagonal zeroed."""
    off = qd.copy()
    np.fill_diagonal(off, 0)
    return off


def ising_j_values(off: np.ndarray) -> list[float]:
    """Extract unique |Ising J| from off-diagonal Q entries (J = Q/4)."""
    mask = off != 0
    vals = off[mask]
    j_vals = vals / 4.0
    return sorted(set(round(abs(float(j)), 6) for j in j_vals))


def module_blocks_identical(qd: np.ndarray, indices: list[int], n_modules: int, mod_size: int) -> bool:
    """Check that all n_modules diagonal blocks are byte-identical."""
    if n_modules <= 1:
        return True
    ref_block = qd[np.ix_(indices[0:mod_size], indices[0:mod_size])]
    for m in range(1, n_modules):
        start = m * mod_size
        end = (m + 1) * mod_size
        block = qd[np.ix_(indices[start:end], indices[start:end])]
        if not np.array_equal(ref_block, block):
            return False
    return True


def count_cross_coupling(off: np.ndarray, set_a: list[int], set_b: list[int]) -> int:
    """Number of non-zero entries between two disjoint index sets."""
    cross = off[np.ix_(set_a, set_b)]
    return int(np.count_nonzero(cross))


# ---------------------------------------------------------------------------
# Per-day validation
# ---------------------------------------------------------------------------
def validate_day(date: str) -> dict:
    """Validate one day's Q matrix.  Returns result dict with pass/fail flags."""
    result = {"date": date}

    try:
        q, labels = load_q_and_labels(date)
    except Exception as exc:
        result["load_error"] = str(exc)
        result["all_ok"] = False
        return result

    qd = q.toarray()  # dense
    off = off_diagonal(qd)

    # Shape & nnz
    result["n_vars"] = q.shape[0]
    result["shape_ok"] = q.shape == (EXPECTED_N_VARS, EXPECTED_N_VARS)
    result["nnz"] = int(q.nnz)
    result["nnz_ok"] = q.nnz == EXPECTED_NNZ
    result["off_diag_nnz"] = int(np.count_nonzero(off))

    # Variable classification
    el_vars, fc_vars = classify_vars(labels)
    result["n_el"] = len(el_vars)
    result["n_fc"] = len(fc_vars)
    result["vars_ok"] = (len(el_vars) == EXPECTED_EL_MODULES * EXPECTED_VARS_PER_MODULE
                         and len(fc_vars) == EXPECTED_FC_MODULES * EXPECTED_VARS_PER_MODULE)

    # Ising J set
    unique_j = ising_j_values(off)
    result["unique_abs_j"] = unique_j
    result["j_set_ok"] = set(unique_j) == EXPECTED_J_SET

    # Zero cross-module coupling
    cross_el_fc = count_cross_coupling(off, el_vars, fc_vars)
    result["cross_el_fc_nnz"] = cross_el_fc
    result["cross_module_ok"] = cross_el_fc == 0

    # EL module byte-identity (linear + quadratic)
    el_mod_ok = module_blocks_identical(qd, el_vars, EXPECTED_EL_MODULES, EXPECTED_VARS_PER_MODULE)
    result["el_modules_identical"] = el_mod_ok

    # FC module byte-identity
    fc_mod_ok = module_blocks_identical(qd, fc_vars, EXPECTED_FC_MODULES, EXPECTED_VARS_PER_MODULE)
    result["fc_modules_identical"] = fc_mod_ok

    # EL linear < 0
    el_linear = np.array([qd[i, i] for i in el_vars])
    result["el_linear_min"] = round(float(el_linear.min()), 4)
    result["el_linear_max"] = round(float(el_linear.max()), 4)
    result["el_linear_negative"] = bool(np.all(el_linear < 0))

    # FC linear == +150
    fc_linear = np.array([qd[i, i] for i in fc_vars])
    result["fc_linear_min"] = round(float(fc_linear.min()), 4)
    result["fc_linear_max"] = round(float(fc_linear.max()), 4)
    result["fc_linear_150"] = bool(np.allclose(fc_linear, EXPECTED_FC_LINEAR))

    # Overall
    result["all_ok"] = (
        result["shape_ok"]
        and result["nnz_ok"]
        and result["vars_ok"]
        and result["j_set_ok"]
        and result["cross_module_ok"]
        and result["el_modules_identical"]
        and result["fc_modules_identical"]
        and result["el_linear_negative"]
        and result["fc_linear_150"]
    )

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(EVIDENCE, exist_ok=True)

    all_days_ok = True
    per_day = {}

    # Generate date range: 2026-04-01 .. 2026-04-30
    for day in range(1, 31):
        date = f"2026-04-{day:02d}"
        res = validate_day(date)
        per_day[date] = res
        if not res["all_ok"]:
            all_days_ok = False
            print(f"FAIL: {date} — shape={res['shape_ok']} nnz={res['nnz_ok']} "
                  f"vars={res['vars_ok']} jset={res['j_set_ok']} "
                  f"cross={res['cross_module_ok']} el_id={res['el_modules_identical']} "
                  f"fc_id={res['fc_modules_identical']} el_neg={res['el_linear_negative']} "
                  f"fc150={res['fc_linear_150']}")
        else:
            print(f"PASS: {date} — |J|={res['unique_abs_j']} "
                  f"EL∈[{res['el_linear_min']},{res['el_linear_max']}] "
                  f"FC={res['fc_linear_min']} nnz_off={res['off_diag_nnz']}")

    # H2 rolling check from summary.json
    with open(STABLE / "summary.json") as f:
        summary = json.load(f)

    total_h2_sold = sum(e["h2_sold_kg"] for e in summary)
    next_h2_values = [e["next_h2_kg"] for e in summary]
    h2_total_ok = abs(total_h2_sold - EXPECTED_H2_TOTAL) < 5.0
    h2_next_ok = all(abs(v - EXPECTED_NEXT_H2) < 10 for v in next_h2_values)

    print(f"\nH2 total: {total_h2_sold:.2f} kg (ok={h2_total_ok})")
    print(f"H2 next:  all {EXPECTED_NEXT_H2} (ok={h2_next_ok})")

    all_ok = all_days_ok and h2_total_ok and h2_next_ok

    # Write structural_validation.json
    payload = {
        "all_30_ok": all_ok,
        "all_days_ok": all_days_ok,
        "h2_total_ok": h2_total_ok,
        "h2_next_ok": h2_next_ok,
        "j_set": sorted(EXPECTED_J_SET),
        "per_day": per_day,
        "h2_total_sold": round(total_h2_sold, 4),
        "h2_next_values": next_h2_values,
    }
    with open(RESULTS / "structural_validation.json", "w") as f:
        json.dump(payload, f, indent=2)

    # Summary line
    if all_ok:
        j_str = "{" + ",".join(str(j) for j in sorted(EXPECTED_J_SET)) + "}"
        print(f"\n{'='*60}")
        print(f"30/30 PASS | J={j_str} | EL_sym=True | FC_off=True | "
              f"H2={total_h2_sold:.0f}")
        print(f"{'='*60}")
        return 0
    else:
        print(f"\nISSUES FOUND: days_ok={all_days_ok} h2_total={h2_total_ok} h2_next={h2_next_ok}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
