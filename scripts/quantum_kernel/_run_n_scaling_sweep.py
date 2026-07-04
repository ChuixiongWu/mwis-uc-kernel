#!/usr/bin/env python3
"""N-scaling exploration sweep: submit N=75/100/125/144 (single day, same
narrow_zero_cross schedule as the 15-day rolling campaign) to real Aquila
hardware, one shot each at 200 shots.

This is the post-2row-fix rerun of the original N=56/60/64/70/80/90 sweep
(now in bak/n_scaling_hw_2026-07-03/, invalid: it ran on the pre-fix
derive_king_layout() that never actually compressed x per row, so every
N>=70 was rejected on FOV grounds that no longer apply). N=50 on this same
day (2026-04-09) is already covered by the 15-day rolling campaign and is
reused as the anchor point rather than resubmitted. 144 = N_EL(6) x
T_HOURS(24) is the hard ceiling for the current single-cell move
vocabulary on a 24h reference (see MAX_ATOMS provenance comment in
ahs_king_layout.py); N=150+ is not reachable without changing the
reference's module/hour shape, which is out of scope for this sweep.

Uses the SAME AHS_PARAMS as the rolling campaign so results are directly
comparable to the paper's main N=50 results (unlike the archived
Schedule-A data in bak/king_graph/, see that directory's README).

Uses solve_ahs_mwis(use_hardware=True) directly, which as of 2026-07-03
includes: device-availability preflight (returns "device_unavailable"
instead of a blind 30-min poll if Aquila has no execution window open or
opening soon), the corrected 4-phase post-processing, and real AWS
failureReason capture on hardware_failed.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.quantum_kernel.effective_kernel import load_prices_for_day, build_reference_sample
from scripts.geometric_kernel.geometric_moves import build_geometric_move_graph
from scripts.quantum_kernel.ahs_mwis_solver import solve_ahs_mwis, _extract_moves_from_graph
from scripts.quantum_kernel.ahs_king_layout import derive_king_layout

# ── Config ──────────────────────────────────────────────────────────────────
DAY = "2026-04-09"  # same reference day as T6 (N=40), T8 (N=50) smoke/gate tests,
# and the first day of the 15-day rolling campaign (N=50 already on file there)
N_VALUES = [75, 100, 125, 144]
N_SHOTS = 200
TARGET_ON_HOURS = 114

# Same schedule as the 15-day rolling campaign (narrow_zero_cross) -- DO NOT
# change without also noting the schedule change, to avoid the exact
# schedule-mixing confusion documented in bak/king_graph/ahs_mwis_results/results/README_scaling_curve.md
AHS_PARAMS = {
    "omega_max": 8e6,
    "det_start": -3e7,
    "det_end": 3e7,
    "delta_local_peak": -1.25e8,
    "T": 4e-6,
    "plateau": True,
}

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "n_scaling_hw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def submit_n(n: int, prices: list[float], reference: dict[str, int]) -> dict:
    print(f"\n{'='*60}")
    print(f"  N = {n}")
    print(f"{'='*60}")

    graph = build_geometric_move_graph(reference=reference, prices=prices, top_k=n)
    print(f"  Graph: {len(graph.nodes)} nodes, {len(graph.edges)} edges", flush=True)

    # Independent local geometry recompute (same inputs solve_ahs_mwis uses
    # internally) purely for diagnostics -- lets us correlate x_max/y_max/
    # broken_edges with hardware accept/reject without touching the
    # already-committed ahs_mwis_solver.py, which only forwards a subset of
    # derive_king_layout()'s fields on the hardware_failed path.
    moves, *_ = _extract_moves_from_graph(graph)
    local_layout = derive_king_layout(moves)
    print(
        f"  Geometry: x_max={local_layout['x_max']}, y_max={local_layout['y_max']}, "
        f"min_spacing={local_layout['min_spacing']}, broken_edges={local_layout['broken_edge_count']}, "
        f"fov_ok={local_layout['fov_ok']}, atom_count_ok={local_layout['atom_count_ok']}"
    )

    # solve_ahs_mwis() only converts AWS *task-state* failures (post-submission)
    # into a status dict -- a rejection at device.run()/CreateQuantumTask time
    # (e.g. AWS SDK's AtomArrangementValidator on x-separation) raises instead
    # of returning, so it must be caught here to keep the sweep going and to
    # still persist the (free, no task ever created) geometry finding.
    try:
        result = solve_ahs_mwis(
            graph,
            use_hardware=True,
            n_shots=N_SHOTS,
            **AHS_PARAMS,
        )
    except Exception as exc:
        status = "sdk_validation_rejected"
        print(f"  Status: {status}", flush=True)
        print(f"  SDK REJECTED (no task created, no cost): {exc}")
        result = {"status": status, "message": str(exc), "ahs_arn": None}
        save_result(n, graph, local_layout, status, result)
        return result

    status = result.get("status", "unknown")
    print(f"  Status: {status}", flush=True)

    if status == "device_unavailable":
        avail = result.get("device_availability", {})
        print(f"  DEVICE UNAVAILABLE: {result.get('message', '')}")
        print(f"  Details: {avail}")
        save_result(n, graph, local_layout, status, result)
        return result

    if status == "hardware_blocked":
        print(f"  BLOCKED: {result.get('message', '')}")
        save_result(n, graph, local_layout, status, result)
        return result

    if status in ("error", "hardware_failed"):
        print(f"  {status.upper()}: {result.get('message', '')}")
        if result.get("aws_failure_reason"):
            print(f"  AWS failure reason: {result['aws_failure_reason']}")
        save_result(n, graph, local_layout, status, result)
        return result

    arn = result.get("ahs_arn", "unknown")
    print(f"  ARN: {arn}")
    print(f"  n_selected={result.get('n_selected')}, objective={result.get('objective')}")
    print(f"  valid_shots={result.get('n_valid_shots')}, atom_loss={result.get('n_atom_loss')}")
    save_result(n, graph, local_layout, status, result)

    return result


def save_result(n: int, graph, local_layout: dict, status: str, result: dict) -> None:
    """Persist one N's outcome to disk regardless of terminal status.

    A hardware_failed/error result is just as valuable as a completed one for
    this sweep's purpose (correlating geometry with hardware accept/reject),
    so unlike a plain success-only log this always writes a file.
    """
    out_path = OUTPUT_DIR / f"n{n}.json"
    serializable = {
        "n_atoms_requested": n,
        "n_atoms_actual": len(graph.nodes),
        "date": DAY,
        "arn": result.get("ahs_arn", result.get("arn")),
        "n_shots": N_SHOTS,
        "status": status,
        "aws_failure_reason": result.get("aws_failure_reason"),
        "n_valid_shots": result.get("n_valid_shots"),
        "n_atom_loss": result.get("n_atom_loss"),
        "valid_rate": (
            (result.get("n_valid_shots", 0) / N_SHOTS)
            if N_SHOTS and result.get("n_valid_shots") is not None
            else None
        ),
        "objective": result.get("objective"),
        "n_selected": result.get("n_selected"),
        "ahs_layout": result.get("ahs_layout"),
        "local_layout_diagnostic": {
            "x_max": local_layout.get("x_max"),
            "y_max": local_layout.get("y_max"),
            "min_spacing": local_layout.get("min_spacing"),
            "broken_edge_count": local_layout.get("broken_edge_count"),
            "fov_ok": local_layout.get("fov_ok"),
            "atom_count_ok": local_layout.get("atom_count_ok"),
            "all_ok": local_layout.get("all_ok"),
        },
        "ahs_params": AHS_PARAMS,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(out_path, "w") as f:
        json.dump(serializable, f, indent=2, default=str)
    print(f"  Saved: {out_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--n-values",
        type=str,
        default=None,
        help="Comma-separated subset of N values to (re)submit, e.g. '70,80,90'. "
        "Defaults to the full N_VALUES list. Use this to avoid re-submitting "
        "(and re-billing) N values already resolved in a prior run.",
    )
    args = parser.parse_args()
    n_values = [int(x) for x in args.n_values.split(",")] if args.n_values else N_VALUES

    started = time.time()
    prices = load_prices_for_day(DAY)
    reference = build_reference_sample("chronological_fill", prices, target_on_hours=TARGET_ON_HOURS)

    results = {}
    for i, n in enumerate(n_values):
        print(f"\n[{i+1}/{len(n_values)}] N={n}")
        try:
            results[n] = submit_n(n, prices, reference)
        except Exception as e:
            print(f"  EXCEPTION: {e}")
            results[n] = {"status": "exception", "message": str(e)}

        # If device is unavailable, no point burning time on the remaining
        # N values in this run -- they'll hit the same wall.
        if results[n].get("status") == "device_unavailable":
            print(f"\n  Device unavailable -- stopping sweep early (no cost incurred).")
            break

    print(f"\n{'='*60}\n  SWEEP SUMMARY\n{'='*60}")
    for n in n_values:
        r = results.get(n, {"status": "not attempted"})
        print(f"  N={n}: status={r.get('status')}, arn={r.get('ahs_arn', r.get('arn', 'N/A'))}")
    print(f"\n  Total time: {time.time()-started:.0f}s")

    return results


if __name__ == "__main__":
    main()
