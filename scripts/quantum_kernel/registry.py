"""
Canonical registry of representative days and baseline policies for
MWIS-quantum-kernel experiments on the GreenHydrogen UC problem.

Usage
-----
    from scripts.quantum_kernel.registry import REPRESENTATIVE_DAYS, BASELINES

    # Iterate over representative days
    for key, info in REPRESENTATIVE_DAYS.items():
        day_str = info["date"]            # e.g. "2026-04-05"
        mean_price = info["mean_price"]   # e.g. 9.69

    # Look up a baseline by name
    bl = {b["name"]: b for b in BASELINES}
    print(bl["all_on_periphery"]["description"])

    # Export to JSON (used by downstream harness / evidence collection)
    export_registry("path/to/output.json")
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Representative days  (derived from select_representative_days() in
# scripts/mwis/graph_build.py — see task-3 notes)
# ---------------------------------------------------------------------------

REPRESENTATIVE_DAYS: dict[str, dict[str, Any]] = {
    "low": {
        "date": "2026-04-05",
        "mean_price": 9.69,
        "profile": "low",
        "label": "Very low prices (≈10 GBP/MWh) — all hours profitable; tests the binding contract constraint.",
    },
    "mid": {
        "date": "2026-04-09",
        "mean_price": 88.75,
        "profile": "mid",
        "label": "Median prices (≈89 GBP/MWh near breakeven) — mixed-sign margins; the canonical mid-price artifact.",
    },
    "high": {
        "date": "2026-04-01",
        "mean_price": 114.47,
        "profile": "high",
        "label": "High prices (≈114 GBP/MWh) — many loss-making hours; tests whether the kernel avoids expensive operation.",
    },
}

# ---------------------------------------------------------------------------
# Baseline policies
# ---------------------------------------------------------------------------

BASELINES: list[dict[str, Any]] = [
    {
        "name": "all_on_periphery",
        "short": "ALL-ON periphery",
        "description": (
            "Preserve the quantum-selected kernel nodes; set all remaining"
            " electrolyzer module-hours outside the kernel to ON, then repair"
            " via LP.  An optimistic upper bound on kernel quality."
        ),
        "category": "control",
        "tags": ["control", "optimistic", "crude_fill"],
    },
    {
        "name": "kernel_only",
        "short": "KERNEL-only",
        "description": (
            "Feed only the selected kernel nodes into the LP, leaving all other"
            " module-hours OFF.  Tests whether the kernel alone can produce a"
            " feasible 24h schedule."
        ),
        "category": "control",
        "tags": ["control", "pessimistic", "starvation"],
    },
    {
        "name": "price_selector",
        "short": "PRICE selector",
        "description": (
            "Window selected by the price-breakeven heuristic in"
            " prototype.select_price_window().  The current default quantum-kernel"
            " selector."
        ),
        "category": "selector",
        "tags": ["selector", "price", "breakeven"],
    },
    {
        "name": "lp_fractional_selector",
        "short": "LP-fractional selector",
        "description": (
            "Window selected by the LP-fractional-relaxation heuristic in"
            " prototype.select_lp_fractional_window().  An A-style ambiguity-aware"
            " selector."
        ),
        "category": "selector",
        "tags": ["selector", "lp", "fractional", "ambiguous"],
    },
    {
        "name": "random_kernel",
        "short": "RANDOM kernel",
        "description": (
            "A randomly selected window of the same width as the quantum kernel."
            "  Negative control: establishes the expected value of a random"
            " selection and quantifies the selector's lift over chance."
        ),
        "category": "control",
        "tags": ["control", "negative", "random"],
    },
    {
        "name": "exact_mwis_mock",
        "short": "EXACT MWIS mock",
        "description": (
            "Solve the King MWIS kernel exactly (brute-force / branch-and-bound)"
            " as a stand-in for an ideal quantum sampler.  Used to isolate kernel"
            " quality from hardware noise."
        ),
        "category": "mock_quantum",
        "tags": ["mock", "exact", "ideal_quantum"],
    },
]

# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------

BASELINE_BY_NAME: dict[str, dict[str, Any]] = {b["name"]: b for b in BASELINES}


def lookup_baseline(name: str) -> dict[str, Any]:
    """Return the baseline dict for *name*, raising KeyError if absent."""
    if name not in BASELINE_BY_NAME:
        raise KeyError(
            f"Unknown baseline {name!r}.  Known: {sorted(BASELINE_BY_NAME)}"
        )
    return BASELINE_BY_NAME[name]


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_registry(path: str | Path) -> dict[str, Any]:
    """Write the full registry as JSON to *path* and return the dict."""
    payload: dict[str, Any] = {
        "representative_days": {
            key: {
                "date": info["date"],
                "mean_price": info["mean_price"],
                "profile": info["profile"],
                "label": info["label"],
            }
            for key, info in REPRESENTATIVE_DAYS.items()
        },
        "baselines": [
            {
                "name": bl["name"],
                "short": bl["short"],
                "description": bl["description"],
                "category": bl["category"],
                "tags": bl["tags"],
            }
            for bl in BASELINES
        ],
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: export registry to a JSON file or stdout."""
    if argv is None:
        argv = sys.argv[1:]

    if len(argv) >= 1:
        path = argv[0]
        payload = export_registry(path)
        print(f"Registry written to {path}")
        print(json.dumps(payload, indent=2))
    else:
        # Print summary to stdout
        print("=== Representative Days ===")
        for key, info in REPRESENTATIVE_DAYS.items():
            print(f"  {key:6s}: {info['date']}  (mean {info['mean_price']:.2f})")
        print()
        print("=== Baselines ===")
        for bl in BASELINES:
            print(f"  {bl['name']:26s}  [{bl['category']:14s}]  {bl['short']}")
        print()
        n_days = len(REPRESENTATIVE_DAYS)
        n_bl = len(BASELINES)
        print(f"Summary: {n_days} representative days, {n_bl} baselines")
        print("Pass an output path to write JSON.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
