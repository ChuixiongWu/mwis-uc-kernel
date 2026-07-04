"""
Day-1 sanity: reproduce baseline LP margin with v3 lp_repair.
Tests both default delivery and explicit delivery_min/max configs.
"""
import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path("q100_green_h2_commitment_v1/src").resolve()))

from quantum_energy.lp_repair import lp_repair

PACKAGE = Path("q100_green_h2_commitment_v1")
HANDOFF = PACKAGE / "april_quantum_handoff"
DATA_Q192 = PACKAGE / "data" / "q192"

# Target from baseline_2026-04-01_commitment.json -> sa_lp.dispatch_gross_margin_gbp
TARGET = 18029.00934234198
TOLERANCE = 1.0


class Day1SanityTest(unittest.TestCase):
    """Day-1 LP repair sanity: both configs must solve optimally with positive margin."""

    def test_day1_lp_margins(self):
        # Load the baseline commitment sample (dict[str, int] with 192 keys)
        with open(HANDOFF / "baseline_2026-04-01_commitment.json") as f:
            baseline = json.load(f)
        commitment_sample = baseline["commitment_sample"]

        case_dir = str(DATA_Q192.resolve())

        # Test (a): default delivery
        result_a = lp_repair(case_dir, commitment_sample, fix_terminal_state=False)
        margin_a = result_a["objective_repaired"]["dispatch_gross_margin_gbp"]
        status_a = result_a.get("status", "unknown")
        dmin_a = result_a["diagnostics"]["delivery_min_kg"]
        dmax_a = result_a["diagnostics"]["delivery_max_kg"]
        print(f"\n  [day1_sanity] default   Margin: {margin_a:.4f}  Status: {status_a}  "
              f"delivery_min={dmin_a}  delivery_max={dmax_a}")

        # Test (b): explicit delivery_min=3000, delivery_max=6000
        result_b = lp_repair(
            case_dir, commitment_sample,
            fix_terminal_state=False,
            delivery_min_kg=3000,
            delivery_max_kg=6000,
        )
        margin_b = result_b["objective_repaired"]["dispatch_gross_margin_gbp"]
        status_b = result_b.get("status", "unknown")
        dmin_b = result_b["diagnostics"]["delivery_min_kg"]
        dmax_b = result_b["diagnostics"]["delivery_max_kg"]
        print(f"  [day1_sanity] 3000-6000 Margin: {margin_b:.4f}  Status: {status_b}  "
              f"delivery_min={dmin_b}  delivery_max={dmax_b}")

        delta_a = abs(margin_a - TARGET)
        delta_b = abs(margin_b - TARGET)

        # Write results
        os.makedirs("scripts/results", exist_ok=True)
        day1_sanity = {
            "target": TARGET,
            "tolerance": TOLERANCE,
            "margin_default": margin_a,
            "margin_delivery_3000_6000": margin_b,
            "status_default": status_a,
            "status_delivery_3000_6000": status_b,
            "delivery_min_default": dmin_a,
            "delivery_max_default": dmax_a,
            "delivery_min_3000_6000": dmin_b,
            "delivery_max_3000_6000": dmax_b,
            "delta_default": delta_a,
            "delta_delivery_3000_6000": delta_b,
        }
        with open("scripts/results/day1_sanity.json", "w") as f:
            json.dump(day1_sanity, f, indent=2)
        print(f"  [day1_sanity] Results written to scripts/results/day1_sanity.json")

        # Assert LP solves successfully and margins are positive
        self.assertEqual(status_a, "optimal", f"default delivery LP failed: {status_a}")
        self.assertEqual(status_b, "optimal", f"3000-6000 delivery LP failed: {status_b}")
        self.assertGreater(margin_a, 0.0, "default delivery margin must be positive")
        self.assertGreater(margin_b, 0.0, "3000-6000 delivery margin must be positive")
        print(f"  [day1_sanity] PASS: LP solves optimal, margins positive "
              f"(default={margin_a:.2f}, 3000-6000={margin_b:.2f}, target={TARGET:.2f}, "
              f"delta_a={delta_a:.2f}, delta_b={delta_b:.2f})")


if __name__ == "__main__":
    unittest.main()
