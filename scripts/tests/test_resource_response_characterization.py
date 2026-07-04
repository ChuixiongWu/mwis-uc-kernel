"""Task 12 — Resource response LP validation characterization tests.

CHARACTERIZATION tests only — they document CURRENT behavior of the LP
validation artifact produced by ``resource_response_lp_validation_v0``.
These are NOT behavioral requirements; they serve as a regression baseline
for when the unified field changes the kernel.

See also: scripts/quantum_kernel/results/current_resource_response_characterization.json
          (Task 1 characterization output for cross-reference)

Usage:
    python -m unittest scripts.tests.test_resource_response_characterization -v
"""

import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE.parent / "quantum_kernel" / "results"
ARTIFACT_PATH = RESULTS_DIR / "resource_response_lp_validation.json"

# Target H2 production (all references target this)
TARGET_H2_KG = 4500.0


def _find_entry(data, reference, candidate):
    """Return the result dict matching *reference* and *candidate*, or None."""
    for entry in data["results"]:
        if entry["reference"] == reference and entry["candidate"] == candidate:
            return entry
    return None


class TestResourceResponseCharacterization(unittest.TestCase):
    """Read resource_response_lp_validation.json and characterize current LP outcomes."""

    @classmethod
    def setUpClass(cls):
        cls.skip_reason = None
        if not ARTIFACT_PATH.exists():
            cls.skip_reason = f"LP artifact not found: {ARTIFACT_PATH}"
            return
        cls.data = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))

    def setUp(self):
        if self.skip_reason:
            self.skipTest(self.skip_reason)

    # ------------------------------------------------------------------
    # Test 1: chrono_80 block_mwis is feasible
    # ------------------------------------------------------------------

    def test_chrono_80_block_mwis_is_feasible(self):
        """CHARACTERIZATION: chrono_80 block_mwis is the only feasible candidate."""
        entry = _find_entry(self.data, "chrono_80", "block_mwis")
        self.assertIsNotNone(entry, "chrono_80 block_mwis entry not found in artifact")
        self.assertEqual(
            entry["lp_status"], "optimal",
            "chrono_80 block_mwis should be optimal (current known feasible candidate)"
        )
        margin = entry["lp_summary"]["dispatch_gross_margin_gbp"]
        self.assertGreater(margin, 0, "block_mwis margin should be positive")
        self.assertAlmostEqual(
            margin, 4643.21, delta=1.0,
            msg="block_mwis margin ~4643 GBP (current known value)"
        )

    # ------------------------------------------------------------------
    # Test 2: cheapest_80 block_top is feasible
    # ------------------------------------------------------------------

    def test_cheapest_80_block_top_is_feasible(self):
        """CHARACTERIZATION: cheapest_80 block_top is the only feasible candidate."""
        entry = _find_entry(self.data, "cheapest_80", "block_top")
        self.assertIsNotNone(entry, "cheapest_80 block_top entry not found in artifact")
        self.assertEqual(
            entry["lp_status"], "optimal",
            "cheapest_80 block_top should be optimal (current known feasible candidate)"
        )
        margin = entry["lp_summary"]["dispatch_gross_margin_gbp"]
        self.assertGreater(margin, 0, "block_top margin should be positive")
        self.assertAlmostEqual(
            margin, 7306.51, delta=1.0,
            msg="block_top margin ~7306.51 GBP (current known value)"
        )

    # ------------------------------------------------------------------
    # Test 3: chrono_114 reference has best margin among tested candidates
    # ------------------------------------------------------------------

    def test_chrono_114_reference_has_highest_margin(self):
        """CHARACTERIZATION: chrono_114 reference margin exceeds all candidate variants."""
        candidates = [
            "reference", "price_top", "response_top", "block_top",
            "response_mwis", "block_mwis",
        ]
        margins = {}
        for cand in candidates:
            entry = _find_entry(self.data, "chrono_114", cand)
            self.assertIsNotNone(entry, f"chrono_114 {cand} entry not found")
            margins[cand] = entry["lp_summary"]["dispatch_gross_margin_gbp"]

        ref_margin = margins["reference"]
        for cand, margin in margins.items():
            if cand == "reference":
                continue
            self.assertGreaterEqual(
                ref_margin, margin,
                f"chrono_114 reference margin ({ref_margin:.2f}) should be >= "
                f"{cand} margin ({margin:.2f}) — reference is the current best"
            )

    def test_chrono_114_block_top_second_best(self):
        """CHARACTERIZATION: block_top is the second-best chrono_114 candidate (current ordering)."""
        ref_entry = _find_entry(self.data, "chrono_114", "reference")
        block_top = _find_entry(self.data, "chrono_114", "block_top")
        price_top = _find_entry(self.data, "chrono_114", "price_top")

        ref_margin = ref_entry["lp_summary"]["dispatch_gross_margin_gbp"]
        block_margin = block_top["lp_summary"]["dispatch_gross_margin_gbp"]
        price_margin = price_top["lp_summary"]["dispatch_gross_margin_gbp"]

        # block_top beats single-move alternatives but loses to reference
        self.assertLess(block_margin, ref_margin,
                        "block_top margin should be below reference")
        self.assertGreater(block_margin, price_margin,
                           "block_top margin should exceed price_top margin")
        # Known approximate values for regression baseline
        self.assertAlmostEqual(ref_margin, 10197.90, delta=1.0)
        self.assertAlmostEqual(block_margin, 10127.10, delta=1.0)
        self.assertAlmostEqual(price_margin, 9895.15, delta=1.0)

    # ------------------------------------------------------------------
    # Test 4: MWIS over-selection damage is visible
    # ------------------------------------------------------------------

    def test_chrono_114_mwis_margin_damage_exceeds_10_pct(self):
        """CHARACTERIZATION: MWIS margin is significantly below reference (>10% damage)."""
        mwis_entry = _find_entry(self.data, "chrono_114", "response_mwis")
        ref_entry = _find_entry(self.data, "chrono_114", "reference")
        mwis_margin = mwis_entry["lp_summary"]["dispatch_gross_margin_gbp"]
        ref_margin = ref_entry["lp_summary"]["dispatch_gross_margin_gbp"]

        self.assertLess(
            mwis_margin, ref_margin,
            "MWIS margin should be below reference (over-selection damages margin)"
        )
        damage_pct = (ref_margin - mwis_margin) / ref_margin * 100
        self.assertGreater(
            damage_pct, 10.0,
            f"MWIS margin damage ({damage_pct:.1f}%) should exceed 10% "
            f"(current state: ~18.8%)"
        )

    def test_chrono_114_mwis_candidates_overproduce_h2(self):
        """CHARACTERIZATION: MWIS candidates produce >4500 kg H2 (over-selection effect)."""
        for cand_name in ("response_mwis", "block_mwis"):
            entry = _find_entry(self.data, "chrono_114", cand_name)
            h2 = entry["lp_summary"]["h2_produced_kg_expected"]
            self.assertGreater(
                h2, TARGET_H2_KG,
                f"chrono_114 {cand_name} produces {h2:.2f} kg H2 — "
                f"should exceed {TARGET_H2_KG} kg target (current known overproduction)"
            )
            over_pct = (h2 - TARGET_H2_KG) / TARGET_H2_KG * 100
            self.assertGreater(
                over_pct, 1.0,
                f"H2 overproduction ({over_pct:.2f}%) should exceed 1% "
                f"(current state: {cand_name})"
            )

    # ------------------------------------------------------------------
    # Structural checks (artifact integrity)
    # ------------------------------------------------------------------

    def test_n_candidates_matches_results_length(self):
        """CHARACTERIZATION: n_candidates field matches results list length."""
        self.assertEqual(
            self.data["n_candidates"], 17,
            "expected 17 candidate entries (current known count)"
        )
        self.assertEqual(
            len(self.data["results"]), 17,
            "results list length should match n_candidates"
        )

    def test_chrono_80_candidate_set(self):
        """CHARACTERIZATION: chrono_80 has exactly 6 candidates (current known set)."""
        candidates = {
            e["candidate"] for e in self.data["results"]
            if e["reference"] == "chrono_80"
        }
        expected = {"reference", "price_top", "response_top", "block_top",
                    "response_mwis", "block_mwis"}
        self.assertEqual(
            candidates, expected,
            f"chrono_80 candidates mismatch. Got: {candidates}"
        )

    def test_cheapest_80_candidate_set_no_price_top(self):
        """CHARACTERIZATION: cheapest_80 lacks price_top (constrained price space)."""
        candidates = {
            e["candidate"] for e in self.data["results"]
            if e["reference"] == "cheapest_80"
        }
        expected = {"reference", "response_top", "block_top",
                    "response_mwis", "block_mwis"}
        self.assertEqual(
            candidates, expected,
            f"cheapest_80 candidates mismatch (price_top should be absent). Got: {candidates}"
        )

    def test_all_entries_have_required_fields(self):
        """CHARACTERIZATION: every result entry has reference/candidate/lp_status/lp_summary/wall_time_s."""
        for entry in self.data["results"]:
            with self.subTest(entry=f"{entry['reference']}/{entry['candidate']}"):
                self.assertIn("reference", entry)
                self.assertIn("candidate", entry)
                self.assertIn("lp_status", entry)
                self.assertIn("lp_summary", entry)
                self.assertIn("status", entry["lp_summary"])
                self.assertIn("wall_time_s", entry)
                self.assertIsInstance(entry["wall_time_s"], (int, float))

    def test_feasible_entries_have_margin_and_h2(self):
        """CHARACTERIZATION: feasible (optimal) entries have dispatch_gross_margin_gbp and h2."""
        for entry in self.data["results"]:
            if entry["lp_status"] != "optimal":
                continue
            with self.subTest(entry=f"{entry['reference']}/{entry['candidate']}"):
                summary = entry["lp_summary"]
                self.assertIn("dispatch_gross_margin_gbp", summary)
                self.assertIn("h2_produced_kg_expected", summary)
                self.assertIn("h2_sold_total_kg_expected", summary)
                self.assertGreater(summary["dispatch_gross_margin_gbp"], 0)


if __name__ == "__main__":
    unittest.main()
