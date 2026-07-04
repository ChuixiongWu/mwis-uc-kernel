#!/usr/bin/env python3
"""
Test budget reconciliation invariants.

Ensures the authoritative budget file is internally consistent and
that ahs_adapter constants match.
"""

import json
import os
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
BUDGET_FILE = _REPO / "scripts" / "geometric_kernel" / "budget_authoritative.json"
ADAPTER_FILE = _REPO / "scripts" / "quantum_kernel" / "ahs_adapter.py"


class TestBudgetReconciliation(unittest.TestCase):
    """Validate budget_authoritative.json invariants."""

    @classmethod
    def setUpClass(cls):
        with open(BUDGET_FILE) as f:
            cls.budget = json.load(f)

    def test_cap_is_300(self):
        self.assertEqual(self.budget["cap_usd"], 300.00)

    def test_remaining_non_negative(self):
        self.assertGreaterEqual(self.budget["remaining_usd"], 0)

    def test_remaining_equals_cap_minus_spend(self):
        expected = round(self.budget["cap_usd"] - self.budget["cumulative_spend_usd"], 2)
        self.assertEqual(self.budget["remaining_usd"], expected)

    def test_reserve_at_least_20(self):
        reserve = self.budget["tiers"]["reserve"]
        self.assertGreaterEqual(reserve, 20.00)

    def test_tier_caps_within_remaining_minus_reserve(self):
        tiers = self.budget["tiers"]
        spendable = tiers["smoke"] + tiers["scaling"] + tiers["rolling"]
        ceiling = self.budget["remaining_usd"] - tiers["reserve"]
        self.assertLessEqual(spendable, ceiling,
            f"tier caps ${spendable:.2f} exceed remaining-reserve ${ceiling:.2f}")

    def test_tier_and_cap_sums_consistent(self):
        tiers = self.budget["tiers"]
        allocated = sum(tiers.values())
        self.assertLessEqual(allocated, self.budget["cap_usd"],
            f"total allocation ${allocated:.2f} exceeds cap ${self.budget['cap_usd']:.2f}")

    def test_pipeline_tag_present(self):
        self.assertEqual(self.budget.get("pipeline"), "move-wmis-geometric")

    def test_reconciled_at_present(self):
        self.assertIn("reconciled_at", self.budget)
        self.assertIsInstance(self.budget["reconciled_at"], str)


class TestAdapterConstantsMatch(unittest.TestCase):
    """Ensure ahs_adapter.py constants are in sync with the authoritative budget."""

    @classmethod
    def setUpClass(cls):
        with open(BUDGET_FILE) as f:
            cls.budget = json.load(f)

    def test_prior_spend_matches_cumulative(self):
        """PRIOR_SPEND_USD should equal cumulative_spend_usd from budget."""
        ns = {}
        with open(ADAPTER_FILE) as f:
            exec(f.read(), ns)
        self.assertAlmostEqual(
            ns["PRIOR_SPEND_USD"],
            self.budget["cumulative_spend_usd"],
            places=2,
            msg="PRIOR_SPEND_USD must match budget_authoritative.json cumulative_spend_usd"
        )

    def test_default_budget_cap_matches_overall_cap(self):
        """DEFAULT_BUDGET_CAP_USD should equal cap_usd from budget."""
        ns = {}
        with open(ADAPTER_FILE) as f:
            exec(f.read(), ns)
        self.assertAlmostEqual(
            ns["DEFAULT_BUDGET_CAP_USD"],
            self.budget["cap_usd"],
            places=2,
            msg="DEFAULT_BUDGET_CAP_USD must match budget_authoritative.json cap_usd"
        )


if __name__ == "__main__":
    unittest.main()
