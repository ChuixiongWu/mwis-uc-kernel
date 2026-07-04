"""Round-trip serialization tests for the five workflow contracts."""

import json
import unittest
from pathlib import Path

from scripts.quantum_kernel.contracts import (
    KernelSpec,
    SampleSet,
    Scorecard,
    UCSchedule,
    WorkflowRun,
)

HERE = Path(__file__).resolve().parent
KERNEL_DIR = HERE.parent / "quantum_kernel" / "results"


class TestKernelSpecRoundTrip(unittest.TestCase):
    """KernelSpec ── to_dict ↔ from_dict ↔ to_json ↔ from_json."""

    def setUp(self):
        self.spec = KernelSpec(
            day="2026-04-09",
            selector="lp_fractional",
            n_mod=8,
            t_window=7,
            start_hour=10,
            hours=[10, 11, 12, 13, 14, 15, 16],
            score=20.0,
            nodes=[(0, 2), (0, 4), (0, 6), (2, 2)],
            king_graph_edges=[(0, 1), (1, 2), (2, 3)],
            weights={"x_0_2": 150.0, "x_0_4": 130.0},
            positions={"x_0_2": (4.01, 12.3), "x_0_4": (8.02, 12.3)},
            tw_bound=11,
            diagnostics={"lp_fractional_mass_by_hour": [0.0] * 24},
        )

    def test_to_dict_round_trip(self):
        d = self.spec.to_dict()
        # tuples should be lists in the dict
        self.assertIsInstance(d["nodes"], list)
        self.assertIsInstance(d["nodes"][0], list)
        self.assertEqual(d["nodes"][0], [0, 2])
        self.assertIsInstance(d["king_graph_edges"][0], list)
        self.assertIsInstance(d["positions"]["x_0_2"], list)

        restored = KernelSpec.from_dict(d)
        self.assertEqual(restored, self.spec)
        # verify tuples are restored
        self.assertIsInstance(restored.nodes[0], tuple)
        self.assertEqual(restored.nodes[0], (0, 2))
        self.assertIsInstance(restored.positions["x_0_2"], tuple)

    def test_to_json_round_trip(self):
        raw = self.spec.to_json(indent=2)
        restored = KernelSpec.from_json(raw)
        self.assertEqual(restored, self.spec)

    def test_from_json_parses(self):
        raw = json.dumps({"day": "test", "selector": "price", "n_mod": 4, "t_window": 3, "start_hour": 0, "hours": [0, 1, 2], "score": 1.0, "nodes": [], "king_graph_edges": [], "weights": {}, "positions": {}, "tw_bound": 0, "diagnostics": {}})
        spec = KernelSpec.from_json(raw)
        self.assertEqual(spec.day, "test")
        self.assertEqual(spec.selector, "price")


class TestSampleSetRoundTrip(unittest.TestCase):
    """SampleSet ── to_dict ↔ from_dict ↔ to_json ↔ from_json."""

    def setUp(self):
        self.sample = SampleSet(
            solutions=[
                {"selected_nodes": ["x_0_2", "x_0_4"], "objective": 1204.8},
                {"selected_nodes": ["x_0_6"], "objective": 1100.0},
            ],
            valid_rate=0.85,
            best_ratio=0.92,
            shots=100,
            wall_time_s=0.045,
        )

    def test_round_trip(self):
        raw = self.sample.to_json()
        restored = SampleSet.from_json(raw)
        self.assertEqual(restored, self.sample)

    def test_fields_preserved(self):
        d = self.sample.to_dict()
        self.assertEqual(len(d["solutions"]), 2)
        self.assertEqual(d["valid_rate"], 0.85)


class TestUCScheduleRoundTrip(unittest.TestCase):
    """UCSchedule ── to_dict ↔ from_dict ↔ to_json ↔ from_json."""

    def setUp(self):
        self.schedule = UCSchedule(
            commitments={"u_EL_0_0": 1, "u_EL_0_1": 0, "u_FC_0_0": 0},
            profit=6048.27,
            h2_kg=4500.0,
            feasible=True,
        )

    def test_round_trip(self):
        raw = self.schedule.to_json()
        restored = UCSchedule.from_json(raw)
        self.assertEqual(restored, self.schedule)

    def test_infeasible(self):
        s = UCSchedule(commitments={"u_EL_0_0": 0}, profit=0.0, h2_kg=0.0, feasible=False)
        restored = UCSchedule.from_json(s.to_json())
        self.assertFalse(restored.feasible)


class TestScorecardRoundTrip(unittest.TestCase):
    """Scorecard ── to_dict ↔ from_dict ↔ to_json ↔ from_json."""

    def setUp(self):
        self.card = Scorecard(
            dispatch_gross_margin_gbp=6048.27,
            h2_produced_kg_expected=4500.0,
            h2_sold_total_kg_expected=4500.0,
            max_c7_residual=2.27e-13,
            max_c8_violation=9.09e-13,
            lp_status="optimal",
            n_el_on=114,
            n_fc_on=0,
        )

    def test_round_trip(self):
        raw = self.card.to_json()
        restored = Scorecard.from_json(raw)
        self.assertEqual(restored, self.card)

    def test_non_optimal(self):
        c = Scorecard(
            dispatch_gross_margin_gbp=None,
            h2_produced_kg_expected=None,
            h2_sold_total_kg_expected=None,
            max_c7_residual=None,
            max_c8_violation=None,
            lp_status="infeasible",
            n_el_on=0,
            n_fc_on=0,
        )
        restored = Scorecard.from_json(c.to_json())
        self.assertEqual(restored.lp_status, "infeasible")
        self.assertIsNone(restored.dispatch_gross_margin_gbp)


class TestWorkflowRunRoundTrip(unittest.TestCase):
    """WorkflowRun ── to_dict ↔ from_dict ↔ to_json ↔ from_json."""

    def setUp(self):
        self.run = WorkflowRun(
            day="2026-04-09",
            selector="lp_fractional",
            n_mod=8,
            t_window=7,
            start_hour=10,
            periphery_policy="all_on_periphery",
            lp_solve_seconds=299.09,
            n_lp_variables=36000,
        )

    def test_round_trip(self):
        raw = self.run.to_json()
        restored = WorkflowRun.from_json(raw)
        self.assertEqual(restored.day, self.run.day)
        self.assertEqual(restored.selector, self.run.selector)
        self.assertEqual(restored.lp_solve_seconds, self.run.lp_solve_seconds)

    def test_timestamp_auto(self):
        self.assertIsNotNone(self.run.timestamp)

    def test_defaults(self):
        r = WorkflowRun(day="d", selector="s", n_mod=1, t_window=1, start_hour=0, periphery_policy="kernel_only")
        self.assertIsNotNone(r.timestamp)
        self.assertIsNone(r.lp_solve_seconds)
        self.assertIsNone(r.n_lp_variables)


class TestLegacyCompat(unittest.TestCase):
    """Verify existing artifacts can be loaded (documenting gaps)."""

    def test_kernel_mid_lp_8x7_can_be_read(self):
        path = KERNEL_DIR / "kernel_mid_lp_8x7.json"
        self.assertTrue(path.exists(), f"missing {path}")
        data = json.loads(path.read_text(encoding="utf-8"))

        # Fields that map directly to KernelSpec
        self.assertIn("day", data)
        self.assertIn("selection", data)
        self.assertIn("kernel", data)

        sel = data["selection"]
        self.assertEqual(sel["selector"], "lp_fractional")
        self.assertEqual(sel["start_hour"], 10)
        self.assertEqual(sel["t_window"], 7)
        self.assertEqual(len(sel["hours"]), 7)
        self.assertAlmostEqual(sel["score"], 20.0)

        # ── document gaps ─────────────────────────────────────────────
        # The existing artifact does NOT store:
        #   - nodes as (module, hour) tuples (only n_atoms count)
        #   - king_graph_edges (only n_edges count)
        #   - per-node weights dict
        #   - per-node positions dict
        # It stores *summary* fields only (treewidth_upper_bound, n_atoms, etc.)
        # A full KernelSpec would need the King graph rebuilt from build_king_graph().
        kernel_info = data["kernel"]
        self.assertIn("treewidth_upper_bound", kernel_info)
        self.assertIn("n_atoms", kernel_info)
        self.assertIn("n_edges", kernel_info)

    def test_repair_mid_lp_can_be_read(self):
        path = KERNEL_DIR / "repair_mid_lp_8x7_all_on_periphery.json"
        self.assertTrue(path.exists(), f"missing {path}")
        data = json.loads(path.read_text(encoding="utf-8"))

        # Fields that map to UCSchedule and Scorecard
        self.assertIn("commitment", data)
        self.assertIn("lp_summary", data)
        self.assertIn("day", data)
        self.assertIn("source_kernel", data)

        cmt = data["commitment"]
        self.assertIsInstance(cmt["sample"], dict)
        self.assertIn("n_el_on", cmt)
        self.assertIn("n_fc_on", cmt)

        lp = data["lp_summary"]
        self.assertEqual(lp["status"], "optimal")
        self.assertIn("dispatch_gross_margin_gbp", lp)

        # UCSchedule fields are present
        # Scorecard fields are present in lp_summary


if __name__ == "__main__":
    unittest.main()
