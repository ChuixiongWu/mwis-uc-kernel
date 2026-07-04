import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.quantum_kernel.effective_kernel import Slot
from scripts.quantum_kernel.effective_kernel import build_cheapest_fill_reference
from scripts.quantum_kernel.effective_kernel import build_chronological_fill_reference
from scripts.quantum_kernel.effective_kernel import build_move_conflict_graph
from scripts.quantum_kernel.effective_kernel import solve_exact_mwis_graph
from scripts.quantum_kernel.resource_response import (
    ResourceMetric,
    apply_response_excitations,
    build_bottleneck_metric,
    build_shift_excitation,
    generate_block_shift_excitations,
    generate_response_shift_excitations,
    response_weight,
    summarize_reference_response,
)


ROOT = Path(__file__).resolve().parents[2]


class ResourceResponseKernelTest(unittest.TestCase):
    def test_reference_metric_is_nonflat_for_front_loaded_production(self):
        sample = {f"u_EL_{module}_{hour}": 0 for module in range(6) for hour in range(24)}
        for hour in range(4):
            sample[f"u_EL_0_{hour}"] = 1

        metric = build_bottleneck_metric(sample, delivery_kg_by_hour={6: 185.0})

        self.assertGreater(metric.tank_kg[3], 0.0)
        self.assertLess(metric.tank_kg[6], metric.tank_kg[3])
        self.assertFalse(np.allclose(metric.tank_kg, metric.tank_kg[0]))

    def test_chrono_114_default_metric_has_physical_delivery_drop(self):
        sample = build_chronological_fill_reference(target_on_hours=114)

        metric = build_bottleneck_metric(sample)

        self.assertGreater(metric.tank_kg[18], metric.tank_kg[17])
        self.assertLess(metric.tank_kg[23], metric.tank_kg[18])
        self.assertFalse(np.all(np.diff(metric.tank_kg) >= 0.0))

    def test_pair_shift_has_cumulative_tank_and_instant_grid_response(self):
        excitation = build_shift_excitation(
            "shift",
            off_slots=[Slot(0, 2)],
            on_slots=[Slot(0, 5)],
            prices=[10.0] * 24,
        )

        self.assertAlmostEqual(excitation.response["tank_kg"][1], 0.0)
        self.assertAlmostEqual(excitation.response["tank_kg"][2], -92.5)
        self.assertAlmostEqual(excitation.response["tank_kg"][4], -92.5)
        self.assertAlmostEqual(excitation.response["tank_kg"][5], 0.0)
        self.assertAlmostEqual(excitation.response["grid_mw"][2], -5.0)
        self.assertAlmostEqual(excitation.response["grid_mw"][5], 5.0)

    def test_composite_shift_gets_positive_relief_when_it_moves_away_from_bottleneck(self):
        prices = [10.0] * 24
        metric = ResourceMetric(
            tank_kg=np.array([0.0, 0.0, 2.0, 2.0, 2.0, 0.0] + [0.0] * 18),
            grid_mw=np.zeros(24),
        )
        excitation = build_shift_excitation(
            "relief",
            off_slots=[Slot(0, 2)],
            on_slots=[Slot(0, 5)],
            prices=prices,
            metric=metric,
        )

        weight = response_weight(excitation, metric)

        self.assertGreater(weight, 0.0)
        self.assertGreater(excitation.weight, 0.0)

    def test_response_generator_can_rank_against_price_only(self):
        sample = {f"u_EL_{module}_{hour}": 0 for module in range(6) for hour in range(24)}
        sample["u_EL_0_0"] = 1
        prices = [200.0] * 24
        prices[0] = 100.0
        prices[1] = 0.0
        prices[2] = 50.0
        metric = ResourceMetric(
            tank_kg=np.array([0.0, 300.0] + [0.0] * 22),
            grid_mw=np.zeros(24),
        )

        excitations = generate_response_shift_excitations(
            sample,
            prices,
            metric,
            max_off_per_module=1,
            max_on_per_module=2,
        )

        price_top = max(excitations, key=lambda e: e.price_benefit)
        response_top = max(excitations, key=lambda e: e.weight)
        self.assertEqual(price_top.move_id, "rr_m0_off0_on1")
        self.assertEqual(response_top.move_id, "rr_m0_off0_on2")

    def test_response_excitations_plug_into_mwis_and_apply(self):
        sample = {f"u_EL_{module}_{hour}": 0 for module in range(6) for hour in range(24)}
        sample["u_EL_0_0"] = 1
        sample["u_EL_1_0"] = 1
        prices = [100.0] + [10.0] * 23
        metric = ResourceMetric(tank_kg=np.zeros(24), grid_mw=np.zeros(24))

        excitations = generate_response_shift_excitations(
            sample,
            prices,
            metric,
            max_off_per_module=1,
            max_on_per_module=1,
        )
        graph = build_move_conflict_graph(excitations)
        solve = solve_exact_mwis_graph(graph)
        selected = [graph.graph["moves_by_id"][move_id] for move_id in solve["selected_moves"]]
        refined = apply_response_excitations(sample, selected)

        self.assertEqual(solve["status"], "optimal")
        self.assertEqual(solve["n_selected"], 2)
        self.assertEqual(sum(v for k, v in refined.items() if k.startswith("u_EL_")), 2)
        self.assertEqual(refined["u_EL_0_0"], 0)
        self.assertEqual(refined["u_EL_1_0"], 0)

    def test_block_shift_is_single_composite_mwis_node(self):
        sample = {f"u_EL_{module}_{hour}": 0 for module in range(6) for hour in range(24)}
        sample["u_EL_0_0"] = 1
        sample["u_EL_0_1"] = 1
        prices = [100.0, 90.0, 10.0, 10.0] + [200.0] * 20
        metric = ResourceMetric(tank_kg=np.zeros(24), grid_mw=np.zeros(24))

        blocks = generate_block_shift_excitations(
            sample,
            prices,
            metric,
            block_len=2,
            max_blocks_per_module=1,
        )

        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].move_id, "rr_block_m0_off0_1_on2_3")
        self.assertEqual(len(blocks[0].off_slots), 2)
        self.assertEqual(len(blocks[0].on_slots), 2)
        graph = build_move_conflict_graph(blocks)
        solve = solve_exact_mwis_graph(graph)
        self.assertEqual(solve["selected_moves"], ["rr_block_m0_off0_1_on2_3"])

    def test_structural_summary_covers_multiple_reference_policies(self):
        prices = [float(hour + 1) for hour in range(24)]
        references = {
            "chrono_80": build_chronological_fill_reference(target_on_hours=80),
            "chrono_114": build_chronological_fill_reference(target_on_hours=114),
            "cheapest_80": build_cheapest_fill_reference(prices, target_on_hours=80),
        }

        summaries = {
            name: summarize_reference_response(name, sample, prices)
            for name, sample in references.items()
        }

        self.assertEqual(set(summaries), {"chrono_80", "chrono_114", "cheapest_80"})
        for summary in summaries.values():
            self.assertIn("n_response_excitations", summary)
            self.assertIn("n_block_excitations", summary)
            self.assertIn("metric_summary", summary)
        self.assertNotEqual(
            summaries["chrono_80"]["metric_summary"],
            summaries["chrono_114"]["metric_summary"],
        )

    def test_cli_writes_response_kernel_artifact(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "resource_response.json"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "quantum_kernel" / "resource_response.py"),
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                check=True,
                text=True,
                capture_output=True,
            )

            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertIn("wrote", completed.stdout)
            self.assertEqual(payload["method"], "resource_response_kernel_v0")
            self.assertGreaterEqual(payload["n_excitations"], 1)


if __name__ == "__main__":
    unittest.main()
