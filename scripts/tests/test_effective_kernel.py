import unittest

from scripts.quantum_kernel.effective_kernel import (
    DeleteMove,
    InsertMove,
    PairSwapMove,
    Slot,
    apply_moves,
    build_cheapest_fill_reference,
    build_refined_sample,
    build_reference_sample,
    build_move_conflict_graph,
    build_price_threshold_fill_reference,
    generate_delete_moves,
    generate_insert_moves,
    generate_pair_swap_moves,
    min_module_hours_for_contract,
    proxy_el_energy_cost,
    run_quick_test,
    solve_exact_mwis_graph,
)


class EffectiveKernelMoveTest(unittest.TestCase):
    def setUp(self):
        self.sample = {}
        for module in range(6):
            for hour in range(24):
                self.sample[f"u_EL_{module}_{hour}"] = 0
        self.sample["u_EL_0_2"] = 1
        self.sample["u_EL_0_5"] = 1
        self.prices = [10.0] * 24
        self.prices[2] = 100.0
        self.prices[5] = 80.0
        self.prices[9] = 15.0
        self.prices[10] = 20.0

    def test_pair_swap_moves_preserve_module_hour_count(self):
        moves = generate_pair_swap_moves(self.sample, self.prices, max_off_per_module=2, max_on_per_module=2)
        self.assertTrue(moves)
        move = moves[0]
        updated = apply_moves(self.sample, [move])
        before = sum(v for k, v in self.sample.items() if k.startswith("u_EL_"))
        after = sum(v for k, v in updated.items() if k.startswith("u_EL_"))
        self.assertEqual(before, after)
        self.assertEqual(updated[move.off_slot.key], 0)
        self.assertEqual(updated[move.on_slot.key], 1)

    def test_conflict_graph_links_moves_touching_same_slot(self):
        left = PairSwapMove("a", Slot(0, 2), Slot(0, 9), 100.0, 100.0, 80.0)
        right = PairSwapMove("b", Slot(0, 2), Slot(0, 10), 90.0, 100.0, 82.0)
        graph = build_move_conflict_graph([left, right])
        self.assertTrue(graph.has_edge("a", "b"))

    def test_exact_mwis_selects_compatible_moves(self):
        a = PairSwapMove("a", Slot(0, 2), Slot(0, 9), 100.0, 100.0, 80.0)
        b = PairSwapMove("b", Slot(0, 2), Slot(0, 10), 90.0, 100.0, 82.0)
        c = PairSwapMove("c", Slot(1, 5), Slot(1, 9), 80.0, 80.0, 64.0)
        graph = build_move_conflict_graph([a, b, c])
        result = solve_exact_mwis_graph(graph)
        self.assertEqual(result["status"], "optimal")
        self.assertEqual(set(result["selected_moves"]), {"a", "c"})
        self.assertAlmostEqual(result["objective"], 180.0)

    def test_exact_mwis_respects_hourly_load_cap_constraint(self):
        a = PairSwapMove("a", Slot(0, 2), Slot(0, 9), 100.0, 100.0, 80.0)
        b = PairSwapMove("b", Slot(1, 5), Slot(1, 9), 90.0, 90.0, 72.0)
        graph = build_move_conflict_graph([a, b])
        result = solve_exact_mwis_graph(
            graph,
            reference_on_by_hour=[0] * 24,
            max_on_per_hour=1,
        )
        self.assertEqual(result["status"], "optimal")
        self.assertEqual(result["n_selected"], 1)
        self.assertEqual(result["selected_moves"], ["a"])

    def test_proxy_cost_improves_after_positive_move(self):
        move = PairSwapMove("a", Slot(0, 2), Slot(0, 9), 425.0, 100.0, 15.0)
        updated = apply_moves(self.sample, [move])
        before = proxy_el_energy_cost(self.sample, self.prices)
        after = proxy_el_energy_cost(updated, self.prices)
        self.assertGreater(before - after, 0.0)

    def test_delete_move_reduces_total_el_on_by_one(self):
        move = DeleteMove("del", Slot(0, 2), 500.0, 100.0)
        updated = apply_moves(self.sample, [move])
        self.assertEqual(sum(v for k, v in updated.items() if k.startswith("u_EL_")), 1)
        self.assertEqual(updated["u_EL_0_2"], 0)

    def test_insert_move_increases_total_el_on_by_one(self):
        move = InsertMove("ins", Slot(0, 9), -75.0, 15.0)
        updated = apply_moves(self.sample, [move])
        self.assertEqual(sum(v for k, v in updated.items() if k.startswith("u_EL_")), 3)
        self.assertEqual(updated["u_EL_0_9"], 1)

    def test_delete_insert_conflict_on_same_slot(self):
        left = DeleteMove("del", Slot(0, 2), 500.0, 100.0)
        right = InsertMove("ins", Slot(0, 2), -500.0, 100.0)
        graph = build_move_conflict_graph([left, right])
        self.assertTrue(graph.has_edge("del", "ins"))

    def test_build_refined_sample_returns_selected_move_objects(self):
        a = PairSwapMove("a", Slot(0, 2), Slot(0, 9), 100.0, 100.0, 80.0)
        graph = build_move_conflict_graph([a])
        refined, moves = build_refined_sample(self.sample, graph, {"selected_moves": ["a"]})
        self.assertEqual(moves, [a])
        self.assertEqual(refined["u_EL_0_2"], 0)
        self.assertEqual(refined["u_EL_0_9"], 1)

    def test_quick_test_skips_lp_by_default(self):
        payload = run_quick_test(top_moves=3, max_off_per_module=2, max_on_per_module=2)
        self.assertEqual(payload["lp_validation"]["status"], "skipped")
        self.assertGreaterEqual(payload["graph"]["n_nodes"], 0)

    def test_quick_test_records_hourly_cap_analysis(self):
        payload = run_quick_test(
            reference_policy="chronological_fill",
            target_on_hours=5,
            top_moves=6,
            max_off_per_module=2,
            max_on_per_module=2,
            max_on_per_hour=5,
        )
        analysis = payload["hourly_load_analysis"]
        self.assertEqual(analysis["max_on_per_hour"], 5)
        self.assertFalse(analysis["after_cap_violating_hours"])

    def test_cheapest_fill_reference_has_target_on_hours(self):
        sample = build_cheapest_fill_reference(self.prices, target_on_hours=7)
        self.assertEqual(sum(v for k, v in sample.items() if k.startswith("u_EL_")), 7)

    def test_price_threshold_fill_reference_fills_to_target(self):
        sample = build_price_threshold_fill_reference(self.prices, target_on_hours=9, threshold=12.0)
        self.assertEqual(sum(v for k, v in sample.items() if k.startswith("u_EL_")), 9)

    def test_build_reference_sample_rejects_unknown_policy(self):
        with self.assertRaises(ValueError):
            build_reference_sample("unknown", self.prices, target_on_hours=3)

    def test_delete_generator_obeys_contract_module_hour_floor(self):
        floor = min_module_hours_for_contract()
        sample = build_cheapest_fill_reference(self.prices, target_on_hours=floor)
        self.assertEqual(generate_delete_moves(sample, self.prices), [])
        sample = build_cheapest_fill_reference(self.prices, target_on_hours=floor + 2)
        self.assertEqual(len(generate_delete_moves(sample, self.prices)), 2)

    def test_insert_generator_obeys_hourly_module_cap(self):
        sample = build_cheapest_fill_reference(self.prices, target_on_hours=6)
        moves = generate_insert_moves(sample, self.prices, max_on_per_hour=1)
        self.assertTrue(all(move.slot.hour != min(range(24), key=lambda h: self.prices[h]) for move in moves))


if __name__ == "__main__":
    unittest.main()
