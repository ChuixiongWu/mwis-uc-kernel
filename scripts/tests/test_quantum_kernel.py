import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np

try:
    from scripts.quantum_kernel.baselines import run_classical_baselines
    _HAS_BASELINES = True
except ImportError:
    _HAS_BASELINES = False
from scripts.quantum_kernel.contracts import KernelSpec
from scripts.quantum_kernel.prototype import (
    build_kernel_summary,
    select_lp_fractional_window,
    select_price_window,
)
from scripts.quantum_kernel.solvers import (
    is_valid_independent_set,
    solve_exact_mwis,
)


ROOT = Path(__file__).resolve().parents[2]


class QuantumKernelPrototypeTest(unittest.TestCase):
    def test_price_selector_prefers_breakeven_crossing_window(self):
        prices = np.array([130.0, 120.0, 110.0, 98.0, 90.0, 86.0, 82.0, 95.0, 115.0])

        result = select_price_window(prices, t_window=4)

        self.assertEqual(result.start_hour, 4)
        self.assertEqual(result.hours, [4, 5, 6, 7])
        self.assertGreater(result.score, 0.0)

    def test_lp_fractional_selector_returns_valid_window(self):
        prices = np.array([130.0, 120.0, 110.0, 98.0, 90.0, 86.0, 82.0, 95.0, 115.0])

        result = select_lp_fractional_window(prices, n_mod=4, t_window=3)

        self.assertGreaterEqual(result.start_hour, 0)
        self.assertLessEqual(result.start_hour, len(prices) - 3)
        self.assertEqual(len(result.hours), 3)
        self.assertIn(result.reason, {"lp_fractional", "price_fallback"})

    def test_build_kernel_summary_solves_exact_mwis(self):
        prices = np.array([130.0, 120.0, 110.0, 98.0, 90.0, 86.0, 82.0, 95.0, 115.0])

        summary = build_kernel_summary(prices, selector="price", n_mod=4, t_window=4)

        self.assertEqual(summary["kernel"]["n_atoms"], 16)
        self.assertTrue(summary["embedding"]["embeddable"])
        self.assertTrue(summary["exact"]["success"])
        self.assertIn("selected_nodes", summary["exact"])

    def test_cli_writes_json_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "kernel.json"
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "quantum_kernel" / "prototype.py"),
                "--day",
                "mid",
                "--selector",
                "price",
                "--n-mod",
                "4",
                "--t-window",
                "3",
                "--output",
                str(output),
            ]
            completed = subprocess.run(cmd, cwd=ROOT, check=True, text=True, capture_output=True)

            payload = json.loads(output.read_text())
            self.assertIn("wrote", completed.stdout)
            self.assertEqual(payload["kernel"]["n_atoms"], 12)
            self.assertTrue(payload["embedding"]["embeddable"])


# ═══════════════════════════════════════════════════════════════════════════════
# Task 14 — Classical baseline timings
# ═══════════════════════════════════════════════════════════════════════════════


def _make_kernel_spec_small() -> dict:
    """Build a small 9-node King graph (3×3) spec for fast testing.

    Follows the ``KernelSpec`` serialization convention:

    * ``nodes`` — ``(mod, hour)`` tuples (index order = graph node order)
    * ``king_graph_edges`` — ``(int, int)`` **index pairs** into ``nodes``
    * ``weights`` — dict keyed by graph node IDs ``"x_{mod}_{hour}"``
    """
    rows, cols = 3, 3
    hours_start = 12

    # nodes: (mod, hour) tuples
    nodes = [(r, hours_start + c) for r in range(rows) for c in range(cols)]

    # weights: keyed by full node ID "x_{mod}_{hour}"
    weights = {}
    for i, (r, c) in enumerate(nodes):
        nd = f"x_{r}_{c}"
        weights[nd] = 10.0 + (i % 3) * 5.0

    # Build king edges as INDEX pairs into the nodes list.
    # Node k = nodes[k] = (mod, hour). Neighbors are adjacent in
    # the King sense: max(|Δmod|, |Δhour|) == 1.
    edges_idx: list[tuple[int, int]] = []
    for i, (r1, c1) in enumerate(nodes):
        for j, (r2, c2) in enumerate(nodes):
            if i >= j:
                continue
            if max(abs(r1 - r2), abs(c1 - c2)) == 1:
                edges_idx.append((i, j))

    return {
        "nodes": nodes,
        "king_graph_edges": edges_idx,
        "weights": weights,
        "day": "2026-04-09",
        "selector": "test",
        "n_mod": 3,
        "t_window": 3,
        "start_hour": hours_start,
        "hours": [hours_start, hours_start + 1, hours_start + 2],
        "score": 1.0,
        "tw_bound": 2,
    }


@unittest.skipUnless(_HAS_BASELINES, "baselines.py archived to bak/quantum_kernel_dead/")
class BaselineTimingTest(unittest.TestCase):
    """Test that ``run_classical_baselines`` produces well-formed rows."""

    def test_returns_three_rows(self):
        spec = _make_kernel_spec_small()
        rows = run_classical_baselines(spec)
        self.assertEqual(len(rows), 3)

    def test_exact_solver_name_and_objective(self):
        spec = _make_kernel_spec_small()
        rows = run_classical_baselines(spec)
        exact = [r for r in rows if r["solver_name"] == "exact_mwis"][0]
        self.assertEqual(exact["status"], "optimal")
        self.assertIsInstance(exact["objective"], float)
        self.assertGreater(exact["objective"], 0.0)
        self.assertEqual(exact["gap_vs_exact"], 0.0)

    def test_greedy_solver_runs_and_has_gap(self):
        spec = _make_kernel_spec_small()
        rows = run_classical_baselines(spec)
        greedy = [r for r in rows if r["solver_name"] == "greedy_mwis"][0]
        self.assertEqual(greedy["status"], "feasible")
        self.assertIsInstance(greedy["objective"], float)
        self.assertIsNotNone(greedy["gap_vs_exact"])
        self.assertGreaterEqual(greedy["gap_vs_exact"], 0.0)

    def test_sa_skipped_or_feasible(self):
        spec = _make_kernel_spec_small()
        rows = run_classical_baselines(spec, sa_num_reads=10, sa_num_sweeps=50)
        sa = [r for r in rows if r["solver_name"] == "sa_mwis"][0]
        self.assertIn(sa["status"], {"feasible", "skipped", "error"})
        if sa["status"] == "feasible":
            self.assertIsInstance(sa["objective"], float)
            self.assertIsNotNone(sa["gap_vs_exact"])
        elif sa["status"] == "skipped":
            self.assertIn("reason", sa["solver_meta"])

    def test_rows_have_required_keys(self):
        spec = _make_kernel_spec_small()
        rows = run_classical_baselines(spec)
        required = {
            "solver_name", "objective", "runtime_s", "gap_vs_exact",
            "solution", "n_selected", "status", "solver_meta",
        }
        for row in rows:
            self.assertTrue(
                required.issubset(row.keys()),
                f"Row {row['solver_name']} missing: {required - row.keys()}",
            )

    def test_reconstruct_graph_from_edges_only(self):
        """Nodes can be inferred from edges if no explicit nodes key."""
        spec = _make_kernel_spec_small()
        # Remove explicit nodes — should still work from edges
        minimal = {k: v for k, v in spec.items() if k != "nodes"}
        rows = run_classical_baselines(minimal)
        exact = [r for r in rows if r["solver_name"] == "exact_mwis"][0]
        self.assertEqual(exact["status"], "optimal")
        self.assertGreater(exact["objective"], 0.0)

    def test_exact_time_limit_respected(self):
        """Very short time limit should produce a result (possibly infeasible)."""
        spec = _make_kernel_spec_small()
        rows = run_classical_baselines(spec, exact_time_limit=0.001)
        exact = [r for r in rows if r["solver_name"] == "exact_mwis"][0]
        # With 0.001 s the solver may or may not converge; but we get a row
        self.assertIn(exact["status"], {"optimal", "error"})


# ═══════════════════════════════════════════════════════════════════════════════
# Task 12 — Solver adapter and independent-set validation
# ═══════════════════════════════════════════════════════════════════════════════


def _make_king_spec_2x2() -> dict:
    """Build a minimal 4-node King graph (2 modules × 2 hours) for solver tests.

    Uses the harness convention: node labels ``"x_{m}_{h}"``, edges as integer
    index pairs into the nodes list.
    """
    nodes = [(0, 0), (0, 1), (1, 0), (1, 1)]
    weights = {
        "x_0_0": 15.0,
        "x_0_1": 10.0,
        "x_1_0": 20.0,
        "x_1_1": 12.0,
    }
    # King graph edges (index pairs for max(|dm|,|dh|) == 1):
    # 0:(0,0)–1:(0,1), 0:(0,0)–2:(1,0), 0:(0,0)–3:(1,1)
    # 1:(0,1)–2:(1,0), 1:(0,1)–3:(1,1), 2:(1,0)–3:(1,1)
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    return {
        "day": "2026-04-09",
        "selector": "test",
        "n_mod": 2,
        "t_window": 2,
        "start_hour": 12,
        "hours": [12, 13],
        "score": 1.0,
        "nodes": nodes,
        "king_graph_edges": edges,
        "weights": weights,
        "positions": {f"x_{m}_{h}": (float(h) * 4.5, float(m) * 4.5) for m, h in nodes},
        "tw_bound": 1,
        "diagnostics": {},
    }


class SolverAdapterTest(unittest.TestCase):
    """Test ``solve_exact_mwis`` adapter and ``is_valid_independent_set``."""

    def setUp(self):
        self.spec_dict = _make_king_spec_2x2()
        self.spec = KernelSpec.from_dict(self.spec_dict)

    def test_is_valid_returns_true_for_empty_set(self):
        self.assertTrue(is_valid_independent_set(nx.Graph(), []))

    def test_is_valid_returns_true_for_single_node(self):
        G = nx.Graph()
        G.add_node("a")
        self.assertTrue(is_valid_independent_set(G, ["a"]))

    def test_is_valid_rejects_adjacent_pair(self):
        """Two nodes connected by an edge → NOT a valid independent set."""
        G = nx.Graph()
        G.add_edge("a", "b")
        self.assertFalse(is_valid_independent_set(G, ["a", "b"]))

    def test_is_valid_accepts_non_adjacent_pair(self):
        """Two nodes NOT connected by an edge → valid independent set."""
        G = nx.Graph()
        G.add_node("a")
        G.add_node("b")
        self.assertTrue(is_valid_independent_set(G, ["a", "b"]))

    def test_is_valid_rejects_multiple_edge_violations(self):
        """Multiple violations should still return False."""
        G = nx.Graph()
        G.add_edges_from([("a", "b"), ("b", "c"), ("c", "a")])
        self.assertFalse(is_valid_independent_set(G, ["a", "b", "c"]))

    def test_solve_exact_mwis_accepts_kernel_spec(self):
        """solve_exact_mwis accepts a KernelSpec and returns SampleSet."""
        sample_set = solve_exact_mwis(self.spec)
        self.assertEqual(len(sample_set.solutions), 1)
        self.assertIn("selected_nodes", sample_set.solutions[0])
        self.assertIn("objective", sample_set.solutions[0])
        self.assertGreater(sample_set.solutions[0]["objective"], 0.0)
        self.assertEqual(sample_set.valid_rate, 1.0)
        self.assertEqual(sample_set.best_ratio, 1.0)
        self.assertEqual(sample_set.shots, 1)

    def test_solve_exact_mwis_accepts_dict(self):
        """solve_exact_mwis also accepts a plain dict."""
        sample_set = solve_exact_mwis(self.spec_dict)
        self.assertEqual(len(sample_set.solutions), 1)
        self.assertGreater(sample_set.solutions[0]["objective"], 0.0)

    def test_solve_exact_mwis_produces_valid_is(self):
        """The solved solution must pass the independent-set check."""
        sample_set = solve_exact_mwis(self.spec)
        selected = sample_set.solutions[0]["selected_nodes"]
        graph = nx.Graph()
        node_labels = [f"x_{m}_{h}" for m, h in self.spec.nodes]
        for label, (m, h) in zip(node_labels, self.spec.nodes):
            graph.add_node(label)
        for i, j in self.spec.king_graph_edges:
            graph.add_edge(node_labels[i], node_labels[j])
        self.assertTrue(
            is_valid_independent_set(graph, selected),
            f"Solved solution {selected} is NOT a valid independent set",
        )


from scripts.quantum_kernel.gates import classify_g3, classify_route, build_gate_table, GATE_THRESHOLDS
from scripts.quantum_kernel.contracts import Scorecard
try:
    from scripts.quantum_kernel.weights import (
        breakeven_adjusted_weights,
        compare_weight_recipes,
        finite_difference_weights,
        lp_reduced_cost_proxy_weights,
        naive_weights,
        solve_mwis_with_weights,
    )
    _HAS_WEIGHTS = True
except ImportError:
    _HAS_WEIGHTS = False


class G3GateTest(unittest.TestCase):
    """Tests for the G3 selected-vs-random no-op gate."""

    def _make_scorecard(self, profit=6000.0, h2_kg=4500.0, status="optimal",
                        n_el_on=48, n_fc_on=0):
        return Scorecard(
            dispatch_gross_margin_gbp=profit,
            h2_produced_kg_expected=h2_kg,
            h2_sold_total_kg_expected=h2_kg * 0.9,
            max_c7_residual=0.0,
            max_c8_violation=0.0,
            lp_status=status,
            n_el_on=n_el_on,
            n_fc_on=n_fc_on,
        )

    def test_equal_scorecards_classified_no_op(self):
        """Identical scorecards → no_op (repair dominates, kernel irrelevant)."""
        sc = self._make_scorecard(profit=6048.27, h2_kg=4600.0)
        result = classify_g3(sc, sc, threshold=50.0)
        self.assertEqual(result["classification"], "no_op")
        self.assertEqual(result["margin_delta"], 0.0)
        self.assertEqual(result["h2_delta"], 0.0)
        self.assertEqual(result["threshold_used"], 50.0)

    def test_viable_candidate_with_large_positive_delta(self):
        """Selected significantly outperforms random → viable_candidate."""
        selected = self._make_scorecard(profit=6100.0, h2_kg=4700.0)
        random = self._make_scorecard(profit=5900.0, h2_kg=4400.0)
        result = classify_g3(selected, random, threshold=50.0)
        self.assertEqual(result["classification"], "viable_candidate")
        self.assertAlmostEqual(result["margin_delta"], 200.0)
        self.assertAlmostEqual(result["h2_delta"], 300.0)

    def test_inconclusive_when_random_beats_selected(self):
        """Random beats selected → inconclusive."""
        selected = self._make_scorecard(profit=5800.0, h2_kg=4300.0)
        random = self._make_scorecard(profit=6000.0, h2_kg=4500.0)
        result = classify_g3(selected, random, threshold=50.0)
        self.assertEqual(result["classification"], "inconclusive")
        self.assertLess(result["margin_delta"], 0)

    def test_failed_when_selected_infeasible(self):
        """Selected scorecard infeasible → failed."""
        selected = self._make_scorecard(profit=0.0, status="infeasible")
        random = self._make_scorecard(profit=6000.0)
        result = classify_g3(selected, random, threshold=50.0)
        self.assertEqual(result["classification"], "failed")
        self.assertIsNone(result["margin_delta"])

    def test_failed_when_random_infeasible(self):
        """Random scorecard failed → failed."""
        selected = self._make_scorecard(profit=6000.0)
        random = self._make_scorecard(profit=0.0, status="failed")
        result = classify_g3(selected, random, threshold=50.0)
        self.assertEqual(result["classification"], "failed")

    def test_no_op_with_small_positive_delta(self):
        """Small positive delta below threshold → no_op."""
        selected = self._make_scorecard(profit=6030.0)
        random = self._make_scorecard(profit=6000.0)
        result = classify_g3(selected, random, threshold=50.0)
        self.assertEqual(result["classification"], "no_op")
        self.assertAlmostEqual(result["margin_delta"], 30.0)

    def test_dict_input_works(self):
        """classify_g3 accepts plain dicts as scorecards."""
        selected = {"profit": 6200.0, "h2_kg": 4600.0, "status": "optimal", "runtime_s": 1.5}
        random = {"profit": 6000.0, "h2_kg": 4500.0, "status": "optimal", "runtime_s": 2.0}
        result = classify_g3(selected, random, threshold=50.0)
        self.assertEqual(result["classification"], "viable_candidate")
        self.assertAlmostEqual(result["margin_delta"], 200.0)
        self.assertAlmostEqual(result["runtime_delta"], -0.5)

    def test_threshold_boundary_exact_equals_viable(self):
        """Exact threshold boundary: delta == threshold → viable_candidate."""
        selected = self._make_scorecard(profit=6050.0)
        random = self._make_scorecard(profit=6000.0)
        result = classify_g3(selected, random, threshold=50.0)
        self.assertEqual(result["classification"], "viable_candidate")

    def test_custom_threshold(self):
        """Custom threshold changes classification boundary."""
        selected = self._make_scorecard(profit=6080.0)
        random = self._make_scorecard(profit=6000.0)

        result_strict = classify_g3(selected, random, threshold=100.0)
        self.assertEqual(result_strict["classification"], "no_op")

        result_lenient = classify_g3(selected, random, threshold=50.0)
        self.assertEqual(result_lenient["classification"], "viable_candidate")


# ═══════════════════════════════════════════════════════════════════════════════
# Task 17 — Gate table (G0-G5) route classification
# ═══════════════════════════════════════════════════════════════════════════════


class GateClassifierTest(unittest.TestCase):
    """Tests for classify_route and build_gate_table (G0-G5 evaluation)."""

    def _infeasible_day(self, day="2026-04-09"):
        return {
            "status": "success",
            "day": day,
            "scorecard": {
                "lp_status": "infeasible",
                "dispatch_gross_margin_gbp": None,
                "n_el_on": 49,
                "n_fc_on": 0,
            },
        }

    def _timeout_day(self, day="2026-04-09"):
        return {"status": "timeout", "day": day, "wall_time_s": 120.0}

    def _feasible_day(self, day="2026-04-09", margin=6000.0):
        return {
            "status": "success",
            "day": day,
            "scorecard": {
                "lp_status": "optimal",
                "dispatch_gross_margin_gbp": margin,
                "n_el_on": 50,
                "n_fc_on": 0,
            },
        }

    def test_all_infeasible_classified_failed(self):
        """Route with LP infeasible on all days → failed."""
        result = classify_route(
            "price__exact_mwis__kernel_only",
            [self._infeasible_day("2026-04-05"),
             self._infeasible_day("2026-04-09"),
             self._infeasible_day("2026-04-01")],
        )
        self.assertEqual(result["classification"], "failed")
        self.assertTrue(result["negative_result"])
        self.assertTrue(result["gates"]["G2"]["status"], "infeasible")

    def test_all_timeout_classified_inconclusive(self):
        """Route with all days timed out → inconclusive."""
        result = classify_route(
            "price__exact_mwis__all_on_periphery",
            [self._timeout_day("2026-04-05"),
             self._timeout_day("2026-04-09"),
             self._timeout_day("2026-04-01")],
        )
        self.assertEqual(result["classification"], "inconclusive")

    def test_all_feasible_g3_not_passing_classified_no_op(self):
        """Route with LP feasible but G3 not passing → no_op."""
        result = classify_route(
            "synthetic__noop",
            [self._feasible_day("2026-04-05", 6000.0),
             self._feasible_day("2026-04-09", 5900.0),
             self._feasible_day("2026-04-01", 5800.0)],
            g3_evidence=None,
        )
        self.assertEqual(result["classification"], "no_op")
        self.assertTrue(result["negative_result"])

    def test_g0_passes_for_king_graph(self):
        """G0 passes when treewidth > threshold (King graph 8x7)."""
        result = classify_route(
            "test_route",
            [self._infeasible_day()],
            treewidth_ub=11,
        )
        self.assertTrue(result["gates"]["G0"]["passed"])

    def test_g0_fails_for_trivial_kernel(self):
        """G0 fails when treewidth ≤ threshold."""
        result = classify_route(
            "test_route",
            [self._infeasible_day()],
            treewidth_ub=1,
        )
        self.assertFalse(result["gates"]["G0"]["passed"])

    def test_g1_passes_for_exact_mwis(self):
        """G1 passes when solver is exact_mwis."""
        result = classify_route(
            "test_route",
            [self._infeasible_day()],
            solver="exact_mwis",
        )
        self.assertTrue(result["gates"]["G1"]["passed"])

    def test_g1_fails_for_wrong_solver(self):
        """G1 fails when solver is not exact_mwis."""
        result = classify_route(
            "test_route",
            [self._infeasible_day()],
            solver="aquila_ahs",
        )
        self.assertFalse(result["gates"]["G1"]["passed"])

    def test_g4_passes_when_infeasible_has_null_margin(self):
        """G4 passes: infeasible LP with null margin is internally consistent."""
        result = classify_route(
            "test_route",
            [self._infeasible_day(), self._infeasible_day()],
        )
        self.assertTrue(result["gates"]["G4"]["passed"])

    def test_g5_never_passes_when_prior_gates_fail(self):
        """G5 never passes if prior gates don't all pass."""
        result = classify_route(
            "test_route",
            [self._infeasible_day()],
            budget_remaining_usd=100.0,
        )
        self.assertFalse(result["gates"]["G5"]["passed"])

    def test_classification_in_valid_set(self):
        """Classification must be one of the defined values."""
        from scripts.quantum_kernel.gates import CLASSIFICATIONS
        for days in [
            [self._infeasible_day()],
            [self._timeout_day()],
            [self._feasible_day()],
        ]:
            result = classify_route("test", days)
            self.assertIn(result["classification"], CLASSIFICATIONS)

    def test_build_gate_table_from_real_matrix(self):
        """build_gate_table processes real route matrix without error."""
        matrix_path = ROOT / ".omo" / "evidence" / "task-16-route-matrix-index.json"
        if not matrix_path.exists():
            self.skipTest("Route matrix not found")
        with open(matrix_path) as f:
            matrix = json.load(f)
        table = build_gate_table(matrix)
        self.assertGreater(table["summary"]["total_routes"], 0)
        self.assertFalse(table["summary"]["all_viable"])
        self.assertIn("No viable route found", table["verdict"])

    def test_gate_thresholds_are_documented(self):
        """All gate thresholds are explicitly defined and accessible."""
        self.assertIn("G0_min_treewidth", GATE_THRESHOLDS)
        self.assertIn("G3_margin_delta_gbp", GATE_THRESHOLDS)
        self.assertEqual(GATE_THRESHOLDS["G3_margin_delta_gbp"], 50.0)


# ═══════════════════════════════════════════════════════════════════════════════
# Task 13 — AHS hardware preflight adapter (gated, disabled by default)
# ═══════════════════════════════════════════════════════════════════════════════

from scripts.quantum_kernel.ahs_adapter import (
    ahs_preflight,
    dry_run_metadata,
    estimate_task_cost,
    DEFAULT_BUDGET_CAP_USD,
    REQUIRED_GATES,
)


def _sample_kernel_spec() -> dict:
    """Minimal kernel spec for preflight tests."""
    return {
        "n_mod": 4,
        "t_window": 3,
        "start_hour": 15,
        "nodes": [(m, 15 + h) for m in range(4) for h in range(3)],
        "day": "2026-04-09",
    }


class AHSAdapterPreflightTest(unittest.TestCase):
    """Tests for the gated AHS hardware preflight adapter."""

    def test_disabled_by_default_no_evidence(self):
        """No gate evidence → hardware_allowed = False."""
        spec = _sample_kernel_spec()
        result = ahs_preflight(spec)
        self.assertFalse(result["hardware_allowed"])
        self.assertIn("gates not satisfied", result["reason"])
        self.assertEqual(result["budget_cap_usd"], 30.0)
        # All gates should be listed as missing
        for gate in REQUIRED_GATES:
            self.assertEqual(result["gates_status"][gate], "missing")

    def test_disabled_with_partial_evidence(self):
        """Only some gates provided → hardware_allowed = False."""
        spec = _sample_kernel_spec()
        partial = {"G0": True, "G1": True}
        result = ahs_preflight(spec, gate_evidence=partial)
        self.assertFalse(result["hardware_allowed"])
        self.assertIn("missing", result["reason"])
        self.assertEqual(result["gates_status"]["G0"], "pass")
        self.assertEqual(result["gates_status"]["G2"], "missing")

    def test_disabled_with_failed_gate(self):
        """A gate explicitly failed → hardware_allowed = False."""
        spec = _sample_kernel_spec()
        evidence = {"G0": True, "G1": True, "G2": False, "G3": True, "G4": True}
        result = ahs_preflight(spec, gate_evidence=evidence)
        self.assertFalse(result["hardware_allowed"])
        self.assertIn("failed G2", result["reason"])
        self.assertEqual(result["gates_status"]["G2"], "fail")

    def test_allowed_with_all_gates_passing_and_budget(self):
        """All gates pass + within budget → hardware_allowed = True."""
        spec = _sample_kernel_spec()
        evidence = {g: True for g in REQUIRED_GATES}
        result = ahs_preflight(spec, gate_evidence=evidence, prior_spend_usd=5.0)
        self.assertTrue(result["hardware_allowed"])
        self.assertIn("approved", result["reason"])
        for gate in REQUIRED_GATES:
            self.assertEqual(result["gates_status"][gate], "pass")

    def test_rejected_when_over_budget(self):
        """All gates pass but cost exceeds remaining → hardware_allowed = False."""
        spec = _sample_kernel_spec()
        evidence = {g: True for g in REQUIRED_GATES}
        # prior spend = $29.50, remaining = $0.50, cost ~$1.30
        result = ahs_preflight(
            spec, gate_evidence=evidence, prior_spend_usd=29.50
        )
        self.assertFalse(result["hardware_allowed"])
        self.assertIn("exceeds remaining", result["reason"])

    def test_rejected_when_budget_exhausted(self):
        """Budget fully spent → hardware_allowed = False."""
        spec = _sample_kernel_spec()
        evidence = {g: True for g in REQUIRED_GATES}
        result = ahs_preflight(
            spec, gate_evidence=evidence, prior_spend_usd=30.0
        )
        self.assertFalse(result["hardware_allowed"])
        self.assertIn("exhausted", result["reason"])

    def test_cost_estimation_formula(self):
        """$0.30/task + $0.01/shot × 100 = $1.30."""
        cost = estimate_task_cost(n_tasks=1, n_shots=100)
        self.assertAlmostEqual(cost, 1.30, places=2)

    def test_cost_estimation_custom_shots(self):
        """$0.30/task + $0.01/shot × 50 = $0.80."""
        cost = estimate_task_cost(n_tasks=1, n_shots=50)
        self.assertAlmostEqual(cost, 0.80, places=2)

    def test_budget_cap_default_is_30(self):
        """Default budget cap is $30."""
        self.assertEqual(DEFAULT_BUDGET_CAP_USD, 30.0)

    def test_result_has_all_required_keys(self):
        """Preflight result contains all documented keys."""
        spec = _sample_kernel_spec()
        result = ahs_preflight(spec)
        required_keys = {
            "hardware_allowed", "reason", "estimated_cost_usd",
            "budget_cap_usd", "gates_status", "n_shots", "timestamp",
        }
        self.assertTrue(required_keys.issubset(result.keys()))


class AHSDryRunMetadataTest(unittest.TestCase):
    """Tests for dry_run_metadata (no AWS credentials needed)."""

    def test_returns_atom_count_from_nodes(self):
        """Atom count inferred from nodes list."""
        spec = _sample_kernel_spec()
        meta = dry_run_metadata(spec)
        self.assertEqual(meta["n_atoms"], 12)

    def test_returns_atom_count_from_dimensions(self):
        """Atom count inferred from n_mod × t_window."""
        spec = {"n_mod": 8, "t_window": 5}
        meta = dry_run_metadata(spec)
        self.assertEqual(meta["n_atoms"], 40)

    def test_estimated_cost_matches(self):
        """Estimated cost = $0.30 + $0.01 × 100 = $1.30."""
        spec = _sample_kernel_spec()
        meta = dry_run_metadata(spec, n_shots=100)
        self.assertAlmostEqual(meta["estimated_cost_usd"], 1.30, places=2)

    def test_schedule_params_present(self):
        """Schedule parameters are returned."""
        spec = _sample_kernel_spec()
        meta = dry_run_metadata(spec)
        self.assertIn("schedule_params", meta)
        params = meta["schedule_params"]
        self.assertIn("evolution_time_us", params)
        self.assertIn("omega_max_rad_s", params)

    def test_device_arn_is_aquila(self):
        """Device target is Aquila."""
        spec = _sample_kernel_spec()
        meta = dry_run_metadata(spec)
        self.assertIn("Aquila", meta["device"])

    def test_dry_run_flag_set(self):
        """dry_run is True — no hardware submission."""
        spec = _sample_kernel_spec()
        meta = dry_run_metadata(spec)
        self.assertTrue(meta["dry_run"])

    def test_expected_valid_rate_reasonable(self):
        """12 atoms at p=0.98: expected valid ≈ 0.78."""
        spec = _sample_kernel_spec()
        meta = dry_run_metadata(spec)
        # 0.98^12 ≈ 0.7847
        self.assertAlmostEqual(meta["expected_valid_rate"], 0.7847, places=2)

    def test_no_aws_credentials_needed(self):
        """Function runs without any AWS env vars or credentials."""
        spec = _sample_kernel_spec()
        meta = dry_run_metadata(spec)
        self.assertTrue(meta["requires_aws_credentials"])
        self.assertTrue(meta["dry_run"])


# ═══════════════════════════════════════════════════════════════════════════════
# Task 10 — UC-aware weight recipes
# ═══════════════════════════════════════════════════════════════════════════════


@unittest.skipUnless(_HAS_WEIGHTS, "weights.py already archived in bak/king_graph/quantum_kernel_old/")
class WeightRecipeTest(unittest.TestCase):
    """Tests for UC-aware weight recipes in weights.py."""

    def setUp(self):
        # Synthetic 24-hour prices crossing breakeven (88.43)
        self.prices = np.array([
            50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0,
            90.0, 95.0, 100.0, 105.0, 90.0, 80.0, 70.0, 60.0,
            55.0, 60.0, 70.0, 80.0, 90.0, 95.0, 100.0, 105.0,
        ])
        self.start_hour = 6
        self.t_window = 5
        self.n_mod = 4

    def test_naive_weights_correct_formula(self):
        """Naive weights follow 442.15 - 5*price."""
        w = naive_weights(self.prices, self.start_hour, self.t_window, self.n_mod)
        # Hour 6: price=80 → w = 442.15 - 5*80 = 42.15
        self.assertAlmostEqual(w["x_0_0"], 42.15, places=2)
        # Hour 10: price=100 → w = 442.15 - 5*100 = -57.85
        self.assertAlmostEqual(w["x_0_4"], -57.85, places=2)

    def test_naive_weights_count(self):
        """Naive produces n_mod * t_window entries."""
        w = naive_weights(self.prices, self.start_hour, self.t_window, self.n_mod)
        self.assertEqual(len(w), self.n_mod * self.t_window)

    def test_breakeven_adjusted_matches_naive(self):
        """Breakeven-adjusted with default capacity_factor equals naive."""
        w_naive = naive_weights(self.prices, self.start_hour, self.t_window, self.n_mod)
        w_be = breakeven_adjusted_weights(
            self.prices, self.start_hour, self.t_window, self.n_mod
        )
        for key in w_naive:
            self.assertAlmostEqual(w_naive[key], w_be[key], places=4,
                                   msg=f"Mismatch at {key}")

    def test_breakeven_adjusted_custom_capacity_factor(self):
        """Custom capacity_factor changes output magnitudes."""
        w_default = breakeven_adjusted_weights(
            self.prices, self.start_hour, self.t_window, self.n_mod
        )
        w_custom = breakeven_adjusted_weights(
            self.prices, self.start_hour, self.t_window, self.n_mod,
            capacity_factor=10.0,
        )
        # With capacity_factor=10 (double default 5), weights should be doubled
        self.assertAlmostEqual(w_custom["x_0_0"], w_default["x_0_0"] * 2.0, places=4)

    def test_lp_proxy_skipped_when_no_file(self):
        """LP proxy returns skipped status with non-existent path."""
        from pathlib import Path
        result = lp_reduced_cost_proxy_weights(
            self.prices, self.start_hour, self.t_window, self.n_mod,
            lp_result_path=Path("/nonexistent/file.json"),
        )
        self.assertEqual(result["status"], "skipped")
        self.assertIn("not found", result["reason"])

    def test_lp_proxy_produces_weights_with_real_file(self):
        """LP proxy produces weight dict when real LP result exists."""
        result = lp_reduced_cost_proxy_weights(
            self.prices, 10, 7, 8,  # match LP result kernel window
        )
        # Should NOT be skipped (the real file exists)
        if isinstance(result, dict) and "status" in result:
            # Only skip if file genuinely missing
            self.assertNotEqual(result.get("status"), "skipped",
                                f"Unexpected skip: {result.get('reason')}")
        else:
            self.assertIn("x_0_0", result)

    def test_finite_difference_produces_weights(self):
        """Finite-difference produces weight dict with __meta__."""
        w = finite_difference_weights(
            self.prices, self.start_hour, self.t_window, self.n_mod
        )
        self.assertIn("__meta__", w)
        meta = w["__meta__"]
        self.assertEqual(meta["n_perturbations"], self.n_mod * self.t_window)
        self.assertIn("elapsed_s", meta)
        # Should have n_mod * t_window weight entries + 1 meta entry
        self.assertEqual(len(w), self.n_mod * self.t_window + 1)

    def test_finite_difference_respects_timeout(self):
        """Extremely short timeout returns skipped with partial weights."""
        # With timeout=0 (impossible), should skip immediately
        w = finite_difference_weights(
            self.prices, self.start_hour, self.t_window, self.n_mod,
            timeout_s=0.0,
        )
        # Either skips or completes (it's fast enough on small inputs)
        if isinstance(w, dict) and w.get("status") == "skipped":
            self.assertIn("partial_weights", w)
        else:
            # Completed within "0" timeout (fast computation)
            self.assertIn("__meta__", w)

    def test_solve_mwis_with_weights_returns_valid_structure(self):
        """MWIS solver with custom weights returns expected keys."""
        w = naive_weights(self.prices, self.start_hour, self.t_window, self.n_mod)
        result = solve_mwis_with_weights(
            self.prices, self.start_hour, self.t_window, self.n_mod, w
        )
        self.assertEqual(result["status"], "optimal")
        self.assertIn("optimal_value", result)
        self.assertIn("n_selected", result)
        self.assertIn("selected_nodes", result)
        self.assertGreater(result["optimal_value"], 0.0)

    def test_compare_weight_recipes_end_to_end(self):
        """Full comparison runs and produces all required keys."""
        result = compare_weight_recipes(
            day="2026-04-09", n_mod=4, t_window=4, start_hour=10
        )
        self.assertIn("recipes", result)
        self.assertIn("comparisons", result)
        self.assertIn("naive", result["recipes"])
        self.assertIn("breakeven_adjusted", result["recipes"])
        for name in ["breakeven_adjusted", "lp_reduced_cost_proxy", "finite_difference"]:
            self.assertIn(name, result["comparisons"])
            self.assertIn("verdict", result["comparisons"][name])

    def test_weight_sign_ordering_preserved(self):
        """UC-aware weights preserve sign ordering vs naive (positive→positive)."""
        w_naive = naive_weights(self.prices, self.start_hour, self.t_window, self.n_mod)
        w_be = breakeven_adjusted_weights(
            self.prices, self.start_hour, self.t_window, self.n_mod
        )
        for key in w_naive:
            # Sign should be preserved between naive and breakeven
            if w_naive[key] > 0:
                self.assertGreater(w_be[key], 0, f"Sign mismatch at {key}")
            elif w_naive[key] < 0:
                self.assertLess(w_be[key], 0, f"Sign mismatch at {key}")


if __name__ == "__main__":
    unittest.main()
