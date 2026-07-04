#!/usr/bin/env python3
"""Move/excitation kernel quick test for UC active-space refinement.

This module deliberately does **not** build another raw commitment-bit kernel.
It starts from a complete reference commitment and constructs an effective
kernel whose nodes are conservative local moves:

    turn one EL module-hour OFF and another EL module-hour ON

for the same physical module.  The move preserves total EL module-hours, so it
does not immediately destroy the H2 contract the way raw sparse kernels did.

The first scoring model is intentionally lightweight: price-savings proxy only.
It is a screening test for whether a non-empty, non-trivial move space exists;
full LP/MILP re-dispatch is a later validation layer, not hidden in this quick
probe.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, TypeAlias

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
PACKAGE = ROOT / "q100_green_h2_commitment_v1"
for path in (ROOT, OUR_WORK, PACKAGE / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.quantum_kernel.repair import DATA_Q192, lp_repair, setup_case_for_day, summarize_lp

PRICES_DIR = PACKAGE / "april_quantum_handoff" / "prices"
DEFAULT_REFERENCE = THIS_DIR / "results" / "repair_mid_lp_8x7_all_on_periphery.json"
DEFAULT_OUTPUT = THIS_DIR / "results" / "effective_kernel_mid_pairswap.json"
DEFAULT_TARGET_ON_HOURS = 80

N_EL = 6
T_HOURS = 24
EL_POWER_MW = 5.0
EL_RATE_KG_PER_MWH = 18.5
DEFAULT_CONTRACT_KG = 4500.0


def kg_per_module_hour(
    *,
    el_power_mw: float = EL_POWER_MW,
    el_rate_kg_per_mwh: float = EL_RATE_KG_PER_MWH,
) -> float:
    """H2 produced by one fully dispatched EL module-hour.

    This is a physical conversion, not a tuning parameter: MW × kg/MWh = kg.
    """

    return float(el_power_mw * el_rate_kg_per_mwh)


def min_module_hours_for_contract(
    *,
    contract_kg: float = DEFAULT_CONTRACT_KG,
    el_power_mw: float = EL_POWER_MW,
    el_rate_kg_per_mwh: float = EL_RATE_KG_PER_MWH,
) -> int:
    """Absolute EL module-hour floor implied by the H2 delivery contract."""

    return int(np.ceil(contract_kg / kg_per_module_hour(el_power_mw=el_power_mw, el_rate_kg_per_mwh=el_rate_kg_per_mwh)))


@dataclass(frozen=True)
class Slot:
    """One physical electrolyser module-hour commitment slot."""

    module: int
    hour: int

    @property
    def key(self) -> str:
        return f"u_EL_{self.module}_{self.hour}"

    @property
    def label(self) -> str:
        return f"el{self.module}_h{self.hour}"


@dataclass(frozen=True)
class PairSwapMove:
    """Effective kernel variable: one conservative same-module pair swap."""

    move_id: str
    off_slot: Slot
    on_slot: Slot
    weight: float
    price_off: float
    price_on: float
    dual_score: float | None = None

    @property
    def touched_slots(self) -> set[Slot]:
        return {self.off_slot, self.on_slot}

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "move_id": self.move_id,
            "off_slot": asdict(self.off_slot),
            "on_slot": asdict(self.on_slot),
            "weight": self.weight,
            "price_off": self.price_off,
            "price_on": self.price_on,
        }
        if self.dual_score is not None:
            d["dual_score"] = self.dual_score
        return d


@dataclass(frozen=True)
class DeleteMove:
    """Non-conservative excitation: turn one committed EL module-hour OFF."""

    move_id: str
    slot: Slot
    weight: float
    price: float
    dual_score: float | None = None

    @property
    def touched_slots(self) -> set[Slot]:
        return {self.slot}

    @property
    def on_slot(self) -> None:
        return None

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "move_id": self.move_id,
            "move_type": "delete",
            "slot": asdict(self.slot),
            "weight": self.weight,
            "price": self.price,
            "rationale": "avoided EL electricity purchase cost for one physical module-hour",
        }
        if self.dual_score is not None:
            d["dual_score"] = self.dual_score
        return d


@dataclass(frozen=True)
class InsertMove:
    """Non-conservative excitation: turn one available EL module-hour ON."""

    move_id: str
    slot: Slot
    weight: float
    price: float
    dual_score: float | None = None

    @property
    def touched_slots(self) -> set[Slot]:
        return {self.slot}

    @property
    def on_slot(self) -> Slot:
        return self.slot

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "move_id": self.move_id,
            "move_type": "insert",
            "slot": asdict(self.slot),
            "weight": self.weight,
            "price": self.price,
            "rationale": "negative incurred EL electricity purchase cost for one physical module-hour",
        }
        if self.dual_score is not None:
            d["dual_score"] = self.dual_score
        return d


AnyMove: TypeAlias = PairSwapMove | DeleteMove | InsertMove


def load_reference_sample(path: str | Path = DEFAULT_REFERENCE) -> dict[str, int]:
    """Load a complete commitment sample from a repair artifact."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    sample = payload.get("commitment", {}).get("sample")
    if not isinstance(sample, dict):
        raise ValueError(f"reference artifact has no commitment.sample: {path}")
    return {str(k): int(v) for k, v in sample.items()}


def empty_reference_sample() -> dict[str, int]:
    sample: dict[str, int] = {}
    for module in range(N_EL):
        for hour in range(T_HOURS):
            sample[f"u_EL_{module}_{hour}"] = 0
    for fc in range(2):
        for hour in range(T_HOURS):
            sample[f"u_FC_{fc}_{hour}"] = 0
    return sample


def build_cheapest_fill_reference(prices: list[float], target_on_hours: int) -> dict[str, int]:
    sample = empty_reference_sample()
    slots = [(prices[hour], module, hour) for module in range(N_EL) for hour in range(T_HOURS)]
    for _, module, hour in sorted(slots)[:target_on_hours]:
        sample[f"u_EL_{module}_{hour}"] = 1
    return sample


def build_price_threshold_fill_reference(
    prices: list[float],
    target_on_hours: int,
    threshold: float = 88.43,
) -> dict[str, int]:
    sample = empty_reference_sample()
    slots = [(prices[hour], module, hour) for module in range(N_EL) for hour in range(T_HOURS)]
    below_threshold = [(price, module, hour) for price, module, hour in slots if price < threshold]
    selected = sorted(below_threshold)
    if len(selected) < target_on_hours:
        selected_keys = {(module, hour) for _, module, hour in selected}
        remainder = [slot for slot in sorted(slots) if (slot[1], slot[2]) not in selected_keys]
        selected.extend(remainder[: target_on_hours - len(selected)])
    for _, module, hour in selected[:target_on_hours]:
        sample[f"u_EL_{module}_{hour}"] = 1
    return sample


def build_chronological_fill_reference(target_on_hours: int) -> dict[str, int]:
    sample = empty_reference_sample()
    count = 0
    for hour in range(T_HOURS):
        for module in range(N_EL):
            if count >= target_on_hours:
                return sample
            sample[f"u_EL_{module}_{hour}"] = 1
            count += 1
    return sample


def build_reference_sample(
    policy: str,
    prices: list[float],
    *,
    reference_path: str | Path = DEFAULT_REFERENCE,
    target_on_hours: int = DEFAULT_TARGET_ON_HOURS,
    threshold: float = 88.43,
) -> dict[str, int]:
    if policy == "artifact":
        return load_reference_sample(reference_path)
    if policy == "cheapest_fill":
        return build_cheapest_fill_reference(prices, target_on_hours)
    if policy == "price_threshold_fill":
        return build_price_threshold_fill_reference(prices, target_on_hours, threshold=threshold)
    if policy == "chronological_fill":
        return build_chronological_fill_reference(target_on_hours)
    raise ValueError(f"unknown reference policy: {policy}")


def load_prices_for_day(day: str) -> list[float]:
    """Load hourly N2EX prices for a representative day."""

    price_file = PRICES_DIR / f"prices_n2ex_{day}.csv"
    if not price_file.exists():
        raise FileNotFoundError(f"price file not found: {price_file}")
    prices = [0.0] * T_HOURS
    with price_file.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            prices[int(row["hour"])] = float(row["price_gbp_per_mwh"])
    return prices


def _slot_value(sample: dict[str, int], slot: Slot) -> int:
    return int(sample.get(slot.key, 0))


def reference_summary(sample: dict[str, int]) -> dict[str, Any]:
    """Summarise EL commitment structure in the reference schedule."""

    on_by_hour = []
    for hour in range(T_HOURS):
        on_by_hour.append(sum(_slot_value(sample, Slot(module, hour)) for module in range(N_EL)))
    return {
        "n_el_on": int(sum(on_by_hour)),
        "on_by_hour": on_by_hour,
        "off_slots": int(N_EL * T_HOURS - sum(on_by_hour)),
    }


def move_on_hour(move: AnyMove) -> int | None:
    """Hour whose post-solve ON-count increases if this move is applied."""

    if isinstance(move, PairSwapMove):
        return move.on_slot.hour
    if isinstance(move, InsertMove):
        return move.slot.hour
    return None


def move_off_hour(move: AnyMove) -> int | None:
    """Hour whose post-solve ON-count decreases if this move is applied."""

    if isinstance(move, PairSwapMove):
        return move.off_slot.hour
    if isinstance(move, DeleteMove):
        return move.slot.hour
    return None


def count_el_on(sample: dict[str, int]) -> int:
    return int(sum(value for key, value in sample.items() if key.startswith("u_EL_")))


def generate_pair_swap_moves(
    sample: dict[str, int],
    prices: list[float],
    *,
    max_off_per_module: int = 8,
    max_on_per_module: int = 8,
    min_weight: float = 0.0,
    max_on_per_hour: int | None = None,
) -> list[PairSwapMove]:
    """Generate same-module ON→OFF / OFF→ON pair swaps.

    A move is positive when it turns off an expensive ON hour and turns on a
    cheaper OFF hour.  The proxy weight is the avoided electricity purchase cost
    for one EL module at 5 MW for one hour.
    """

    moves: list[PairSwapMove] = []
    on_by_hour = reference_summary(sample)["on_by_hour"]
    for module in range(N_EL):
        on_slots = [Slot(module, h) for h in range(T_HOURS) if _slot_value(sample, Slot(module, h))]
        off_slots = [Slot(module, h) for h in range(T_HOURS) if not _slot_value(sample, Slot(module, h))]

        on_slots = sorted(on_slots, key=lambda s: prices[s.hour], reverse=True)[:max_off_per_module]
        off_slots = sorted(off_slots, key=lambda s: prices[s.hour])[:max_on_per_module]

        for off_from in on_slots:
            for on_to in off_slots:
                if off_from.hour == on_to.hour:
                    continue
                if max_on_per_hour is not None and on_by_hour[on_to.hour] >= max_on_per_hour:
                    continue
                weight = EL_POWER_MW * (prices[off_from.hour] - prices[on_to.hour])
                if weight <= min_weight:
                    continue
                move_id = f"m{module}_off{off_from.hour}_on{on_to.hour}"
                moves.append(
                    PairSwapMove(
                        move_id=move_id,
                        off_slot=off_from,
                        on_slot=on_to,
                        weight=float(weight),
                        price_off=float(prices[off_from.hour]),
                        price_on=float(prices[on_to.hour]),
                    )
                )
    return moves


def generate_delete_moves(
    sample: dict[str, int],
    prices: list[float],
    *,
    contract_kg: float = DEFAULT_CONTRACT_KG,
    min_weight: float = 0.0,
) -> list[DeleteMove]:
    """Generate delete moves admitted by the physical H2 contract floor.

    A delete is eligible only when at least one module-hour above the absolute
    contract floor exists.  The floor is derived from kg/MWh × MW, so it is not
    a tuned sparsity parameter.
    """

    current_on = count_el_on(sample)
    min_hours = min_module_hours_for_contract(contract_kg=contract_kg)
    if current_on <= min_hours:
        return []
    moves: list[DeleteMove] = []
    for module in range(N_EL):
        for hour in range(T_HOURS):
            slot = Slot(module, hour)
            if not _slot_value(sample, slot):
                continue
            weight = EL_POWER_MW * prices[hour]
            if weight <= min_weight:
                continue
            moves.append(
                DeleteMove(
                    move_id=f"del_m{module}_h{hour}",
                    slot=slot,
                    weight=float(weight),
                    price=float(prices[hour]),
                )
            )
    return sorted(moves, key=lambda m: m.weight, reverse=True)[: current_on - min_hours]


def generate_insert_moves(
    sample: dict[str, int],
    prices: list[float],
    *,
    max_on_per_hour: int = N_EL,
) -> list[InsertMove]:
    """Generate insert moves bounded by the physical module count per hour.

    Insert weights are negative under the price-only proxy because they incur
    electricity cost.  They are still useful once combined with contract repair
    or dual/shadow-price scoring.
    """

    on_by_hour = reference_summary(sample)["on_by_hour"]
    moves: list[InsertMove] = []
    for module in range(N_EL):
        for hour in range(T_HOURS):
            if on_by_hour[hour] >= max_on_per_hour:
                continue
            slot = Slot(module, hour)
            if _slot_value(sample, slot):
                continue
            moves.append(
                InsertMove(
                    move_id=f"ins_m{module}_h{hour}",
                    slot=slot,
                    weight=float(-EL_POWER_MW * prices[hour]),
                    price=float(prices[hour]),
                )
            )
    return sorted(moves, key=lambda m: m.weight, reverse=True)


def moves_conflict(a: AnyMove, b: AnyMove) -> bool:
    """Return True when two moves cannot be applied together."""

    if a.touched_slots & b.touched_slots:
        return True
    return False


def build_move_conflict_graph(moves: Iterable[AnyMove]) -> nx.Graph:
    """Build an MWIS graph where nodes are effective pair-swap moves."""

    move_list = list(moves)
    graph = nx.Graph()
    by_id = {m.move_id: m for m in move_list}
    for move in move_list:
        graph.add_node(move.move_id, weight=move.dual_score if move.dual_score is not None else move.weight, move=move)
    for i, left in enumerate(move_list):
        for right in move_list[i + 1 :]:
            if moves_conflict(left, right):
                graph.add_edge(left.move_id, right.move_id)
    graph.graph["moves_by_id"] = by_id
    return graph


def solve_exact_mwis_graph(
    graph: nx.Graph,
    *,
    time_limit_s: float = 30.0,
    reference_on_by_hour: list[int] | None = None,
    max_on_per_hour: int | None = None,
) -> dict[str, Any]:
    """Solve MWIS on the move-conflict graph exactly via HiGHS MILP."""

    nodes = list(graph.nodes())
    weights = np.array([float(graph.nodes[n].get("weight", 0.0)) for n in nodes])
    if not nodes:
        return {"status": "empty", "objective": 0.0, "selected_moves": [], "n_selected": 0}

    idx = {node: i for i, node in enumerate(nodes)}
    edges = list(graph.edges())
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    ub: list[float] = []
    if edges:
        for row, (u, v) in enumerate(edges):
            rows.extend([row, row])
            cols.extend([idx[u], idx[v]])
            data.extend([1.0, 1.0])
            ub.append(1.0)
    if reference_on_by_hour is not None and max_on_per_hour is not None:
        row = len(ub)
        for hour in range(T_HOURS):
            target_nodes = [
                node
                for node in nodes
                if move_on_hour(graph.nodes[node]["move"]) == hour
            ]
            source_nodes = [
                node
                for node in nodes
                if move_off_hour(graph.nodes[node]["move"]) == hour
            ]
            if not target_nodes and not source_nodes:
                continue
            # Post-move count constraint:
            # reference_on + inserts_or_swap_targets - deletes_or_swap_sources <= cap.
            for node in target_nodes:
                rows.append(row)
                cols.append(idx[node])
                data.append(1.0)
            for node in source_nodes:
                rows.append(row)
                cols.append(idx[node])
                data.append(-1.0)
            ub.append(float(max_on_per_hour - reference_on_by_hour[hour]))
            row += 1
    if ub:
        A = coo_matrix((data, (rows, cols)), shape=(len(ub), len(nodes))).tocsr()
        constraints = LinearConstraint(A, -np.inf, np.array(ub))
    else:
        constraints = None

    kwargs: dict[str, Any] = {
        "c": -weights,
        "bounds": Bounds(np.zeros(len(nodes)), np.ones(len(nodes))),
        "integrality": np.ones(len(nodes)),
        "options": {"time_limit": time_limit_s, "threads": 2},
    }
    if constraints is not None:
        kwargs["constraints"] = constraints

    result = milp(**kwargs)
    if result.x is None:
        return {
            "status": "error",
            "message": str(result.message),
            "objective": None,
            "selected_moves": [],
            "n_selected": 0,
        }
    selected = [nodes[i] for i, value in enumerate(result.x) if round(float(value)) == 1]
    objective = float(sum(graph.nodes[n]["weight"] for n in selected))
    return {
        "status": "optimal" if result.success else "nonoptimal",
        "message": str(result.message),
        "objective": objective,
        "selected_moves": selected,
        "n_selected": len(selected),
    }


def greedy_move_solution(graph: nx.Graph) -> dict[str, Any]:
    selected: list[str] = []
    blocked: set[str] = set()
    for node in sorted(graph.nodes(), key=lambda n: graph.nodes[n].get("weight", 0.0), reverse=True):
        if node in blocked:
            continue
        selected.append(node)
        blocked.update(graph.neighbors(node))
    objective = float(sum(graph.nodes[n].get("weight", 0.0) for n in selected))
    return {"objective": objective, "selected_moves": selected, "n_selected": len(selected)}


def graph_difficulty_metrics(graph: nx.Graph, exact: dict[str, Any]) -> dict[str, Any]:
    greedy = greedy_move_solution(graph)
    exact_obj = exact.get("objective") or 0.0
    greedy_gap = None if abs(exact_obj) < 1e-12 else (exact_obj - greedy["objective"]) / abs(exact_obj) * 100.0
    components = list(nx.connected_components(graph))
    return {
        "n_connected_components": len(components),
        "largest_component_size": max((len(c) for c in components), default=0),
        "max_degree": max((degree for _, degree in graph.degree()), default=0),
        "avg_degree": float(sum(dict(graph.degree()).values()) / graph.number_of_nodes()) if graph.number_of_nodes() else 0.0,
        "greedy_objective": greedy["objective"],
        "greedy_n_selected": greedy["n_selected"],
        "greedy_gap_pct": greedy_gap,
    }


def hourly_load_analysis(
    before: dict[str, int],
    after: dict[str, int],
    *,
    max_on_per_hour: int,
) -> dict[str, Any]:
    before_counts = reference_summary(before)["on_by_hour"]
    after_counts = reference_summary(after)["on_by_hour"]
    return {
        "max_on_per_hour": int(max_on_per_hour),
        "before_on_by_hour": before_counts,
        "after_on_by_hour": after_counts,
        "before_max_on_by_hour": max(before_counts, default=0),
        "after_max_on_by_hour": max(after_counts, default=0),
        "after_cap_violating_hours": [
            hour for hour, count in enumerate(after_counts) if count > max_on_per_hour
        ],
    }


def move_type_name(move: AnyMove) -> str:
    if isinstance(move, PairSwapMove):
        return "pair_swap"
    if isinstance(move, DeleteMove):
        return "delete"
    if isinstance(move, InsertMove):
        return "insert"
    return type(move).__name__


def move_generation_summary(moves: Iterable[AnyMove]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    positive = 0
    total = 0
    for move in moves:
        total += 1
        positive += int(move.weight > 0.0)
        name = move_type_name(move)
        counts[name] = counts.get(name, 0) + 1
    return {"n_generated_moves": total, "n_generated_positive": positive, "by_type": counts}


def apply_moves(sample: dict[str, int], moves: Iterable[AnyMove]) -> dict[str, int]:
    """Apply compatible moves to a copy of a commitment sample."""

    updated = dict(sample)
    touched: set[Slot] = set()
    for move in moves:
        conflict = touched & move.touched_slots
        if conflict:
            labels = ", ".join(sorted(s.label for s in conflict))
            raise ValueError(f"incompatible move set touches slot(s): {labels}")
        touched.update(move.touched_slots)
        if isinstance(move, PairSwapMove):
            if updated.get(move.off_slot.key, 0) != 1:
                raise ValueError(f"move source is not ON: {move.off_slot.key}")
            if updated.get(move.on_slot.key, 0) != 0:
                raise ValueError(f"move target is not OFF: {move.on_slot.key}")
            updated[move.off_slot.key] = 0
            updated[move.on_slot.key] = 1
        elif isinstance(move, DeleteMove):
            if updated.get(move.slot.key, 0) != 1:
                raise ValueError(f"delete source is not ON: {move.slot.key}")
            updated[move.slot.key] = 0
        elif isinstance(move, InsertMove):
            if updated.get(move.slot.key, 0) != 0:
                raise ValueError(f"insert target is not OFF: {move.slot.key}")
            updated[move.slot.key] = 1
        else:
            raise TypeError(f"unknown move type: {type(move).__name__}")
    return updated


def proxy_el_energy_cost(sample: dict[str, int], prices: list[float]) -> float:
    """Compute EL electricity-price proxy cost for a commitment sample."""

    total = 0.0
    for module in range(N_EL):
        for hour in range(T_HOURS):
            total += _slot_value(sample, Slot(module, hour)) * EL_POWER_MW * prices[hour]
    return float(total)


def selected_move_objects(graph: nx.Graph, solve_result: dict[str, Any]) -> list[AnyMove]:
    by_id = graph.graph["moves_by_id"]
    return [by_id[move_id] for move_id in solve_result.get("selected_moves", [])]


def build_refined_sample(
    sample: dict[str, int],
    graph: nx.Graph,
    solve_result: dict[str, Any],
) -> tuple[dict[str, int], list[AnyMove]]:
    moves = selected_move_objects(graph, solve_result)
    return apply_moves(sample, moves), moves


def evaluate_sample_with_lp(day: str, sample: dict[str, int]) -> dict[str, Any]:
    started = time.perf_counter()
    setup_case_for_day(day)
    lp_result = lp_repair(DATA_Q192, sample, fix_terminal_state=False)
    return {
        "lp_status": lp_result.get("status", "unknown"),
        "diagnostics": lp_result.get("diagnostics", {}),
        "lp_summary": summarize_lp(lp_result),
        "wall_time_s": time.perf_counter() - started,
    }


def run_quick_test(
    *,
    day: str = "2026-04-09",
    reference_path: str | Path = DEFAULT_REFERENCE,
    reference_policy: str = "artifact",
    target_on_hours: int = DEFAULT_TARGET_ON_HOURS,
    threshold: float = 88.43,
    max_off_per_module: int = 8,
    max_on_per_module: int = 8,
    max_on_per_hour: int = N_EL,
    move_types: str = "pair_swap",
    top_moves: int = 80,
    run_lp: bool = False,
    scoring_model: str = "price",
    dualfield: Any = None,
) -> dict[str, Any]:
    """Run the effective move-kernel quick test and return JSON evidence."""

    started = time.perf_counter()
    prices = load_prices_for_day(day)
    sample = build_reference_sample(
        reference_policy,
        prices,
        reference_path=reference_path,
        target_on_hours=target_on_hours,
        threshold=threshold,
    )
    all_moves: list[AnyMove] = []
    if move_types in {"pair_swap", "all"}:
        all_moves.extend(
            generate_pair_swap_moves(
                sample,
                prices,
                max_off_per_module=max_off_per_module,
                max_on_per_module=max_on_per_module,
                min_weight=0.0,
            )
        )
    if move_types in {"delete_insert", "all"}:
        all_moves.extend(generate_delete_moves(sample, prices))
        all_moves.extend(generate_insert_moves(sample, prices, max_on_per_hour=max_on_per_hour))
    if move_types not in {"pair_swap", "delete_insert", "all"}:
        raise ValueError(f"unknown move_types: {move_types}")
    generation_summary = move_generation_summary(all_moves)

    # ── Dual scoring injection (Task 9): annotate moves with LP shadow-price scores ─
    scored_results: list[Any] | None = None
    price_weights: dict[str, float] = {}
    if scoring_model == "dual" and dualfield is not None:
        from dataclasses import replace as dc_replace

        from scripts.quantum_kernel.dual_scoring import score_moves

        # Preserve original price weights before replacing move instances.
        price_weights = {m.move_id: m.weight for m in all_moves}

        scored = score_moves(all_moves, dualfield)
        scored_results = scored

        dual_score_map: dict[str, float] = {s.move_id: s.dual_score for s in scored}
        all_moves = [dc_replace(m, dual_score=dual_score_map.get(m.move_id)) for m in all_moves]

    moves = sorted(all_moves, key=lambda m: m.dual_score if m.dual_score is not None else m.weight, reverse=True)[:top_moves]
    graph = build_move_conflict_graph(moves)
    ref_summary = reference_summary(sample)
    solve = solve_exact_mwis_graph(
        graph,
        reference_on_by_hour=ref_summary["on_by_hour"],
        max_on_per_hour=max_on_per_hour,
    )
    refined, selected_moves = build_refined_sample(sample, graph, solve)

    reference_cost = proxy_el_energy_cost(sample, prices)
    refined_cost = proxy_el_energy_cost(refined, prices)
    proxy_improvement = reference_cost - refined_cost
    best_single = max((m.weight for m in moves), default=0.0)

    payload: dict[str, Any] = {
        "day": day,
        "reference_path": str(reference_path),
        "reference_policy": reference_policy,
        "method": "physics_bounded_move_effective_kernel_v1",
        "scoring_model": scoring_model,
        "scoring": (
            "EL price-savings proxy plus stochastic LP repair validation"
            if run_lp
            else (
                "LP shadow-price dual scoring via pre-captured C5/C7 marginals"
                if scoring_model == "dual"
                else "EL price-savings proxy only; no LP/MILP re-dispatch in this quick probe"
            )
        ),
        "reference": ref_summary,
        "reference_parameters": {
            "target_on_hours": target_on_hours,
            "threshold": threshold,
            "threshold_rationale": (
                "LP shadow-price dual-weighted kernel derived from pre-captured sensitivity (C5/C7 marginals with pi-weighting)"
                if scoring_model == "dual"
                else "breakeven price proxy; future dual-weighted kernels should derive slot values from LP sensitivity"
            ),
            "min_module_hours_for_contract": min_module_hours_for_contract(),
            "kg_per_module_hour": kg_per_module_hour(),
        },
        "candidate_generation": {
            "max_off_per_module": max_off_per_module,
            "max_on_per_module": max_on_per_module,
            "max_on_per_hour": max_on_per_hour,
            "max_on_per_hour_rationale": "physical module-count cap applied to post-move hourly EL commitments",
            "move_types": move_types,
            **generation_summary,
            "n_used_top_moves": len(moves),
        },
        "graph": {
            "n_nodes": graph.number_of_nodes(),
            "n_edges": graph.number_of_edges(),
            "density": nx.density(graph) if graph.number_of_nodes() > 1 else 0.0,
        },
        "solve": solve,
        "difficulty": graph_difficulty_metrics(graph, solve),
        "hourly_load_analysis": hourly_load_analysis(sample, refined, max_on_per_hour=max_on_per_hour),
        "proxy_evaluation": {
            "reference_el_energy_cost_gbp": reference_cost,
            "refined_el_energy_cost_gbp": refined_cost,
            "proxy_improvement_gbp": proxy_improvement,
            "best_single_move_gbp": best_single,
            "mwises_combination_gain_over_single_gbp": proxy_improvement - best_single,
        },
        "selected_moves": [move.to_json() for move in selected_moves],
        "top_candidate_moves": [move.to_json() for move in moves[:20]],
        "diagnostics": {
            "optimistic_not_failure_claim": True,
            "next_validation_needed": (
                "Compare against additional references and add richer block/excitation move families."
                if run_lp
                else "Run dispatch/MILP re-evaluation for selected move set; add richer block/excitation move families if pair swaps are weak."
            ),
        },
        "runtime_s": time.perf_counter() - started,
    }
    if scored_results is not None:
        payload["dual_kernel"] = [
            {
                "move_id": s.move_id,
                "price_weight": price_weights.get(s.move_id, 0.0),
                "dual_score": s.dual_score,
                "sign": s.sign,
                "no_signal": s.no_signal,
            }
            for s in scored_results
        ]
    if run_lp:
        payload["lp_validation"] = evaluate_sample_with_lp(day, refined)
    else:
        payload["lp_validation"] = {
            "status": "skipped",
            "reason": "pass --run-lp to evaluate selected moves through stochastic LP repair",
        }
    return payload


def write_quick_test(output: str | Path = DEFAULT_OUTPUT, **kwargs: Any) -> dict[str, Any]:
    """Run quick test and write evidence JSON."""

    payload = run_quick_test(**kwargs)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", default="2026-04-09")
    parser.add_argument("--reference", default=str(DEFAULT_REFERENCE))
    parser.add_argument(
        "--reference-policy",
        choices=["artifact", "cheapest_fill", "price_threshold_fill", "chronological_fill"],
        default="artifact",
    )
    parser.add_argument("--target-on-hours", type=int, default=DEFAULT_TARGET_ON_HOURS)
    parser.add_argument("--threshold", type=float, default=88.43)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--max-off-per-module", type=int, default=8)
    parser.add_argument("--max-on-per-module", type=int, default=8)
    parser.add_argument("--max-on-per-hour", type=int, default=N_EL)
    parser.add_argument("--move-types", choices=["pair_swap", "delete_insert", "all"], default="pair_swap")
    parser.add_argument("--top-moves", type=int, default=80)
    parser.add_argument("--run-lp", action="store_true")
    parser.add_argument(
        "--scoring-model",
        choices=["price", "dual"],
        default="price",
        help="Scoring model: 'price' = electricity-price proxy (default, backward-compat); "
             "'dual' = LP shadow-price dual scoring from pre-captured sensitivity.",
    )
    parser.add_argument(
        "--lp-sensitivity-path",
        default=None,
        help="Path to a pre-captured LP sensitivity JSON artifact (required for --scoring-model dual).",
    )
    args = parser.parse_args(argv)

    # ── Load dual scoring sensitivity when requested ──────────────────────
    dualfield: Any = None
    if args.scoring_model == "dual":
        if not args.lp_sensitivity_path:
            print("ERROR: --lp-sensitivity-path is required when --scoring-model dual", file=sys.stderr)
            return 1
        sens_path = Path(args.lp_sensitivity_path)
        if not sens_path.exists():
            print(f"ERROR: --lp-sensitivity-path not found: {sens_path}", file=sys.stderr)
            return 1
        sens_data = json.loads(sens_path.read_text(encoding="utf-8"))
        # lp_result form expected by extract_duals: {"status": ..., "lp_sensitivity": ...}
        lp_result = {
            "status": sens_data.get("solver_status", "unknown"),
            "lp_sensitivity": sens_data.get("lp_sensitivity"),
        }
        if lp_result["status"] != "optimal" or lp_result["lp_sensitivity"] is None:
            print(f"ERROR: pre-captured sensitivity is not optimal/missing (status={lp_result['status']})", file=sys.stderr)
            return 1
        # Get scenario probabilities pi from the canonical case data.
        from quantum_energy.io import load_case

        d = load_case(DATA_Q192)
        pi = d.pi
        # Extract margin-sense duals (Task 5).
        from scripts.quantum_kernel.lp_sensitivity_capture import extract_duals

        dualfield = extract_duals(lp_result, pi)
        if dualfield.c5 is None:
            print("ERROR: extract_duals returned empty c5 (likely missing/infeasible sensitivity block)", file=sys.stderr)
            return 1

    payload = write_quick_test(
        output=args.output,
        day=args.day,
        reference_path=args.reference,
        reference_policy=args.reference_policy,
        target_on_hours=args.target_on_hours,
        threshold=args.threshold,
        max_off_per_module=args.max_off_per_module,
        max_on_per_module=args.max_on_per_module,
        max_on_per_hour=args.max_on_per_hour,
        move_types=args.move_types,
        top_moves=args.top_moves,
        run_lp=args.run_lp,
        scoring_model=args.scoring_model,
        dualfield=dualfield,
    )
    print(f"wrote {args.output}")
    print(json.dumps({
        "n_moves": payload["graph"]["n_nodes"],
        "n_selected": payload["solve"]["n_selected"],
        "scoring_model": payload["scoring_model"],
        "proxy_improvement_gbp": payload["proxy_evaluation"]["proxy_improvement_gbp"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
