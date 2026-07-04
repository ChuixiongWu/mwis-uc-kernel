"""
Classical baseline solvers for MWIS:
  - Exact: HiGHS ILP via scipy.optimize.milp
  - SA: dwave-neal SimulatedAnnealingSampler on QUBO penalty form
  - Greedy: weight-ordered greedy + local search
  - Treewidth: networkx approximation (min of min_degree / min_fill_in)
"""
import time
import numpy as np
import networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix


def solve_exact_mwis(G: nx.Graph) -> dict:
    """
    Exact MWIS via binary ILP (HiGHS):
      max  Σ w_i x_i
      s.t. x_i + x_j ≤ 1  ∀ (i,j) ∈ E
           x ∈ {0,1}^n
    """
    nodes = list(G.nodes())
    n = len(nodes)
    node_idx = {nd: i for i, nd in enumerate(nodes)}
    
    # Weights (negate for minimization)
    weights = np.array([G.nodes[nd].get("weight", 0.0) for nd in nodes])
    c = -weights  # milp minimizes, so negate for maximization
    
    # Edge constraints: x_i + x_j <= 1
    edges = list(G.edges())
    m = len(edges)
    
    if m > 0:
        row_indices = []
        col_indices = []
        data = []
        for e_idx, (u, v) in enumerate(edges):
            row_indices.extend([e_idx, e_idx])
            col_indices.extend([node_idx[u], node_idx[v]])
            data.extend([1.0, 1.0])
        
        A = csr_matrix((data, (row_indices, col_indices)), shape=(m, n))
        constraints = LinearConstraint(A, ub=np.ones(m))
    else:
        constraints = None
    
    # Variable bounds: 0 <= x_i <= 1, integer
    bounds = Bounds(lb=np.zeros(n), ub=np.ones(n))
    integrality = np.ones(n)  # all binary
    
    t0 = time.time()
    if constraints is not None:
        result = milp(c, constraints=constraints, bounds=bounds, 
                      integrality=integrality,
                      options={"time_limit": 120.0})
    else:
        result = milp(c, bounds=bounds, integrality=integrality,
                      options={"time_limit": 120.0})
    elapsed = time.time() - t0
    
    if result.success:
        solution = np.round(result.x).astype(int)
        obj_val = float(weights @ solution)
        selected = [nodes[i] for i in range(n) if solution[i] == 1]
    else:
        obj_val = None
        selected = []
    
    return {
        "optimal_value": obj_val,
        "n_selected": len(selected),
        "selected_nodes": selected,
        "runtime_s": elapsed,
        "solver_status": result.message if hasattr(result, 'message') else str(result.success),
        "success": result.success,
    }


def solve_sa_mwis(G: nx.Graph, num_reads: int = 200, num_sweeps: int = 1000,
                  seed: int = 42) -> dict:
    """
    SA via dwave-neal on QUBO/Ising penalty form:
      H = -Σ w_i x_i + U Σ_{(i,j)∈E} x_i x_j
    where U > max(|w_i|) ensures constraint satisfaction.
    
    Returns best feasible solution found.
    """
    import neal
    import dimod
    
    nodes = list(G.nodes())
    n = len(nodes)
    node_idx = {nd: i for i, nd in enumerate(nodes)}
    
    weights = {nd: G.nodes[nd].get("weight", 0.0) for nd in nodes}
    max_abs_w = max(abs(w) for w in weights.values()) if weights else 1.0
    U = max_abs_w * 2.0 + 100.0  # penalty strength
    
    # Build QUBO: Q[i,i] = -w_i; Q[i,j] = U for edges
    Q = {}
    for nd in nodes:
        i = node_idx[nd]
        Q[(i, i)] = -weights[nd]
    
    for u, v in G.edges():
        i, j = node_idx[u], node_idx[v]
        key = (min(i, j), max(i, j))
        Q[key] = Q.get(key, 0.0) + U
    
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)
    
    sampler = neal.SimulatedAnnealingSampler()
    
    t0 = time.time()
    response = sampler.sample(bqm, num_reads=num_reads, num_sweeps=num_sweeps, 
                              seed=seed)
    elapsed = time.time() - t0
    
    # Find best feasible solution (no constraint violations)
    best_val = float("-inf")
    best_selected = []
    n_feasible = 0
    
    for datum in response.data(fields=["sample", "energy"]):
        sample = datum.sample
        # Check feasibility
        selected_indices = [i for i in range(n) if sample[i] == 1]
        feasible = True
        for u, v in G.edges():
            if sample[node_idx[u]] == 1 and sample[node_idx[v]] == 1:
                feasible = False
                break
        
        if feasible:
            n_feasible += 1
            val = sum(weights[nodes[i]] for i in selected_indices)
            if val > best_val:
                best_val = val
                best_selected = [nodes[i] for i in selected_indices]
    
    return {
        "best_value": best_val if best_val > float("-inf") else None,
        "n_selected": len(best_selected),
        "selected_nodes": best_selected,
        "runtime_s": elapsed,
        "n_feasible_samples": n_feasible,
        "total_samples": num_reads,
        "penalty_U": U,
        "num_sweeps": num_sweeps,
    }


def solve_greedy_mwis(G: nx.Graph) -> dict:
    """
    Greedy MWIS: sort by weight descending, add if no conflict.
    Then local search: try swapping out one node for better neighbors.
    """
    nodes = list(G.nodes())
    weights = {nd: G.nodes[nd].get("weight", 0.0) for nd in nodes}
    
    t0 = time.time()
    
    # Sort by weight descending (skip negative weights)
    sorted_nodes = sorted(nodes, key=lambda nd: weights[nd], reverse=True)
    
    # Greedy phase
    selected = set()
    blocked = set()
    
    for nd in sorted_nodes:
        if weights[nd] <= 0:
            break  # no benefit in adding negative-weight nodes
        if nd not in blocked:
            selected.add(nd)
            blocked.add(nd)
            for neighbor in G.neighbors(nd):
                blocked.add(neighbor)
    
    # Local search: for each non-selected positive-weight node,
    # check if swapping in (removing conflicting selected nodes) improves
    for _ in range(3):  # up to 3 passes
        improved = False
        for nd in sorted_nodes:
            if nd in selected or weights[nd] <= 0:
                continue
            # What would we lose by adding nd?
            conflicts = set(G.neighbors(nd)) & selected
            gain = weights[nd] - sum(weights[c] for c in conflicts)
            if gain > 0:
                selected.add(nd)
                selected -= conflicts
                improved = True
        if not improved:
            break
    
    elapsed = time.time() - t0
    val = sum(weights[nd] for nd in selected)
    
    return {
        "value": val,
        "n_selected": len(selected),
        "selected_nodes": list(selected),
        "runtime_s": elapsed,
    }


def compute_treewidth(G: nx.Graph) -> dict:
    """
    Treewidth upper bound via networkx approximation.
    Reports min of min_degree and min_fill_in heuristics.
    """
    from networkx.algorithms.approximation import (
        treewidth_min_degree, treewidth_min_fill_in
    )
    
    t0 = time.time()
    tw_md, _ = treewidth_min_degree(G)
    t_md = time.time() - t0
    
    t0 = time.time()
    tw_mf, _ = treewidth_min_fill_in(G)
    t_mf = time.time() - t0
    
    tw_best = min(tw_md, tw_mf)
    
    return {
        "treewidth_min_degree": tw_md,
        "treewidth_min_fill_in": tw_mf,
        "treewidth_upper_bound": tw_best,
        "runtime_min_degree_s": t_md,
        "runtime_min_fill_in_s": t_mf,
    }


def decode_f1_schedule(selected_nodes: list) -> dict:
    """Decode F1 MWIS solution to a 24h schedule."""
    schedule = {}
    for nd in selected_nodes:
        parts = nd.split("_")
        module = int(parts[1])
        hour = int(parts[2])
        schedule[hour] = schedule.get(hour, [])
        schedule[hour].append(module)
    
    n_on_hours = len(schedule)
    total_modules_on = sum(len(v) for v in schedule.values())
    h2_produced = total_modules_on * 92.5  # kg
    
    return {
        "n_hours_with_activity": n_on_hours,
        "total_module_hours": total_modules_on,
        "h2_produced_kg": h2_produced,
        "schedule": {str(k): v for k, v in sorted(schedule.items())},
        "all_on_broken": total_modules_on < 24 * 6,  # less than max
    }


def decode_f2_schedule(selected_nodes: list) -> dict:
    """Decode F2 MWIS solution to a 24h schedule."""
    schedule = {}
    for nd in selected_nodes:
        parts = nd.split("_")
        hour = int(parts[1])
        count = int(parts[2])
        schedule[hour] = count
    
    total_module_hours = sum(schedule.values())
    h2_produced = total_module_hours * 92.5
    max_possible = 24 * 6
    
    # Check if all-6-on-every-hour
    all_on = all(schedule.get(t, 0) == 6 for t in range(24))
    
    return {
        "n_hours_with_activity": sum(1 for v in schedule.values() if v > 0),
        "total_module_hours": total_module_hours,
        "h2_produced_kg": h2_produced,
        "daily_contract_kg": 4500,
        "meets_contract": h2_produced >= 4500,
        "schedule": {str(k): v for k, v in sorted(schedule.items())},
        "all_on_broken": not all_on,
        "max_possible_module_hours": max_possible,
    }


def run_all_baselines(G: nx.Graph, formulation: str) -> dict:
    """Run all classical baselines on a graph."""
    print(f"  Running exact ILP...")
    exact = solve_exact_mwis(G)
    print(f"    Optimal: {exact['optimal_value']:.2f}, "
          f"selected: {exact['n_selected']}, time: {exact['runtime_s']:.3f}s")
    
    print(f"  Running SA (neal)...")
    sa = solve_sa_mwis(G)
    print(f"    Best: {sa['best_value']:.2f}, "
          f"selected: {sa['n_selected']}, time: {sa['runtime_s']:.3f}s")
    
    print(f"  Running greedy + local search...")
    greedy = solve_greedy_mwis(G)
    print(f"    Value: {greedy['value']:.2f}, "
          f"selected: {greedy['n_selected']}, time: {greedy['runtime_s']:.6f}s")
    
    print(f"  Computing treewidth...")
    tw = compute_treewidth(G)
    print(f"    UB: {tw['treewidth_upper_bound']} "
          f"(min_degree={tw['treewidth_min_degree']}, "
          f"min_fill_in={tw['treewidth_min_fill_in']})")
    
    # Compute gaps
    if exact["optimal_value"] is not None and exact["optimal_value"] != 0:
        sa_gap = abs(exact["optimal_value"] - (sa["best_value"] or 0)) / abs(exact["optimal_value"])
        greedy_gap = abs(exact["optimal_value"] - greedy["value"]) / abs(exact["optimal_value"])
    else:
        sa_gap = None
        greedy_gap = None
    
    # Decode schedule
    if formulation == "F1":
        schedule = decode_f1_schedule(exact["selected_nodes"])
    else:
        schedule = decode_f2_schedule(exact["selected_nodes"])
    
    return {
        "exact": exact,
        "sa": sa,
        "greedy": greedy,
        "treewidth": tw,
        "sa_gap": sa_gap,
        "greedy_gap": greedy_gap,
        "schedule": schedule,
    }


if __name__ == "__main__":
    from graph_build import build_f1, build_f2, load_prices, select_representative_days
    
    days = select_representative_days()
    prices = load_prices(days["low"])
    
    print("=== F1 baselines ===")
    G1 = build_f1(prices)
    r1 = run_all_baselines(G1, "F1")
    print(f"\nSchedule: {r1['schedule']}")
    
    print("\n=== F2 baselines ===")
    G2 = build_f2(prices)
    r2 = run_all_baselines(G2, "F2")
    print(f"\nSchedule: {r2['schedule']}")
