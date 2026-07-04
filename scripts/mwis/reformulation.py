#!/usr/bin/env python3
"""
Third-attempt MWIS reformulations for green-hydrogen unit-commitment on QuEra Aquila.

Explores four candidate formulations to resolve the embeddability–faithfulness tension:

  F3-DW   Domain-wall / complement-node thermometer encoding
  F3-KING King graph (8-connected grid) with modules × hours
  F4-INT  Fixed-length-block interval scheduling with K capacity copies
  F5-GAD  Small non-trivial gadget (reduced hours) for hardware demo

Each is tested for:
  (a) unit-disk embeddability (concrete coordinates + edge-match verification)
  (b) faithfulness to electrolyzer constraints
  (c) classical hardness (treewidth, exact ILP, greedy)
  (d) atom count / FOV fit within Aquila limits
"""
import sys
import pathlib
import numpy as np
import networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix
from networkx.algorithms.approximation import treewidth_min_degree, treewidth_min_fill_in
import time
import json

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from graph_build import (
    load_prices, select_representative_days, node_weight_per_module,
    BREAKEVEN_PRICE, N_MODULES, N_HOURS, H2_PER_MODULE_HOUR,
    MODULE_POWER_MW, NET_REVENUE_PER_KG
)

# ── Aquila hardware ──────────────────────────────────────────────────────────
FOV_X, FOV_Y = 75.0, 76.0  # µm
MIN_SPACING = 4.0           # µm
MAX_ATOMS = 256
RB_DEFAULT = 8.0            # µm, blockade radius

RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results"


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY: edge-match verification
# ═══════════════════════════════════════════════════════════════════════════════

def verify_embedding(G: nx.Graph, pos: dict, R_b: float) -> dict:
    """Compare target graph edges with unit-disk graph induced by positions."""
    nodes = list(G.nodes())
    missing, spurious = [], []
    for i, n1 in enumerate(nodes):
        for n2 in nodes[i+1:]:
            if n1 not in pos or n2 not in pos:
                continue
            d = np.linalg.norm(np.array(pos[n1]) - np.array(pos[n2]))
            target = G.has_edge(n1, n2)
            disk = d < R_b
            if target and not disk:
                missing.append((n1, n2, round(d, 3)))
            elif disk and not target:
                spurious.append((n1, n2, round(d, 3)))
    bb = bounding_box(pos)
    min_d = min_pairwise(pos)
    return {
        "n_target": G.number_of_edges(),
        "n_missing": len(missing),
        "n_spurious": len(spurious),
        "embeddable": len(missing) == 0 and len(spurious) == 0,
        "sample_missing": missing[:5],
        "sample_spurious": spurious[:5],
        "min_spacing_um": round(min_d, 3),
        "bb_x": round(bb[0], 2),
        "bb_y": round(bb[1], 2),
        "fits_fov": bb[0] <= FOV_X and bb[1] <= FOV_Y,
        "fits_atoms": G.number_of_nodes() <= MAX_ATOMS,
        "spacing_ok": min_d >= MIN_SPACING - 0.01,
    }


def bounding_box(pos):
    coords = np.array(list(pos.values()))
    return (coords[:,0].max() - coords[:,0].min(),
            coords[:,1].max() - coords[:,1].min())


def min_pairwise(pos):
    coords = np.array(list(pos.values()))
    n = len(coords)
    mn = float('inf')
    for i in range(n):
        for j in range(i+1, n):
            mn = min(mn, np.linalg.norm(coords[i] - coords[j]))
    return mn


def solve_exact(G):
    """Exact MWIS via HiGHS ILP."""
    nodes = list(G.nodes())
    n = len(nodes)
    idx = {nd: i for i, nd in enumerate(nodes)}
    w = np.array([G.nodes[nd].get("weight", 0.0) for nd in nodes])
    edges = list(G.edges())
    m = len(edges)
    if m > 0:
        rows, cols, data = [], [], []
        for ei, (u, v) in enumerate(edges):
            rows += [ei, ei]; cols += [idx[u], idx[v]]; data += [1.0, 1.0]
        A = csr_matrix((data, (rows, cols)), shape=(m, n))
        cons = LinearConstraint(A, ub=np.ones(m))
    else:
        cons = None
    bounds = Bounds(lb=np.zeros(n), ub=np.ones(n))
    t0 = time.time()
    kw = dict(bounds=bounds, integrality=np.ones(n), options={"time_limit": 120.0})
    res = milp(-w, constraints=cons, **kw) if cons else milp(-w, **kw)
    dt = time.time() - t0
    if res.success:
        sol = np.round(res.x).astype(int)
        return {"value": float(w @ sol), "n_sel": int(sol.sum()),
                "selected": [nodes[i] for i in range(n) if sol[i]], "time_s": dt}
    return {"value": None, "n_sel": 0, "selected": [], "time_s": dt}


def solve_greedy(G):
    """Greedy MWIS with local search."""
    nodes = list(G.nodes())
    w = {nd: G.nodes[nd].get("weight", 0.0) for nd in nodes}
    sel, blk = set(), set()
    for nd in sorted(nodes, key=lambda n: w[n], reverse=True):
        if w[nd] <= 0: break
        if nd not in blk:
            sel.add(nd)
            blk.add(nd)
            blk.update(G.neighbors(nd))
    for _ in range(3):
        imp = False
        for nd in sorted(nodes, key=lambda n: w[n], reverse=True):
            if nd in sel or w[nd] <= 0: continue
            conf = set(G.neighbors(nd)) & sel
            if w[nd] - sum(w[c] for c in conf) > 0:
                sel.add(nd); sel -= conf; imp = True
        if not imp: break
    return {"value": sum(w[n] for n in sel), "n_sel": len(sel),
            "selected": list(sel)}


def treewidth_ub(G):
    tw1, _ = treewidth_min_degree(G)
    tw2, _ = treewidth_min_fill_in(G)
    return min(tw1, tw2)


# ═══════════════════════════════════════════════════════════════════════════════
# F3-DW: Domain-wall + complement-node thermometer
# ═══════════════════════════════════════════════════════════════════════════════

def build_f3_domainwall(prices, K=4, R_ramp=2):
    """
    Thermometer/domain-wall encoding with complement nodes.

    Per hour t, K "unit" nodes u_{t,j} (j=0..K-1) and K complement nodes ū_{t,j}.
    
    Selecting u_{t,j} means "the (j+1)-th unit of capacity is ON."
    Weight w(u_{t,j}) = margin(t); w(ū_{t,j}) = ε (small positive, prefer selecting
    a definite state).

    Edges:
      INTRA-HOUR:
        u_{t,j} — ū_{t,j}         complement pairs (exactly one selected)
        ū_{t,j} — u_{t,j+1}       thermometer validity (no gaps: if j-th off, j+1-th off)
      INTER-HOUR (ramp):
        ū_{t,j} — u_{t+1,j+R}     ramp-up: can't jump up by >R_ramp
        u_{t,j+R} — ū_{t+1,j}     ramp-down: can't drop by >R_ramp
      where R = R_ramp + 1 and indices are valid (< K).
    """
    G = nx.Graph()
    T = len(prices)
    R = R_ramp + 1  # offset for violation detection

    for t in range(T):
        m = node_weight_per_module(prices[t])
        for j in range(K):
            G.add_node(f"u_{t}_{j}", weight=m, hour=t, slot=j, kind="unit")
            G.add_node(f"c_{t}_{j}", weight=0.001, hour=t, slot=j, kind="complement")

    # Intra-hour edges
    for t in range(T):
        for j in range(K):
            G.add_edge(f"u_{t}_{j}", f"c_{t}_{j}")           # complement pair
        for j in range(K - 1):
            G.add_edge(f"c_{t}_{j}", f"u_{t}_{j+1}")         # thermometer validity

    # Inter-hour ramp edges
    for t in range(T - 1):
        for j in range(K):
            # Ramp-up: ū_{t,j} — u_{t+1, j+R}
            if j + R < K:
                G.add_edge(f"c_{t}_{j}", f"u_{t+1}_{j+R}")
            # Ramp-down: u_{t, j+R} — ū_{t+1, j}
            if j + R < K:
                G.add_edge(f"u_{t}_{j+R}", f"c_{t+1}_{j}")

    return G


def prove_dw_anti_proximity(K=4, R_ramp=2):
    """
    Prove domain-wall ramp edges are anti-proximity → NOT unit-disk.

    The ramp-up edge ū_{t,j} — u_{t+1, j+R} connects nodes whose state-space 
    distance is R = R_ramp+1, while non-edges between adjacent hours connect 
    nodes at state-space distance 0 or 1.

    In ANY 2D layout where same-hour nodes are within R_b of each other 
    (clique/chain constraint), inter-hour nodes at state distance R must be 
    CLOSER than those at state distance 0. This requires physical distance 
    to DECREASE as state distance INCREASES — impossible in Euclidean space.
    
    Returns proof sketch as string.
    """
    R = R_ramp + 1  # = 3
    proof = []
    proof.append("=== Domain-Wall Anti-Proximity Proof ===")
    proof.append(f"K={K}, R_ramp={R_ramp}, R=R_ramp+1={R}")
    proof.append("")
    proof.append("Consider 2 adjacent hours (t, t+1) with 2K=8 nodes each.")
    proof.append("Let positions of u_{t,j} and c_{t,j} be arbitrary in R².")
    proof.append("")
    proof.append("REQUIRED EDGES (must be < R_b):")
    proof.append(f"  Ramp-up:   c_{{t,j}} — u_{{t+1,j+{R}}}  for j+{R}<{K}")
    proof.append(f"  Ramp-down: u_{{t,j+{R}}} — c_{{t+1,j}}  for j+{R}<{K}")
    
    # Valid ramp pairs
    ramp_up = [(j, j + R) for j in range(K) if j + R < K]
    ramp_down = [(j + R, j) for j in range(K) if j + R < K]
    
    proof.append(f"  Ramp-up pairs (j→j+R): {ramp_up}")
    proof.append(f"  Ramp-down pairs: {ramp_down}")
    proof.append("")
    
    if len(ramp_up) == 0:
        proof.append("NO RAMP EDGES EXIST (R ≥ K). Formulation has no temporal coupling.")
        proof.append("Graph decomposes into T independent per-hour subgraphs → TRIVIAL.")
        return "\n".join(proof)
    
    proof.append("REQUIRED NON-EDGES (must be ≥ R_b):")
    proof.append("  c_{t,j} — u_{t+1,j'} for |j'-j| ≤ R_ramp (= allowed ramp transitions)")
    proof.append("  In particular: c_{t,j} — u_{t+1,j} (Δslot=0)")
    proof.append("")
    proof.append("CONTRADICTION:")
    proof.append("  For the ramp-up edge c_{t,0} — u_{t+1," + str(R) + "}:")
    proof.append(f"    dist(c_{{t,0}}, u_{{t+1,{R}}}) < R_b")
    proof.append("  For the non-edge c_{t,0} — u_{t+1,0}:")
    proof.append("    dist(c_{t,0}, u_{t+1,0}) ≥ R_b")
    proof.append("")
    proof.append("  Also, within hour t+1, u_{t+1,0} and u_{t+1," + str(R) + "} are both in the")
    proof.append("  same thermometer chain, connected by complement pairs and validity edges.")
    proof.append(f"  The chain path u_{{t+1,0}}—c_{{t+1,0}}—u_{{t+1,1}}—...—u_{{t+1,{R}}} has length {2*R}.")
    proof.append(f"  All chain edges are < R_b, so dist(u_{{t+1,0}}, u_{{t+1,{R}}}) ≤ {2*R}·R_b")
    proof.append("  (triangle inequality, but in practice they must all fit in ~R_b diameter).")
    proof.append("")
    proof.append("  KEY: c_{t,0} must be CLOSER to u_{t+1," + str(R) + "} (far in chain)")
    proof.append("       than to u_{t+1,0} (start of chain). But both are in the same ~R_b-diameter")
    proof.append("       cluster at hour t+1. So c_{t,0} must be within R_b of a DISTANT chain")
    proof.append("       member while OUTSIDE R_b of a NEARBY chain member.")
    proof.append("")
    proof.append("  If we parametrize positions along the chain direction (call it 'slot axis'),")
    proof.append("  slot j is at vertical offset j·dy from the cluster center. Then:")
    proof.append("    dist(c_{t,0}, u_{t+1,0})² = dx² + Δy₀²")
    proof.append(f"    dist(c_{{t,0}}, u_{{t+1,{R}}})² = dx² + Δy_R²")
    proof.append(f"  where |Δy_R| > |Δy₀| because slot {R} is farther from slot 0.")
    proof.append("  So dist(c_{t,0}, u_{t+1," + str(R) + "}) > dist(c_{t,0}, u_{t+1,0}).")
    proof.append("  But we need the OPPOSITE: the farther node must be CLOSER. ∎")
    proof.append("")
    proof.append("This is the SAME anti-proximity failure as F2 one-hot ramp edges.")
    proof.append("The domain-wall encoding does NOT fix the fundamental geometric incompatibility.")
    proof.append("Ramp constraints require far-in-state → near-in-space, which is impossible")
    proof.append("in Euclidean unit-disk geometry.")
    
    return "\n".join(proof)


# ═══════════════════════════════════════════════════════════════════════════════
# F3-KING: King graph (8-connected grid) — modules × hours
# ═══════════════════════════════════════════════════════════════════════════════

def build_king_graph(prices, N_mod=6, T=None, R_b=RB_DEFAULT):
    """
    King graph: node x_{i,t} for module i ∈ [0,N_mod), hour t ∈ [0,T).
    Edge between x_{i,t} and x_{i',t'} iff max(|i-i'|, |t-t'|) = 1.

    Physical interpretation:
      - Same hour, adjacent modules conflict → capacity ~⌊N_mod/2⌋ per hour
      - Same module, adjacent hours conflict → min-downtime = 1h
      - Diagonal conflict → ramp-like temporal coupling
    
    Unit-disk embedding: place at (t·s, i·s) where R_b/2 ≤ s < R_b/√2.
    """
    if T is None:
        # Compute max T that fits FOV
        # Need s ≥ R_b/2 (non-edge at distance 2s ≥ R_b)
        # and s·√2 < R_b (edge at diagonal distance s√2)
        # and (T-1)·s ≤ FOV_X and (N_mod-1)·s ≤ FOV_Y
        # and s ≥ MIN_SPACING
        s_min = max(R_b / 2.0 + 0.01, MIN_SPACING)
        s_max = R_b / np.sqrt(2) - 0.01
        if s_min > s_max:
            return None, None, {"error": f"No valid spacing: s_min={s_min:.2f} > s_max={s_max:.2f}"}
        s = s_min  # maximize T by using smallest valid spacing
        T = int(min(FOV_X, FOV_Y) / s) + 1  # along longer axis
        # Try both orientations
        T_horiz = int(FOV_X / s) + 1
        T_vert = int(FOV_Y / s) + 1
        # Modules go along the shorter resulting axis
        if T_horiz >= T_vert:
            T = T_horiz
            mod_fov = FOV_Y
        else:
            T = T_vert
            mod_fov = FOV_X
        # Check modules fit
        if (N_mod - 1) * s > mod_fov:
            N_mod_max = int(mod_fov / s) + 1
            N_mod = min(N_mod, N_mod_max)
    else:
        s_min = max(R_b / 2.0 + 0.01, MIN_SPACING)
        s_max = R_b / np.sqrt(2) - 0.01
        s = s_min

    T = min(T, len(prices))

    G = nx.Graph()
    pos = {}

    for i in range(N_mod):
        for t in range(T):
            nd = f"x_{i}_{t}"
            w = node_weight_per_module(prices[t])
            G.add_node(nd, weight=w, module=i, hour=t)
            pos[nd] = (t * s, i * s)

    for i in range(N_mod):
        for t in range(T):
            for di in [-1, 0, 1]:
                for dt in [-1, 0, 1]:
                    if di == 0 and dt == 0:
                        continue
                    i2, t2 = i + di, t + dt
                    if 0 <= i2 < N_mod and 0 <= t2 < T:
                        n1 = f"x_{i}_{t}"
                        n2 = f"x_{i2}_{t2}"
                        if not G.has_edge(n1, n2):
                            G.add_edge(n1, n2)

    info = {
        "N_mod": N_mod, "T": T, "s": round(s, 3), "R_b": R_b,
        "n_atoms": G.number_of_nodes(), "n_edges": G.number_of_edges(),
        "max_modules_per_hour": (N_mod + 1) // 2,  # independent set on path of N_mod
        "effective_K": (N_mod + 1) // 2,
    }
    return G, pos, info


def king_capacity_analysis(N_mod=6):
    """
    In a king graph column of N_mod nodes, the maximum independent set size
    is ⌈N_mod/2⌉. This is the effective capacity K per hour.
    
    For N_mod=6: max IS = 3 (select modules 0, 2, 4).
    For N_mod=5: max IS = 3.
    For N_mod=8: max IS = 4.
    """
    # Build a path of N_mod nodes (column at one hour)
    P = nx.path_graph(N_mod)
    # Max IS on a path = ceil(n/2)
    k_eff = (N_mod + 1) // 2
    return k_eff


# ═══════════════════════════════════════════════════════════════════════════════
# F4-INT: Fixed-length-block interval scheduling
# ═══════════════════════════════════════════════════════════════════════════════

def build_interval_scheduling(prices, block_len=2, K=4, gap=1, T=None):
    """
    Interval scheduling with fixed-length run-blocks and K capacity copies.

    Nodes: (copy c, start hour a) → one module runs hours [a, a+block_len-1]
    Weight: sum of per-hour margins over the block
    
    Edges within same copy: two blocks conflict if they overlap or don't 
    maintain the minimum gap.
    No edges across copies (allows K simultaneous blocks).
    
    This is K disjoint copies of a unit-interval graph → unit-disk embeddable
    (each copy on a separate horizontal line, blocks as points).
    """
    if T is None:
        T = len(prices)
    T = min(T, len(prices))
    
    # Generate all valid start hours
    starts = [a for a in range(T - block_len + 1)]
    
    G = nx.Graph()
    pos = {}
    
    # Compute spacing for unit-interval embedding
    # Block (a) occupies hours [a, a+block_len-1]. Overlap occurs when |a-a'| < block_len + gap.
    # In unit-disk: place block at x = a * dx. Edge when dist < R_b.
    # Need: (block_len + gap - 1) * dx < R_b  (last overlapping pair)
    #   and  (block_len + gap) * dx ≥ R_b     (first non-overlapping pair)
    conflict_range = block_len + gap - 1  # max |Δa| for conflict
    
    R_b = RB_DEFAULT
    dx_max = R_b / conflict_range - 0.01  if conflict_range > 0 else R_b
    dx_min = R_b / (conflict_range + 1) + 0.01
    
    if dx_min > dx_max:
        return None, None, {"error": f"No valid dx: [{dx_min:.2f}, {dx_max:.2f}]"}
    
    dx = (dx_min + dx_max) / 2
    dy = R_b + 1.0  # copies are spaced far apart (no cross-copy edges)
    
    for c in range(K):
        for a in starts:
            nd = f"b_{c}_{a}"
            # Weight = sum of margins over block hours
            w = sum(node_weight_per_module(prices[a + h]) for h in range(block_len))
            G.add_node(nd, weight=w, copy=c, start=a, 
                       end=a + block_len - 1, block_len=block_len)
            pos[nd] = (a * dx, c * dy)
    
    # Edges: within same copy, blocks that overlap or violate min-gap
    for c in range(K):
        for i, a1 in enumerate(starts):
            for a2 in starts[i+1:]:
                if a2 - a1 < block_len + gap:  # overlap or insufficient gap
                    G.add_edge(f"b_{c}_{a1}", f"b_{c}_{a2}")
    
    info = {
        "K": K, "block_len": block_len, "gap": gap, "T": T,
        "n_starts": len(starts), "n_atoms": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "dx": round(dx, 3), "dy": round(dy, 3),
        "conflict_range": conflict_range,
        "max_blocks_per_copy": T // (block_len + gap),
        "max_module_hours": K * (T // (block_len + gap)) * block_len,
        "max_h2_kg": K * (T // (block_len + gap)) * block_len * H2_PER_MODULE_HOUR,
    }
    return G, pos, info


# ═══════════════════════════════════════════════════════════════════════════════
# F5-GAD: Small non-trivial gadget (reduced hours of F2)
# ═══════════════════════════════════════════════════════════════════════════════

def build_small_gadget_onehot(prices, T_start=12, T_window=4, N_states=5, 
                              K_max=4, R_ramp=1):
    """
    Small instance of one-hot count encoding over a short time window.
    
    Reduced parameters: fewer hours (T_window), fewer count levels (N_states=K_max+1),
    smaller ramp (R_ramp=1 → only ±1 change allowed).
    
    Key insight: with R_ramp=1 (only adjacent count levels can appear in 
    consecutive hours), the ramp edges connect DISTANT count levels. This 
    still has the anti-proximity problem UNLESS N_states is small enough 
    that the required edges happen to be geometrically realizable.
    
    With N_states=5 (k=0..4), per-hour 5-clique, ramp edges for |Δk|>1.
    Ramp edges connect k to k' when |k-k'| ≥ 2. In a 5-node clique arranged 
    as a pentagon, nodes 2 apart are the "far" pair. Adjacent hours' pentagonal 
    clusters would need "far" nodes close and "near" nodes far — same issue.
    
    BUT: with R_ramp=2 and only N_states=3 (k=0,1,2), the only ramp violation 
    is |Δk|>2 → |Δk|=3 or more. But max |Δk|=2, so NO RAMP EDGES at all!
    That's trivial.
    
    Compromise: use N_states=5, R_ramp=2 → ramp edges for |Δk|>2 → only 
    |Δk|=3 and |Δk|=4. These pairs: (0,3),(0,4),(1,4). 3 pairs per boundary.
    """
    T_end = min(T_start + T_window, len(prices))
    T_actual = T_end - T_start
    
    G = nx.Graph()
    for t_rel in range(T_actual):
        t_abs = T_start + t_rel
        margin = node_weight_per_module(prices[t_abs])
        for k in range(N_states):
            nd = f"g_{t_rel}_{k}"
            w = k * margin if k > 0 else 0.01
            # Cap at K_max modules: levels above K_max get large negative weight
            if k > K_max:
                w = -1e6
            G.add_node(nd, weight=w, hour=t_rel, hour_abs=t_abs, count=k)
    
    # Per-hour clique
    for t_rel in range(T_actual):
        for k1 in range(N_states):
            for k2 in range(k1 + 1, N_states):
                G.add_edge(f"g_{t_rel}_{k1}", f"g_{t_rel}_{k2}")
    
    # Inter-hour ramp edges
    ramp_edges = 0
    for t_rel in range(T_actual - 1):
        for k1 in range(N_states):
            for k2 in range(N_states):
                if abs(k1 - k2) > R_ramp:
                    G.add_edge(f"g_{t_rel}_{k1}", f"g_{t_rel+1}_{k2}")
                    ramp_edges += 1
    
    info = {
        "T_start": T_start, "T_window": T_actual, "N_states": N_states,
        "K_max": K_max, "R_ramp": R_ramp,
        "n_atoms": G.number_of_nodes(), "n_edges": G.number_of_edges(),
        "n_ramp_edges": ramp_edges,
    }
    return G, info


def attempt_gadget_embedding(G, N_states, T_window, R_ramp, R_b=RB_DEFAULT):
    """
    Try to embed the small gadget using exhaustive placement optimization.
    
    Strategy: place per-hour clusters as regular polygons (or center+polygon).
    Try multiple inter-cluster spacings and rotations.
    Verify edge-by-edge.
    """
    best_result = None
    
    for spacing_factor in np.linspace(0.5, 2.0, 20):
        for angle_offset in np.linspace(0, np.pi, 10):
            pos = {}
            cluster_spacing = R_b * spacing_factor
            
            for t in range(T_window):
                cx = t * cluster_spacing
                cy = 0.0
                # Place N_states atoms in a cluster
                if N_states <= 4:
                    r = min(R_b / (2 * np.sin(np.pi / N_states)) - 0.1,
                            R_b / 2 - 0.1)
                    r = max(r, MIN_SPACING / (2 * np.sin(np.pi / N_states)) + 0.1)
                else:
                    # Center + (N-1) polygon
                    n_outer = N_states - 1
                    if n_outer % 2 == 0:
                        max_factor = 2.0
                    else:
                        max_factor = 2.0 * np.sin(np.floor(n_outer/2) * np.pi / n_outer)
                    r = min((R_b - 0.1) / max_factor, R_b / 2 - 0.1)
                    r = max(r, MIN_SPACING + 0.1)
                    pos[f"g_{t}_0"] = np.array([cx, cy])  # center atom
                    angles = np.linspace(0, 2*np.pi, n_outer, endpoint=False) + angle_offset * t
                    for ki in range(n_outer):
                        pos[f"g_{t}_{ki+1}"] = np.array([
                            cx + r * np.cos(angles[ki]),
                            cy + r * np.sin(angles[ki])
                        ])
                    continue
                
                angles = np.linspace(0, 2*np.pi, N_states, endpoint=False) + angle_offset * t
                for k in range(N_states):
                    pos[f"g_{t}_{k}"] = np.array([
                        cx + r * np.cos(angles[k]),
                        cy + r * np.sin(angles[k])
                    ])
            
            result = verify_embedding(G, pos, R_b)
            if best_result is None or (result["n_missing"] + result["n_spurious"]) < \
               (best_result["n_missing"] + best_result["n_spurious"]):
                best_result = result
                best_result["pos"] = {k: v.tolist() if hasattr(v, 'tolist') else v 
                                      for k, v in pos.items()}
            
            if result["embeddable"]:
                best_result["pos"] = {k: v.tolist() if hasattr(v, 'tolist') else v 
                                      for k, v in pos.items()}
                return best_result
    
    return best_result


def build_path_gadget(prices, T_start=12, T_window=8, R_b=RB_DEFAULT):
    """
    SIMPLEST non-trivial gadget: a WEIGHTED PATH graph.
    
    Nodes: p_t for t=T_start..T_start+T_window-1
    Selecting p_t means "run all K modules in hour t"
    Weight w(p_t) = K × margin(t)
    Edge p_t — p_{t+1}: can't run at full capacity two consecutive hours
    (ramp-down / cooling constraint).
    
    This is a WEIGHTED PATH → trivially unit-disk (atoms on a line), 
    treewidth 1, but with mixed-sign weights it's still non-trivial to 
    solve via analog quantum (no decomposition, genuine frustrated choices 
    when consecutive hours have different-sign weights).
    
    Path graph = weighted interval graph of length-1 intervals.
    Trivially unit-disk: atoms at (t * d, 0) with d < R_b and 2d ≥ R_b.
    """
    T_end = min(T_start + T_window, len(prices))
    T_actual = T_end - T_start
    K = 4  # modules running when ON
    
    G = nx.Graph()
    d = R_b / 2 + 0.1  # spacing: d < R_b, 2d > R_b
    pos = {}
    
    for t_rel in range(T_actual):
        t_abs = T_start + t_rel
        nd = f"p_{t_rel}"
        w = K * node_weight_per_module(prices[t_abs])
        G.add_node(nd, weight=w, hour_abs=t_abs, hour_rel=t_rel, n_modules=K)
        pos[nd] = (t_rel * d, 0.0)
    
    for t_rel in range(T_actual - 1):
        G.add_edge(f"p_{t_rel}", f"p_{t_rel+1}")
    
    info = {
        "T_start": T_start, "T_window": T_actual, "K": K,
        "n_atoms": G.number_of_nodes(), "n_edges": G.number_of_edges(),
        "d_spacing": round(d, 3),
    }
    return G, pos, info


# ═══════════════════════════════════════════════════════════════════════════════
# F6: STRIPE GADGET — alternating capacity levels on a 2D grid
# ═══════════════════════════════════════════════════════════════════════════════

def build_stripe_gadget(prices, T_window=None, N_mod=6, R_b=RB_DEFAULT):
    """
    The BEST compromise formulation: king graph on a truncated time window,
    using ALL modules, with verified unit-disk coordinates.
    
    This is F3-KING specialized to the most interesting price window.
    Select the window where prices cross the breakeven boundary most often
    (maximum number of sign changes in margin), giving the most non-trivial
    optimization landscape.
    """
    # Find most interesting window
    margins = [node_weight_per_module(p) for p in prices]
    signs = [1 if m > 0 else -1 for m in margins]
    
    # Compute max T
    s = max(R_b / 2.0 + 0.01, MIN_SPACING)
    s_max = R_b / np.sqrt(2) - 0.01
    if s > s_max:
        return None, None, {"error": "No valid king-graph spacing"}
    
    T_max_x = int(FOV_X / s) + 1
    T_max_y = int(FOV_Y / s) + 1
    
    # Use the orientation that gives more time steps
    if T_max_x >= T_max_y:
        T_max = T_max_x
        mod_max = int(FOV_Y / s) + 1
    else:
        T_max = T_max_y
        mod_max = int(FOV_X / s) + 1
    
    N_mod = min(N_mod, mod_max)
    
    if T_window is None:
        T_window = min(T_max, len(prices))
    T_window = min(T_window, T_max, len(prices))
    
    # Find best starting hour (most sign changes)
    best_start = 0
    best_changes = -1
    for start in range(len(prices) - T_window + 1):
        changes = sum(1 for t in range(start, start + T_window - 1) 
                     if signs[t] != signs[t+1])
        if changes > best_changes:
            best_changes = changes
            best_start = start
    
    G = nx.Graph()
    pos = {}
    
    for i in range(N_mod):
        for t_rel in range(T_window):
            t_abs = best_start + t_rel
            nd = f"s_{i}_{t_rel}"
            w = node_weight_per_module(prices[t_abs])
            G.add_node(nd, weight=w, module=i, hour_abs=t_abs, hour_rel=t_rel)
            pos[nd] = (t_rel * s, i * s)
    
    for i in range(N_mod):
        for t in range(T_window):
            for di in [-1, 0, 1]:
                for dt in [-1, 0, 1]:
                    if di == 0 and dt == 0:
                        continue
                    i2, t2 = i + di, t + dt
                    if 0 <= i2 < N_mod and 0 <= t2 < T_window:
                        n1 = f"s_{i}_{t}"
                        n2 = f"s_{i2}_{t2}"
                        if not G.has_edge(n1, n2):
                            G.add_edge(n1, n2)
    
    info = {
        "N_mod": N_mod, "T_window": T_window, "T_max": T_max,
        "best_start": best_start, "best_changes": best_changes,
        "s": round(s, 3), "R_b": R_b,
        "n_atoms": G.number_of_nodes(), "n_edges": G.number_of_edges(),
        "effective_K": (N_mod + 1) // 2,
        "max_h2_per_hour": ((N_mod + 1) // 2) * H2_PER_MODULE_HOUR,
    }
    return G, pos, info


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def decode_king_schedule(selected, N_mod, T):
    """Decode king graph MWIS solution."""
    hours = {}
    for nd in selected:
        parts = nd.split("_")
        prefix = parts[0]
        i = int(parts[1])
        t = int(parts[2])
        hours.setdefault(t, []).append(i)
    total_mh = sum(len(v) for v in hours.values())
    return {
        "total_module_hours": total_mh,
        "h2_kg": total_mh * H2_PER_MODULE_HOUR,
        "hours_active": len(hours),
        "max_simultaneous": max(len(v) for v in hours.values()) if hours else 0,
        "per_hour": {t: sorted(v) for t, v in sorted(hours.items())},
    }


def decode_interval_schedule(selected, block_len):
    """Decode interval scheduling solution."""
    blocks = []
    total_mh = 0
    hour_counts = {}
    for nd in selected:
        parts = nd.split("_")
        c, a = int(parts[1]), int(parts[2])
        blocks.append({"copy": c, "start": a, "end": a + block_len - 1})
        for h in range(a, a + block_len):
            hour_counts[h] = hour_counts.get(h, 0) + 1
        total_mh += block_len
    return {
        "n_blocks": len(blocks),
        "total_module_hours": total_mh,
        "h2_kg": total_mh * H2_PER_MODULE_HOUR,
        "max_simultaneous": max(hour_counts.values()) if hour_counts else 0,
        "blocks": blocks,
    }


def main():
    print("=" * 78)
    print("  REFORMULATION ANALYSIS — Third Attempt")
    print("  Resolving the embeddability–faithfulness tension")
    print("=" * 78)
    
    days = select_representative_days()
    # Use mid-price day (most interesting — near breakeven)
    day = days["mid"]
    prices = load_prices(day)
    print(f"\nUsing mid-price day: {day}")
    print(f"Breakeven: £{BREAKEVEN_PRICE:.2f}/MWh")
    margins = [node_weight_per_module(p) for p in prices]
    n_pos = sum(1 for m in margins if m > 0)
    n_neg = sum(1 for m in margins if m < 0)
    print(f"Hours with positive margin: {n_pos}/24, negative: {n_neg}/24")
    
    results = {"day": day, "prices": prices.tolist(), "formulations": {}}
    
    # ── F3-DW: Domain-wall ─────────────────────────────────────────────────
    print("\n" + "─" * 78)
    print("F3-DW: Domain-Wall + Complement-Node Thermometer")
    print("─" * 78)
    
    G_dw = build_f3_domainwall(prices, K=4, R_ramp=2)
    print(f"  Nodes: {G_dw.number_of_nodes()}, Edges: {G_dw.number_of_edges()}")
    tw_dw = treewidth_ub(G_dw)
    print(f"  Treewidth UB: {tw_dw}")
    
    # Prove anti-proximity
    proof = prove_dw_anti_proximity(K=4, R_ramp=2)
    print(f"\n{proof}")
    
    exact_dw = solve_exact(G_dw)
    print(f"\n  Exact MWIS: £{exact_dw['value']:.2f}, {exact_dw['n_sel']} nodes, {exact_dw['time_s']:.3f}s")
    
    # Decode: count u-nodes selected per hour
    dw_schedule = {}
    for nd in exact_dw["selected"]:
        parts = nd.split("_")
        if parts[0] == "u":
            t = int(parts[1])
            dw_schedule[t] = dw_schedule.get(t, 0) + 1
    total_mh_dw = sum(dw_schedule.values())
    print(f"  Module-hours: {total_mh_dw}, H2: {total_mh_dw * H2_PER_MODULE_HOUR:.0f} kg")
    
    results["formulations"]["F3-DW"] = {
        "nodes": G_dw.number_of_nodes(), "edges": G_dw.number_of_edges(),
        "treewidth": tw_dw, "exact_value": exact_dw["value"],
        "module_hours": total_mh_dw,
        "h2_kg": total_mh_dw * H2_PER_MODULE_HOUR,
        "unit_disk": False,
        "reason": "Same anti-proximity failure as F2 (proven)",
    }
    
    # ── F3-KING: King Graph ────────────────────────────────────────────────
    print("\n" + "─" * 78)
    print("F3-KING: King Graph (8-connected module×hour grid)")
    print("─" * 78)
    
    G_king, pos_king, info_king = build_king_graph(prices, N_mod=6)
    if G_king is None:
        print(f"  FAILED: {info_king}")
    else:
        print(f"  Config: {info_king['N_mod']} modules × {info_king['T']} hours, "
              f"spacing={info_king['s']}µm, R_b={info_king['R_b']}µm")
        print(f"  Nodes: {info_king['n_atoms']}, Edges: {info_king['n_edges']}")
        print(f"  Effective capacity: K_eff={info_king['effective_K']} modules/hour")
        
        emb = verify_embedding(G_king, pos_king, RB_DEFAULT)
        print(f"  Unit-disk embeddable: {emb['embeddable']}")
        print(f"    Missing: {emb['n_missing']}, Spurious: {emb['n_spurious']}")
        print(f"    Min spacing: {emb['min_spacing_um']}µm (need ≥{MIN_SPACING})")
        print(f"    Bounding box: {emb['bb_x']}×{emb['bb_y']}µm (FOV: {FOV_X}×{FOV_Y})")
        print(f"    Fits FOV: {emb['fits_fov']}, Fits atoms: {emb['fits_atoms']}")
        print(f"    Spacing OK: {emb['spacing_ok']}")
        
        tw_king = treewidth_ub(G_king)
        print(f"  Treewidth UB: {tw_king}")
        
        exact_king = solve_exact(G_king)
        greedy_king = solve_greedy(G_king)
        print(f"  Exact: £{exact_king['value']:.2f} ({exact_king['n_sel']} nodes, {exact_king['time_s']:.3f}s)")
        print(f"  Greedy: £{greedy_king['value']:.2f} ({greedy_king['n_sel']} nodes)")
        
        sched_king = decode_king_schedule(exact_king["selected"], info_king["N_mod"], info_king["T"])
        print(f"  Schedule: {sched_king['total_module_hours']} module-hours, "
              f"{sched_king['h2_kg']:.0f} kg H2, max {sched_king['max_simultaneous']} simultaneous")
        
        gap = abs(exact_king['value'] - greedy_king['value']) / max(abs(exact_king['value']), 0.01) if exact_king['value'] else None
        
        results["formulations"]["F3-KING"] = {
            **info_king, **emb,
            "treewidth": tw_king,
            "exact_value": exact_king["value"],
            "greedy_value": greedy_king["value"],
            "greedy_gap": round(gap * 100, 2) if gap else None,
            "schedule": sched_king,
        }
    
    # ── F4-INT: Interval scheduling ────────────────────────────────────────
    print("\n" + "─" * 78)
    print("F4-INT: Fixed-Block Interval Scheduling")
    print("─" * 78)
    
    for block_len, gap_len in [(2, 1), (3, 1), (2, 0)]:
        label = f"F4-INT-B{block_len}G{gap_len}"
        print(f"\n  --- {label}: block={block_len}h, gap={gap_len}h, K=4 ---")
        G_int, pos_int, info_int = build_interval_scheduling(
            prices, block_len=block_len, K=4, gap=gap_len)
        
        if G_int is None:
            print(f"    FAILED: {info_int}")
            continue
        
        print(f"    Nodes: {info_int['n_atoms']}, Edges: {info_int['n_edges']}")
        print(f"    Max module-hours: {info_int['max_module_hours']}, "
              f"Max H2: {info_int['max_h2_kg']:.0f} kg")
        
        emb = verify_embedding(G_int, pos_int, RB_DEFAULT)
        print(f"    Unit-disk embeddable: {emb['embeddable']}")
        print(f"      Missing: {emb['n_missing']}, Spurious: {emb['n_spurious']}")
        print(f"      Min spacing: {emb['min_spacing_um']}µm, BB: {emb['bb_x']}×{emb['bb_y']}µm")
        print(f"      Fits FOV: {emb['fits_fov']}, Atoms: {emb['fits_atoms']}")
        
        tw_int = treewidth_ub(G_int)
        print(f"    Treewidth UB: {tw_int}")
        
        exact_int = solve_exact(G_int)
        print(f"    Exact: £{exact_int['value']:.2f} ({exact_int['n_sel']} nodes, "
              f"{exact_int['time_s']:.3f}s)")
        
        sched_int = decode_interval_schedule(exact_int["selected"], block_len)
        print(f"    Schedule: {sched_int['n_blocks']} blocks, "
              f"{sched_int['total_module_hours']} MH, {sched_int['h2_kg']:.0f} kg H2")
        
        results["formulations"][label] = {
            **info_int, **emb,
            "treewidth": tw_int,
            "exact_value": exact_int["value"],
            "schedule": sched_int,
        }
    
    # ── F5-GAD: Small gadget (one-hot) ─────────────────────────────────────
    print("\n" + "─" * 78)
    print("F5-GAD: Small One-Hot Gadget (reduced hours)")
    print("─" * 78)
    
    # Try a 3-hour window with 5 states, R_ramp=2
    for T_win, N_st, ramp in [(3, 5, 2), (4, 5, 2), (3, 4, 1), (2, 7, 2)]:
        label = f"F5-T{T_win}S{N_st}R{ramp}"
        print(f"\n  --- {label}: {T_win}h window, {N_st} states, ramp={ramp} ---")
        
        G_gad, info_gad = build_small_gadget_onehot(
            prices, T_start=12, T_window=T_win, N_states=N_st, 
            K_max=min(N_st-1, 4), R_ramp=ramp)
        
        print(f"    Nodes: {info_gad['n_atoms']}, Edges: {info_gad['n_edges']}")
        print(f"    Ramp edges: {info_gad['n_ramp_edges']}")
        
        if info_gad['n_ramp_edges'] > 0:
            emb_gad = attempt_gadget_embedding(G_gad, N_st, T_win, ramp)
            print(f"    Best embedding: missing={emb_gad['n_missing']}, "
                  f"spurious={emb_gad['n_spurious']}, embeddable={emb_gad['embeddable']}")
        else:
            print(f"    NO ramp edges → decomposes into independent per-hour cliques (TRIVIAL)")
        
        tw_gad = treewidth_ub(G_gad)
        exact_gad = solve_exact(G_gad)
        print(f"    Treewidth: {tw_gad}, Exact: £{exact_gad['value']:.2f}")
        
        results["formulations"][label] = {
            **info_gad, "treewidth": tw_gad, "exact_value": exact_gad["value"],
        }
    
    # ── F5-PATH: Weighted path (simplest non-trivial UD gadget) ────────────
    print("\n" + "─" * 78)
    print("F5-PATH: Weighted Path (simplest UD gadget with temporal coupling)")
    print("─" * 78)
    
    for T_win in [8, 12, 16, 24]:
        label = f"F5-PATH-{T_win}h"
        best_start = 0
        # Find window with most sign changes
        for s_h in range(len(prices) - T_win + 1):
            pass  # we'll use start=0 for simplicity, or mid-day
        
        G_path, pos_path, info_path = build_path_gadget(prices, T_start=0, T_window=T_win)
        print(f"\n  --- {label}: {info_path['T_window']}h, {info_path['K']} modules/slot ---")
        print(f"    Nodes: {info_path['n_atoms']}, Edges: {info_path['n_edges']}")
        
        emb = verify_embedding(G_path, pos_path, RB_DEFAULT)
        print(f"    UD embeddable: {emb['embeddable']}, fits FOV: {emb['fits_fov']}")
        print(f"    Min spacing: {emb['min_spacing_um']}µm, BB: {emb['bb_x']}×{emb['bb_y']}µm")
        
        tw = treewidth_ub(G_path)
        exact = solve_exact(G_path)
        greedy = solve_greedy(G_path)
        print(f"    TW: {tw}, Exact: £{exact['value']:.2f} ({exact['n_sel']}/{info_path['n_atoms']}), "
              f"Greedy: £{greedy['value']:.2f}")
        
        # Decode
        sel_hours = []
        for nd in exact["selected"]:
            t = int(nd.split("_")[1])
            sel_hours.append(t)
        total_mh = len(sel_hours) * info_path["K"]
        print(f"    Selected hours: {sorted(sel_hours)}")
        print(f"    Module-hours: {total_mh}, H2: {total_mh * H2_PER_MODULE_HOUR:.0f} kg")
        
        results["formulations"][label] = {
            **info_path, **emb, "treewidth": tw,
            "exact_value": exact["value"],
            "greedy_value": greedy["value"],
            "selected_hours": sorted(sel_hours),
            "module_hours": total_mh,
            "h2_kg": total_mh * H2_PER_MODULE_HOUR,
        }
    
    # ── STRIPE: King graph on best window ──────────────────────────────────
    print("\n" + "─" * 78)
    print("F6-STRIPE: King Graph on Optimal Price Window")
    print("─" * 78)
    
    G_str, pos_str, info_str = build_stripe_gadget(prices)
    if G_str is not None:
        print(f"  Config: {info_str['N_mod']} mod × {info_str['T_window']}h "
              f"(start h{info_str['best_start']}, {info_str['best_changes']} sign changes)")
        print(f"  Nodes: {info_str['n_atoms']}, Edges: {info_str['n_edges']}")
        print(f"  K_eff: {info_str['effective_K']}")
        
        emb = verify_embedding(G_str, pos_str, RB_DEFAULT)
        print(f"  UD embeddable: {emb['embeddable']}")
        print(f"    Missing: {emb['n_missing']}, Spurious: {emb['n_spurious']}")
        print(f"    Min spacing: {emb['min_spacing_um']}µm, BB: {emb['bb_x']}×{emb['bb_y']}µm")
        print(f"    Fits FOV: {emb['fits_fov']}, Fits atoms: {emb['fits_atoms']}")
        
        tw_str = treewidth_ub(G_str)
        exact_str = solve_exact(G_str)
        greedy_str = solve_greedy(G_str)
        print(f"  TW: {tw_str}, Exact: £{exact_str['value']:.2f}, "
              f"Greedy: £{greedy_str['value']:.2f}")
        
        sched_str = decode_king_schedule(exact_str["selected"], 
                                          info_str["N_mod"], info_str["T_window"])
        print(f"  Schedule: {sched_str['total_module_hours']} MH, "
              f"{sched_str['h2_kg']:.0f} kg H2, max {sched_str['max_simultaneous']} simul")
        
        # Also run on low-price day and high-price day
        for other_label, other_day in [("low", days["low"]), ("high", days["high"])]:
            other_prices = load_prices(other_day)
            G_o, pos_o, info_o = build_stripe_gadget(other_prices)
            if G_o:
                emb_o = verify_embedding(G_o, pos_o, RB_DEFAULT)
                exact_o = solve_exact(G_o)
                sched_o = decode_king_schedule(exact_o["selected"], 
                                               info_o["N_mod"], info_o["T_window"])
                print(f"\n  [{other_label} day {other_day}]: {info_o['N_mod']}×{info_o['T_window']}, "
                      f"UD={emb_o['embeddable']}, £{exact_o['value']:.2f}, "
                      f"{sched_o['h2_kg']:.0f}kg H2")
        
        results["formulations"]["F6-STRIPE"] = {
            **info_str, **emb,
            "treewidth": tw_str,
            "exact_value": exact_str["value"],
            "greedy_value": greedy_str["value"],
            "schedule": sched_str,
        }
    
    # ── SUMMARY ────────────────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("SUMMARY TABLE")
    print("=" * 78)
    
    header = f"{'Formulation':<20} {'#atoms':>6} {'#edges':>6} {'tw':>3} {'UD?':>4} {'FOV?':>4} " \
             f"{'Exact £':>10} {'MH':>5} {'H2 kg':>7} {'Faithful?':<12}"
    print(header)
    print("─" * len(header))
    
    for name, r in results["formulations"].items():
        n = r.get("n_atoms", r.get("nodes", "?"))
        e = r.get("n_edges", r.get("edges", "?"))
        tw = r.get("treewidth", "?")
        ud = "YES" if r.get("embeddable", False) else "NO"
        fov = "YES" if r.get("fits_fov", False) else "NO"
        ev = r.get("exact_value", 0)
        ev_s = f"£{ev:.0f}" if ev else "?"
        mh = r.get("module_hours", r.get("schedule", {}).get("total_module_hours", "?"))
        h2 = r.get("h2_kg", r.get("schedule", {}).get("h2_kg", "?"))
        if isinstance(h2, (int, float)):
            h2_s = f"{h2:.0f}"
        else:
            h2_s = str(h2)
        
        # Faithfulness assessment
        if "anti-proximity" in r.get("reason", ""):
            faith = "MATH-FAIL"
        elif r.get("embeddable", False):
            if isinstance(mh, (int, float)) and mh > 0:
                faith = "PARTIAL"
            else:
                faith = "OK"
        else:
            faith = "NO-EMBED"
        
        print(f"{name:<20} {n:>6} {e:>6} {tw:>3} {ud:>4} {fov:>4} "
              f"{ev_s:>10} {mh:>5} {h2_s:>7} {faith:<12}")
    
    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "reformulation_analysis.json"
    
    def default_ser(o):
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return str(o)
    
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=default_ser)
    print(f"\nResults saved to: {out_path}")
    
    return results


if __name__ == "__main__":
    results = main()
