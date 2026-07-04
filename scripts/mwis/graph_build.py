"""
Build MWIS conflict graphs from real electrolyzer/price data.

Two formulations:
  F1 "per-module binary, K=1": 6×24=144 nodes, per-hour 6-clique + min-down temporal edges
  F2 "one-hot count, Rydberg-native": 7×24=168 nodes, per-hour 7-clique + ramp edges
"""
import os
import pathlib
import numpy as np
import pandas as pd
import networkx as nx

# --- Paths ---
BASE = pathlib.Path(__file__).resolve().parents[2]
DATA = BASE / "q100_green_h2_commitment_v1"
PRICE_DIR = DATA / "april_quantum_handoff" / "prices"

# --- Constants from real data ---
N_MODULES = 6
MODULE_POWER_MW = 5.0
EFF_KG_PER_MWH = 18.5  # level_3 (full load)
H2_SELL_PRICE = 5.0     # GBP/kg
WATER_COST = 0.02       # GBP/kg
COMPRESSION_COST = 0.10 # GBP/kg
DEGRADATION_COST = 0.10 # GBP/kg
OPERATING_COST_PER_KG = WATER_COST + COMPRESSION_COST + DEGRADATION_COST  # 0.22
COLD_START_COST = 300.0 # GBP (not used in per-node weight, documented)
MIN_UPTIME_H = 2
MIN_DOWNTIME_H = 1
DAILY_CONTRACT_KG = 4500  # from system_capacities.json (overrides CSV 1800)
N_HOURS = 24

# Derived
H2_PER_MODULE_HOUR = MODULE_POWER_MW * EFF_KG_PER_MWH  # 92.5 kg
NET_REVENUE_PER_KG = H2_SELL_PRICE - OPERATING_COST_PER_KG  # 4.78 GBP/kg
BREAKEVEN_PRICE = H2_PER_MODULE_HOUR * NET_REVENUE_PER_KG / MODULE_POWER_MW  # ~88.43


def load_prices(day_str: str) -> np.ndarray:
    """Load 24-hour price vector for a given day string like '2026-04-01'."""
    fp = PRICE_DIR / f"prices_n2ex_{day_str}.csv"
    df = pd.read_csv(fp)
    return df["price_gbp_per_mwh"].values


def compute_daily_means() -> dict:
    """Compute mean price for all April days available."""
    means = {}
    for f in sorted(PRICE_DIR.glob("prices_n2ex_2026-04-*.csv")):
        day = f.stem.replace("prices_n2ex_", "")
        df = pd.read_csv(f)
        means[day] = df["price_gbp_per_mwh"].mean()
    return means


def select_representative_days() -> dict:
    """Pick low/mid/high price days by daily mean."""
    means = compute_daily_means()
    sorted_days = sorted(means.items(), key=lambda x: x[1])
    low_day = sorted_days[0][0]        # lowest mean
    high_day = sorted_days[-1][0]      # highest mean
    mid_idx = len(sorted_days) // 2
    mid_day = sorted_days[mid_idx][0]  # median
    return {"low": low_day, "mid": mid_day, "high": high_day, "all_means": means}


def node_weight_per_module(price_t: float) -> float:
    """
    Weight of ONE module running for ONE hour at electricity price price_t.
    
    w = H2_produced × net_revenue_per_kg − power × price
      = 92.5 × 4.78 − 5 × price_t
      = 442.15 − 5 × price_t
    
    Positive when price < 88.43 GBP/MWh (profitable to run).
    Negative when price > 88.43 GBP/MWh (cheaper to not run).
    """
    return H2_PER_MODULE_HOUR * NET_REVENUE_PER_KG - MODULE_POWER_MW * price_t


def build_f1(prices: np.ndarray) -> nx.Graph:
    """
    F1: per-module binary, at-most-1 capacity constraint.
    
    Nodes: x_{i,t} for i in 0..5, t in 0..23 (144 nodes)
    Edges:
      - Per-hour 6-clique: modules i,j in same hour t conflict (at most 1 ON)
      - Min-downtime temporal: if module i is ON at t, it cannot be ON at t+1
        (min_downtime=1h means after turning OFF you must wait 1h; but since K=1 
         means only 1 module ON per hour anyway, the relevant constraint is
         min-uptime: if ON at t, must stay ON at t+1 — BUT that would be an 
         "inclusion" constraint not an "exclusion". For MWIS we need CONFLICT edges.
         
         Reinterpretation: min_downtime=1h means if module i turns OFF at t, 
         it cannot turn ON at t+1. In F1 with K=1, if module i is ON at t 
         and a DIFFERENT module j is ON at t+1, that's fine. The constraint is:
         within a single module, the transition OFF→ON requires 1h gap.
         
         As an MWIS conflict: if module i is ON at t and OFF at t+1, 
         then module i cannot be ON at t+2 (it must wait 1h after going off).
         Actually min_downtime=1h: once off, stay off for ≥1h.
         So x_{i,t}=1, x_{i,t+1}=0 implies x_{i,t+2}=0. Not directly pairwise.
         
         Simplification for F1: since K=1, a module can only run 1 hour anyway 
         then a different module takes over. The min_downtime constraint for module i:
         if x_{i,t}=1 and x_{i,t+1}=0, then x_{i,t+2} cannot be 1.
         Pairwise encoding: add edge (x_{i,t}, x_{i,t+2}) for all i,t?
         No — that over-constrains. x_{i,t}=1 and x_{i,t+2}=1 is fine IF x_{i,t+1}=1 
         (module stayed on, so no OFF event). But in K=1, the per-hour clique 
         prevents two modules from being on at same hour, but the SAME module 
         can be on at consecutive hours (it's in different hour cliques).
         
         Actually, min_uptime=2h: if module i turns ON at t, it must stay ON at 
         t and t+1. This means x_{i,t}=1 requires x_{i,t+1}=1 for a "start" event.
         This is hard to encode in MWIS without auxiliary nodes.
         
         For F1 simplicity: add temporal conflict edges between same module 
         non-consecutive slots, enforcing that once on, the module stays on for 
         at least 2h (min_uptime). Edge between x_{i,t} and x_{i,t+k} for k≥2 
         if there's no x_{i,t+1}... This is complex.
         
         PRACTICAL SIMPLIFICATION: In F1 with K=1, add min-downtime edges:
         For each module i, x_{i,t} conflicts with x_{i,t'} if |t-t'| == 1 
         (adjacent hours, different modules should take turns — but same module 
         at adjacent hours is actually ALLOWED if it stays on).
         
         Final approach: F1 min-downtime edge = if module i is off between two 
         on-periods, the gap must be ≥1h. Pairwise: x_{i,t} and x_{i,t+2} conflict 
         UNLESS x_{i,t+1}=1 too. This can't be captured purely with edges.
         
         RESOLUTION: For F1, we use ONLY the per-hour K=1 clique. The temporal 
         constraint is noted as a limitation. F1 is the simple/baseline formulation.
    """
    G = nx.Graph()
    
    # Add nodes with weights
    for i in range(N_MODULES):
        for t in range(N_HOURS):
            node_id = f"x_{i}_{t}"
            w = node_weight_per_module(prices[t])
            G.add_node(node_id, weight=w, module=i, hour=t)
    
    # Per-hour clique: at most 1 module ON per hour
    for t in range(N_HOURS):
        for i in range(N_MODULES):
            for j in range(i + 1, N_MODULES):
                G.add_edge(f"x_{i}_{t}", f"x_{j}_{t}")
    
    # Min-downtime temporal edges within each module:
    # If module i runs at t, it cannot run at t+2 unless it also runs at t+1.
    # Since we can't conditionally add edges in a static graph, we use a 
    # conservative approach: NO temporal edges in F1 (the K=1 clique already 
    # heavily constrains — only 1 module per hour total).
    # Document: F1 does NOT enforce min-uptime/downtime beyond the capacity clique.
    
    return G


def build_f2(prices: np.ndarray, r_ramp: int = 2) -> nx.Graph:
    """
    F2: one-hot count, Rydberg-native.
    
    Nodes: y_{t,k} for t in 0..23, k in 0..6 (168 nodes)
      - k = number of modules ON in hour t
      - weight(y_{t,k}) = k × per_module_margin(t) for k≥1; epsilon for k=0
    
    Edges:
      - Per-hour 7-clique: one-hot (at most 1 selection per hour = blockade)
      - Inter-hour ramp edges: y_{t,k} conflicts with y_{t+1,k'} if |k-k'| > r_ramp
        (ramp rate + staggered startup constraint)
    """
    G = nx.Graph()
    
    # Add nodes
    for t in range(N_HOURS):
        margin_t = node_weight_per_module(prices[t])
        for k in range(N_MODULES + 1):  # k = 0..6
            node_id = f"y_{t}_{k}"
            if k == 0:
                w = 0.01  # small positive to prefer selecting "0 on" over nothing
            else:
                w = k * margin_t
            G.add_node(node_id, weight=w, hour=t, count=k)
    
    # Per-hour 7-clique: nodes for same hour conflict
    for t in range(N_HOURS):
        for k1 in range(N_MODULES + 1):
            for k2 in range(k1 + 1, N_MODULES + 1):
                G.add_edge(f"y_{t}_{k1}", f"y_{t}_{k2}")
    
    # Inter-hour ramp edges: |k - k'| > r_ramp
    for t in range(N_HOURS - 1):
        for k1 in range(N_MODULES + 1):
            for k2 in range(N_MODULES + 1):
                if abs(k1 - k2) > r_ramp:
                    G.add_edge(f"y_{t}_{k1}", f"y_{t+1}_{k2}")
    
    return G


def graph_stats(G: nx.Graph) -> dict:
    """Basic graph statistics."""
    weights = [G.nodes[n].get("weight", 0) for n in G.nodes()]
    return {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "density": nx.density(G),
        "max_weight": max(weights),
        "min_weight": min(weights),
        "n_positive_weight": sum(1 for w in weights if w > 0),
        "n_negative_weight": sum(1 for w in weights if w < 0),
    }


def f1_max_daily_production() -> float:
    """Max H2 production under F1 (K=1 per hour)."""
    return N_HOURS * 1 * H2_PER_MODULE_HOUR  # 24 × 92.5 = 2220 kg


def f2_max_daily_production() -> float:
    """Max H2 production under F2 (up to 6 modules per hour)."""
    return N_HOURS * N_MODULES * H2_PER_MODULE_HOUR  # 24 × 6 × 92.5 = 13320 kg


if __name__ == "__main__":
    days = select_representative_days()
    print(f"Representative days: {days['low']}, {days['mid']}, {days['high']}")
    print(f"Breakeven price: {BREAKEVEN_PRICE:.2f} GBP/MWh")
    print(f"F1 max daily H2: {f1_max_daily_production()} kg (contract: {DAILY_CONTRACT_KG} kg)")
    print(f"F2 max daily H2: {f2_max_daily_production()} kg")
    
    prices = load_prices(days["low"])
    G1 = build_f1(prices)
    G2 = build_f2(prices)
    print(f"\nF1 stats ({days['low']}): {graph_stats(G1)}")
    print(f"F2 stats ({days['low']}): {graph_stats(G2)}")
