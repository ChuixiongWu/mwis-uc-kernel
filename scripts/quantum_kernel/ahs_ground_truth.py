#!/usr/bin/env python3
"""T3: N=12 ground-truth encoding gate for 2-row folded AHS layout.

Verifies that the AHS Hamiltonian at freeze time (t≈0.9T) can encode the
MWIS optimum of a small N=12 King-graph instance as a low-energy eigenstate.

Uses:
- 2-row folding layout from derive_king_layout()
- LP-dual weights from C5/C7 shadow prices (synthetic fallback)
- Exact dense diagonalization (2^12 = 4096 states)
- Plateau local-detuning schedule from Sweep B

Output:
    results/ahs_kernel_ground_truth.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
PACKAGE = ROOT / "q100_green_h2_commitment_v1"
for p in (ROOT, OUR_WORK, PACKAGE / "src", OUR_WORK / "mwis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# ── Codebase imports ──────────────────────────────────────────────────────────
from scripts.quantum_kernel.ahs_king_layout import derive_king_layout  # noqa: E402
from scripts.mwis.graph_build import (  # noqa: E402
    H2_PER_MODULE_HOUR,
    MODULE_POWER_MW,
    NET_REVENUE_PER_KG,
    load_prices,
)
from scripts.quantum_kernel.effective_kernel import (  # noqa: E402
    build_chronological_fill_reference,
    load_prices_for_day,
)
from scripts.quantum_kernel.lp_sensitivity_capture import (  # noqa: E402
    extract_duals,
    solve_with_sensitivity,
)
from scripts.tests.fixtures_dual import (  # noqa: E402
    DualField,
    synthetic_lp_sensitivity,
)

# ── Physical constants ────────────────────────────────────────────────────────
C6_SI: float = 5.42e-24            # m⁶·rad/s for ⁸⁷Rb |70S₁/₂⟩
HBAR_EVS: float = 6.582119569e-16  # eV·s (ℏ in eV·s)
RADPS_TO_MEV: float = HBAR_EVS * 1e3  # rad/s → meV conversion

# ── Sweep B default parameters ────────────────────────────────────────────────
OMEGA_MAX: float = 8.0e6           # rad/s, Rabi frequency max
DET_START: float = -7.0e7          # rad/s, global detuning start
DET_END: float = 9.0e7             # rad/s, global detuning end
DELTA_LOCAL_PEAK: float = -8.0e7   # rad/s, local detuning peak (negative = suppress)
T_EVOL: float = 4.0e-6             # s, total evolution time

# Hardware limits for recalibration
HW_DELTA_LOCAL_MAX: float = -1.25e8  # rad/s, hardware limit for local detuning

# Time points
T_FREEZE: float = 0.90 * T_EVOL    # freeze time: Ω ramping down, detuning still encodes
T_PEAK: float = 0.50 * T_EVOL      # peak local bias time

# ── Instance parameters ───────────────────────────────────────────────────────
N_MODULES: int = 2
T_WINDOW: int = 6
HOUR_OFFSET: int = 10              # start hour for the 6-hour window
DAY: str = "2026-04-09"

# Output
RESULTS_DIR: Path = THIS_DIR / "results"
ARTIFACT_PATH: Path = RESULTS_DIR / "ahs_kernel_ground_truth.json"


# ═══════════════════════════════════════════════════════════════════════════════
# Schedule functions
# ═══════════════════════════════════════════════════════════════════════════════

def omega_schedule(t: float, omega_max: float = OMEGA_MAX, T: float = T_EVOL) -> float:
    """Rabi frequency: 0→max (0..0.1T), plateau (0.1T..0.9T), max→0 (0.9T..T)."""
    t1, t2 = 0.1 * T, 0.9 * T
    if t <= 0:
        return 0.0
    if t <= t1:
        return omega_max * (t / t1)
    if t <= t2:
        return omega_max
    if t <= T:
        return omega_max * (T - t) / (T - t2)
    return 0.0


def delta_global_schedule(
    t: float,
    det_start: float = DET_START,
    det_end: float = DET_END,
    T: float = T_EVOL,
) -> float:
    """Global detuning: linear sweep from det_start to det_end."""
    return det_start + (det_end - det_start) * (t / T)


def delta_local_schedule_plateau(
    t: float,
    delta_local_peak: float = DELTA_LOCAL_PEAK,
    T: float = T_EVOL,
    t_sustain: float | None = None,
) -> float:
    """Plateau local-detuning: sustained at peak until t_sustain, then linear ramp to 0.

    Sweep B shape: local detuning held at peak until 0.7T, then ramps to 0 by T.
    At t=0.9T: Δ_local = peak × (T - 0.9T) / (T - 0.7T) = peak/3 ≈ -2.67e7 rad/s.
    """
    if t_sustain is None:
        t_sustain = 0.7 * T
    if t <= t_sustain:
        return delta_local_peak
    if t <= T:
        return delta_local_peak * (T - t) / (T - t_sustain)
    return 0.0


def delta_local_schedule_triangle(
    t: float,
    delta_local_peak: float = DELTA_LOCAL_PEAK,
    T: float = T_EVOL,
) -> float:
    """Triangular local-detuning: ramp up to peak at T/2, then back to 0."""
    t_mid = 0.5 * T
    if t <= t_mid:
        return delta_local_peak * (t / t_mid)
    return delta_local_peak * (T - t) / (T - t_mid)


# ═══════════════════════════════════════════════════════════════════════════════
# Weight pattern (detuning coefficients)
# ═══════════════════════════════════════════════════════════════════════════════

def pattern_from_weights(weights: np.ndarray) -> np.ndarray:
    """Map node weights to [0, 1] detuning pattern coefficients.

    High weight (desirable to select) → small h → weak suppression.
    Low/negative weight (undesirable) → large h → strong suppression.

    h_k = (w_max - w_k) / (w_max - w_min)
    """
    w = np.asarray(weights, dtype=float)
    w_min, w_max = float(w.min()), float(w.max())
    if abs(w_max - w_min) < 1e-12:
        return np.full(len(w), 0.5)
    pattern = (w_max - w) / (w_max - w_min)
    return np.clip(pattern, 0.0, 1.0)


# ═══════════════════════════════════════════════════════════════════════════════
# Ising Hamiltonian energy computation
# ═══════════════════════════════════════════════════════════════════════════════

def compute_ising_energies(
    positions_m: np.ndarray,
    site_coeffs: np.ndarray,
    dg: float,
    dl: float,
    C6: float = C6_SI,
) -> np.ndarray:
    """Compute all 2^N Ising energy eigenvalues.

    H_Ising = -Σ_i Δ_i n_i + Σ_{i<j} (C₆ / r_ij⁶) n_i n_j
    with Δ_i = dg + dl · site_coeffs[i].

    Since H_Ising is diagonal in the computational basis, eigenvalues are
    simply E(s) for each bitstring s ∈ {0,…,2^N-1}.

    Uses vectorized numpy over a (2^N, N) bit-matrix — feasible up to N≈18.
    """
    N = len(positions_m)

    # Effective linear bias: a_i = -Δ_i (energy contribution when bit_i = 1)
    a = -(dg + dl * site_coeffs)  # (N,)

    # Interaction matrix V_ij = C₆ / r_ij⁶ (upper triangle only)
    V = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        pi = positions_m[i]
        for j in range(i + 1, N):
            d2 = ((pi - positions_m[j]) ** 2).sum()
            r6 = d2 * d2 * d2
            if r6 > 1e-100:
                V[i, j] = C6 / r6
                V[j, i] = V[i, j]

    n_states = 1 << N

    # Build (2^N, N) bit matrix — column c corresponds to bit (N-1-c) in MSB order
    bits = np.zeros((n_states, N), dtype=np.int8)
    indices = np.arange(n_states, dtype=np.int64)
    for col in range(N):
        mask = 1 << (N - 1 - col)
        bits[:, col] = ((indices & mask) != 0).astype(np.int8)

    # Linear energy: Σ_i a_i · bit_i
    E_lin = bits @ a  # (2^N,)

    # Quadratic energy: Σ_{i<j} V_ij · bit_i · bit_j
    E_quad = np.zeros(n_states, dtype=np.float64)
    for i in range(N):
        bi = bits[:, i]
        for j in range(i + 1, N):
            v = V[i, j]
            if abs(v) > 1e-15:
                E_quad += bi * bits[:, j] * v

    return E_lin + E_quad


def dense_eigh_ising(
    positions_m: np.ndarray,
    site_coeffs: np.ndarray,
    dg: float,
    dl: float,
    C6: float = C6_SI,
) -> tuple[np.ndarray, np.ndarray]:
    """Build dense 2^N × 2^N Ising matrix and diagonalize with scipy eigh.

    For N≤12, dense matrix is 4096×4096 ≈ 134 MB float64 → feasible.
    """
    from scipy.linalg import eigh as scipy_eigh

    energies = compute_ising_energies(positions_m, site_coeffs, dg, dl, C6)
    H = np.diag(energies).astype(np.float64)
    evals, evecs = scipy_eigh(H)
    return evals, evecs


# ═══════════════════════════════════════════════════════════════════════════════
# King-graph MWIS on the 2-module × 6-hour window
# ═══════════════════════════════════════════════════════════════════════════════

def build_small_king_graph(
    weights: np.ndarray,  # shape (N_MODULES, T_WINDOW)
    n_mod: int = N_MODULES,
    t_window: int = T_WINDOW,
    hour_offset: int = HOUR_OFFSET,
) -> tuple[nx.Graph, list[str]]:
    """Build King-graph MWIS on an n_mod×t_window grid.

    Nodes are "x_{m}_{h}" for module m, absolute hour h.
    Edges exist when Chebyshev distance = 1 (King adjacency).
    """
    G = nx.Graph()
    node_order: list[str] = []
    for m in range(n_mod):
        for t in range(t_window):
            h = hour_offset + t
            nd = f"x_{m}_{h}"
            G.add_node(nd, weight=float(weights[m, t]), module=m, hour=h)
            node_order.append(nd)

    for m in range(n_mod):
        for t in range(t_window):
            nd = f"x_{m}_{hour_offset + t}"
            for dm in (-1, 0, 1):
                for dt in (-1, 0, 1):
                    if dm == 0 and dt == 0:
                        continue
                    m2, t2 = m + dm, t + dt
                    if 0 <= m2 < n_mod and 0 <= t2 < t_window:
                        nd2 = f"x_{m2}_{hour_offset + t2}"
                        if not G.has_edge(nd, nd2):
                            G.add_edge(nd, nd2)

    return G, node_order


def solve_exact_mwis_king(G: nx.Graph) -> dict[str, Any]:
    """Exact MWIS on a King graph via HiGHS ILP.

    Uses scipy milp (same pattern as reformulation.solve_exact).
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix

    nodes = list(G.nodes())
    n = len(nodes)
    idx = {nd: i for i, nd in enumerate(nodes)}
    w = np.array([float(G.nodes[nd].get("weight", 0.0)) for nd in nodes])
    edges = list(G.edges())

    if edges:
        rows, cols, data_vals = [], [], []
        for ei, (u, v) in enumerate(edges):
            rows += [ei, ei]
            cols += [idx[u], idx[v]]
            data_vals += [1.0, 1.0]
        A = csr_matrix((data_vals, (rows, cols)), shape=(len(edges), n))
        cons = LinearConstraint(A, ub=np.ones(len(edges)))
    else:
        cons = None

    bounds = Bounds(lb=np.zeros(n), ub=np.ones(n))
    t0 = time.perf_counter()
    kwargs: dict[str, Any] = {
        "c": -w,
        "bounds": bounds,
        "integrality": np.ones(n),
        "options": {"time_limit": 30.0},
    }
    if cons is not None:
        kwargs["constraints"] = cons
    res = milp(**kwargs)
    elapsed = time.perf_counter() - t0

    if res.x is None:
        return {"status": "error", "value": None, "n_sel": 0, "selected": [], "time_s": elapsed}

    sol = np.round(res.x).astype(int)
    selected = [nodes[i] for i in range(n) if sol[i]]
    value = float(w @ sol)
    return {
        "status": "optimal" if res.success else "nonoptimal",
        "value": value,
        "n_sel": int(sol.sum()),
        "selected": selected,
        "time_s": elapsed,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# LP-dual weight computation
# ═══════════════════════════════════════════════════════════════════════════════

def compute_lp_dual_weights(day: str = DAY, *, use_real_lp: bool = False) -> np.ndarray | None:
    """Compute per-hour LP-dual weights for all 24 hours.

    Args:
        day: Day string (e.g. "2026-04-09").
        use_real_lp: If True, run the full LP sensitivity capture (~300s).
            If False, returns None immediately (caller should use synthetic).

    Returns:
        weights_24: shape (24,) array of LP-dual weights per hour,
        or None if LP solve failed/skipped.
    """
    if not use_real_lp:
        print("  Skipping real LP solve (use --real-lp to enable)")
        return None

    try:
        # Build the chrono_114 reference for the LP solve
        reference = build_chronological_fill_reference(target_on_hours=114)
        print("  Running LP sensitivity capture (may take ~300s)...")
        lp_result = solve_with_sensitivity(reference, day)

        if lp_result.get("status") != "optimal":
            print(f"  LP solve status: {lp_result.get('status')} — falling back to synthetic duals")
            return None

        # Extract pi from scenario data
        from quantum_energy.io import load_case
        case = load_case(day)
        pi = np.asarray(case.scenario_probabilities, dtype=float)

        dualfield = extract_duals(lp_result, pi)
        if dualfield.c5 is None or dualfield.c7 is None:
            print("  LP duals unavailable — falling back to synthetic duals")
            return None

        c5 = np.asarray(dualfield.c5, dtype=float)
        c7 = np.asarray(dualfield.c7, dtype=float)

        # Per-hour LP-dual weight: the marginal contribution of one module-hour
        weights_24 = MODULE_POWER_MW * c5 + H2_PER_MODULE_HOUR * c7
        print(f"  LP-dual weights range: [{weights_24.min():.1f}, {weights_24.max():.1f}]")
        return weights_24

    except Exception as exc:
        print(f"  LP dual computation failed: {exc}")
        return None


def compute_synthetic_lp_dual_weights(
    seed: int = 42,
    target_range: tuple[float, float] = (-100.0, 100.0),
) -> np.ndarray:
    """Compute synthetic LP-dual weights using random marginals.

    Generates a synthetic LP sensitivity block, extracts duals, and computes
    per-hour weights. The underlying RNG is fixed by seed for reproducibility.

    The synthetic weights are rescaled to approximately [target_range[0], target_range[1]].
    """
    # Generate synthetic sensitivity and extract duals
    sens = synthetic_lp_sensitivity(T=24, S=100, seed=seed)
    pi = np.full(100, 1.0 / 100.0, dtype=float)  # uniform scenario weights

    dualfield = extract_duals({"lp_sensitivity": sens, "status": "optimal"}, pi)
    c5 = np.asarray(dualfield.c5, dtype=float)
    c7 = np.asarray(dualfield.c7, dtype=float)

    weights_24 = MODULE_POWER_MW * c5 + H2_PER_MODULE_HOUR * c7

    # Rescale to target range
    w_min, w_max = weights_24.min(), weights_24.max()
    if abs(w_max - w_min) > 1e-12:
        t_min, t_max = target_range
        weights_24 = t_min + (weights_24 - w_min) / (w_max - w_min) * (t_max - t_min)

    return weights_24


# ═══════════════════════════════════════════════════════════════════════════════
# Build moves for derive_king_layout
# ═══════════════════════════════════════════════════════════════════════════════

def build_move_triples(
    weights_2d: np.ndarray,  # (N_MODULES, T_WINDOW)
) -> list[tuple[int, int, float]]:
    """Convert a 2D weight matrix to (module, hour, weight) triples.

    These triples are the input format expected by derive_king_layout().
    """
    moves: list[tuple[int, int, float]] = []
    for m in range(N_MODULES):
        for t in range(T_WINDOW):
            h = HOUR_OFFSET + t
            moves.append((m, h, float(weights_2d[m, t])))
    return moves


# ═══════════════════════════════════════════════════════════════════════════════
# Ground-truth diagnostic
# ═══════════════════════════════════════════════════════════════════════════════

def run_diagnostic(
    weights_2d: np.ndarray,
    params: dict[str, float],
    layout_result: dict[str, Any],
    node_order: list[str],
    king_graph: nx.Graph,
    mwis_solution: dict[str, Any],
    mwis_bitstring: str,
    mwis_index: int,
) -> dict[str, Any]:
    """Run the ground-truth gate: check if MWIS is a low-energy eigenstate.

    Tests at freeze (t=0.9T) and peak-bias (t=0.5T) time points.
    Also performs a full time sweep to find the encoding window.
    """
    # Extract parameters
    omega_max = params["omega_max"]
    det_start = params["det_start"]
    det_end = params["det_end"]
    delta_local_peak = params["delta_local_peak"]
    T = params["T"]
    plateau = params.get("plateau", True)

    # Select schedule type
    if plateau:
        dl_fn = lambda t: delta_local_schedule_plateau(t, delta_local_peak, T)
        schedule_type = "plateau"
    else:
        dl_fn = lambda t: delta_local_schedule_triangle(t, delta_local_peak, T)
        schedule_type = "triangle"

    # ── Prepare coordinates and site coefficients ──────────────────────────
    coords = layout_result["coords"]  # {move_id: (x_um, y_um)}
    # Build index: (module, hour) → (x, y)
    coord_index: dict[tuple[int, int], tuple[float, float]] = {}
    for mid, (x, y) in coords.items():
        # mid format: "on_m{module}_h{hour}" or "off_m{module}_h{hour}"
        parts = mid.split("_")
        try:
            mod_str = parts[1]
            hour_str = parts[2]
            cm = int(mod_str[1:])
            ch = int(hour_str[1:])
            coord_index[(cm, ch)] = (x, y)
        except (IndexError, ValueError):
            continue

    position_pairs: list[tuple[float, float]] = []
    for nd in node_order:
        # Node name: "x_{m}_{h}"
        nd_parts = nd.split("_")
        nm = int(nd_parts[1])
        nh = int(nd_parts[2])
        if (nm, nh) not in coord_index:
            raise ValueError(f"No coordinate found for node {nd} (module={nm}, hour={nh})")
        position_pairs.append(coord_index[(nm, nh)])

    positions_um = np.array(position_pairs, dtype=float)
    positions_m = positions_um * 1e-6  # convert µm → m for C₆ in SI

    # ── Build weight pattern ───────────────────────────────────────────────
    N = len(node_order)
    weights = np.array([float(king_graph.nodes[nd].get("weight", 0.0)) for nd in node_order], dtype=float)
    pattern = pattern_from_weights(weights)

    # ── Result container ───────────────────────────────────────────────────
    result: dict[str, Any] = {
        "n_atoms": N,
        "n_mod": N_MODULES,
        "t_window": T_WINDOW,
        "hour_offset": HOUR_OFFSET,
        "day": DAY,
        "n_edges": 0,  # filled later
        "mw_is_value": mwis_solution["value"],
        "mw_is_n_selected": mwis_solution["n_sel"],
        "mw_is_selected": sorted(mwis_solution["selected"]),
        "mw_is_bitstring": mwis_bitstring,
        "mw_is_index": mwis_index,
        "weights": {
            "min": float(weights.min()),
            "max": float(weights.max()),
            "n_positive": int((weights > 0).sum()),
        },
        "detuning_pattern": {
            "min": float(pattern.min()),
            "max": float(pattern.max()),
            "mean": float(pattern.mean()),
        },
        "schedule": {
            "omega_max": omega_max,
            "det_start": det_start,
            "det_end": det_end,
            "delta_local_peak": delta_local_peak,
            "T": T,
            "shape": schedule_type,
        },
        "time_points": {},
        "encoding_window_sweep": [],
        "layout": {
            "fov_ok": layout_result["fov_ok"],
            "x_min": layout_result["x_min"],
            "x_max": layout_result["x_max"],
            "y_min": layout_result["y_min"],
            "y_max": layout_result["y_max"],
            "min_spacing": layout_result["min_spacing"],
            "broken_edge_count": layout_result["broken_edge_count"],
        },
    }

    # ── Check at freeze and peak times ─────────────────────────────────────
    t_freeze = 0.90 * T
    t_peak_bias = 0.50 * T
    for label, t_pt in [("freeze", t_freeze), ("peak_bias", t_peak_bias)]:
        dg = delta_global_schedule(t_pt, det_start, det_end, T)
        dl = dl_fn(t_pt)
        omega = omega_schedule(t_pt, omega_max, T)

        t0 = time.perf_counter()
        energies = compute_ising_energies(positions_m, pattern, dg, dl, C6_SI)
        elapsed = time.perf_counter() - t0

        sorted_idx = np.argsort(energies)
        bottom_10_vals = energies[sorted_idx[:10]]
        bottom_10_indices = sorted_idx[:10].tolist()

        mwis_energy = energies[mwis_index]
        mwis_rank = int(np.sum(energies < mwis_energy))
        mwis_is_ground = (mwis_rank == 0)
        mwis_in_bottom_10 = (mwis_rank < 10)

        gap_to_mwis = mwis_energy - energies[sorted_idx[0]]
        degeneracy = int(np.sum(np.abs(energies - energies[sorted_idx[0]]) < 1e-10))

        # Decode ground state
        gs_idx = int(sorted_idx[0])
        gs_bits = "".join(
            "r" if (gs_idx >> (N - 1 - i)) & 1 else "g" for i in range(N)
        )
        gs_selected = [node_order[i] for i in range(N) if gs_bits[i] == "r"]
        gs_value = sum(
            float(king_graph.nodes[node_order[i]].get("weight", 0.0))
            for i in range(N) if gs_bits[i] == "r"
        )

        # Check if ground state is an independent set in the King graph
        gs_violations = 0
        for u, v in king_graph.edges():
            if u in set(gs_selected) and v in set(gs_selected):
                gs_violations += 1

        tp_result = {
            "t": float(t_pt),
            "t_T_ratio": float(t_pt / T),
            "delta_global": float(dg),
            "delta_local": float(dl),
            "omega": float(omega),
            "mw_is_ground_state": mwis_is_ground,
            "mw_is_in_bottom_10": mwis_in_bottom_10,
            "mw_is_rank": mwis_rank,
            "mw_is_energy": float(mwis_energy),
            "ground_state_energy": float(energies[sorted_idx[0]]),
            "gap_to_mwis_mev": float(gap_to_mwis * RADPS_TO_MEV),
            "degeneracy_count": degeneracy,
            "bottom_10_energies": [float(e) for e in bottom_10_vals],
            "bottom_10_indices": bottom_10_indices,
            "ground_state_bitstring": gs_bits,
            "ground_state_selected": gs_selected,
            "ground_state_value": float(gs_value),
            "ground_state_feasible_IS": gs_violations == 0,
            "ground_state_IS_violations": gs_violations,
            "n_states_searched": 1 << N,
            "diagonalization_elapsed_s": round(elapsed, 4),
        }

        if mwis_is_ground:
            tp_result["gate"] = "PASSED"
            tp_result["gate_note"] = "MWIS optimum is ground state"
        elif mwis_in_bottom_10:
            tp_result["gate"] = "PASSED (MARGINAL)"
            tp_result["gate_note"] = f"MWIS optimum rank={mwis_rank}, within bottom-10"
        else:
            tp_result["gate"] = "FAILED"
            tp_result["root_cause"] = "encoding_error"
            tp_result["gate_note"] = (
                f"MWIS optimum rank={mwis_rank} (>10); "
                f"gap={gap_to_mwis:.2e} rad/s. Encoding does not make MWIS a low-energy state."
            )

        result["time_points"][label] = tp_result

    # ── Full-H dense diagonalization (includes σ_x term) ───────────────────
    for label, t_pt in [("freeze", t_freeze), ("peak_bias", t_peak_bias)]:
        tp = result["time_points"][label]
        dg_full = delta_global_schedule(t_pt, det_start, det_end, T)
        dl_full = dl_fn(t_pt)
        omega_full = omega_schedule(t_pt, omega_max, T)

        energies_full = compute_ising_energies(positions_m, pattern, dg_full, dl_full, C6_SI)
        dim = 1 << N
        H_full = np.diag(energies_full).astype(np.complex128)
        half_om = omega_full / 2.0
        for k in range(N):
            mask = 1 << (N - 1 - k)
            for idx_val in range(dim):
                jdx = idx_val ^ mask
                H_full[idx_val, jdx] += half_om

        t0_full = time.perf_counter()
        from scipy.linalg import eigh as scipy_eigh
        evals_full, evecs_full = scipy_eigh(H_full)
        elapsed_full = time.perf_counter() - t0_full

        mwis_overlap_g0 = abs(evecs_full[mwis_index, 0]) ** 2
        mwis_ov = np.abs(evecs_full[mwis_index, :]) ** 2
        best_eig_idx = int(np.argmax(mwis_ov))
        best_overlap = float(mwis_ov[best_eig_idx])
        n_sig = int(np.sum(mwis_ov > 0.01))

        tp["full_H_eigh"] = {
            "dim": dim,
            "omega_MHz": round(float(omega_full / 1e6), 1),
            "elapsed_s": round(elapsed_full, 2),
            "ground_eigenvalue_MHz": round(float(evals_full[0] / 1e6), 3),
            "mw_is_g0_overlap": round(float(mwis_overlap_g0), 6),
            "mw_is_best_overlap": round(best_overlap, 6),
            "mw_is_best_eigenstate_idx": best_eig_idx,
            "n_eigenstates_gt_1pct_mwis": n_sig,
        }

    # ── Time sweep ─────────────────────────────────────────────────────────
    for t_frac in np.linspace(0.0, 1.0, 21):
        t_pt = t_frac * T
        dg = delta_global_schedule(t_pt, det_start, det_end, T)
        dl = dl_fn(t_pt)
        omega = omega_schedule(t_pt, omega_max, T)

        energies = compute_ising_energies(positions_m, pattern, dg, dl, C6_SI)
        mwis_energy = energies[mwis_index]
        mwis_rank = int(np.sum(energies < mwis_energy))
        gs_energy = energies[np.argsort(energies)[0]]

        result["encoding_window_sweep"].append({
            "t_T": round(float(t_frac), 2),
            "omega_MHz": round(float(omega / 1e6), 1),
            "delta_global_MHz": round(float(dg / 1e6), 1),
            "delta_local_MHz": round(float(dl / 1e6), 1),
            "mw_is_rank": mwis_rank,
            "mw_is_in_bottom_10": mwis_rank < 10,
            "mw_is_ground_state": mwis_rank == 0,
            "gap_to_ground_MHz": round(float((mwis_energy - gs_energy) / 1e6), 3),
        })

    # ── Summary ────────────────────────────────────────────────────────────
    freeze = result["time_points"]["freeze"]
    peak = result["time_points"]["peak_bias"]
    result["mw_is_ground_state"] = freeze["mw_is_ground_state"]
    result["mw_is_in_bottom_10"] = freeze["mw_is_in_bottom_10"]
    result["mw_is_rank"] = freeze["mw_is_rank"]
    result["gap_to_mwis_mev"] = freeze["gap_to_mwis_mev"]
    result["degeneracy_count"] = freeze["degeneracy_count"]
    result["t_peak"] = peak["t"]

    if freeze["gate"] == "FAILED":
        result["gate"] = "FAILED"
        result["root_cause"] = freeze.get("root_cause", "encoding_error")
    else:
        result["gate"] = freeze["gate"]

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Parameter recalibration sweep
# ═══════════════════════════════════════════════════════════════════════════════

def recalibrate_params(
    weights_2d: np.ndarray,
    layout_result: dict[str, Any],
    node_order: list[str],
    king_graph: nx.Graph,
    mwis_solution: dict[str, Any],
    mwis_bitstring: str,
    mwis_index: int,
) -> list[dict[str, Any]]:
    """Try alternative AHS parameter sets to improve MWIS encoding.

    Strategies:
    1. Increase |Δ_local_peak| to hardware max (-1.25e8)
    2. Reduce Δ_global sweep range (e.g. -5e7 → 0 instead of -7e7 → +9e7)
    3. Use plateau shape (sustain peak longer)
    4. Combine strategies
    """
    trials: list[dict[str, Any]] = [
        {"label": "sweep_B_plateau", "omega_max": OMEGA_MAX, "det_start": DET_START,
         "det_end": DET_END, "delta_local_peak": DELTA_LOCAL_PEAK, "T": T_EVOL, "plateau": True},
        {"label": "reduced_global_sweep", "omega_max": OMEGA_MAX, "det_start": -5.0e7,
         "det_end": 0.0, "delta_local_peak": DELTA_LOCAL_PEAK, "T": T_EVOL, "plateau": True},
        {"label": "hw_max_local", "omega_max": OMEGA_MAX, "det_start": DET_START,
         "det_end": DET_END, "delta_local_peak": HW_DELTA_LOCAL_MAX, "T": T_EVOL, "plateau": True},
        {"label": "hw_max_local_reduced_sweep", "omega_max": OMEGA_MAX, "det_start": -5.0e7,
         "det_end": 0.0, "delta_local_peak": HW_DELTA_LOCAL_MAX, "T": T_EVOL, "plateau": True},
        {"label": "neg_global_strong_local", "omega_max": OMEGA_MAX, "det_start": -9.0e7,
         "det_end": -7.0e7, "delta_local_peak": HW_DELTA_LOCAL_MAX, "T": T_EVOL, "plateau": True},
        {"label": "zero_global_strong_local", "omega_max": OMEGA_MAX, "det_start": 0.0,
         "det_end": 0.0, "delta_local_peak": HW_DELTA_LOCAL_MAX, "T": T_EVOL, "plateau": True},
        {"label": "narrow_zero_cross", "omega_max": OMEGA_MAX, "det_start": -3.0e7,
         "det_end": 3.0e7, "delta_local_peak": HW_DELTA_LOCAL_MAX, "T": T_EVOL, "plateau": True},
        {"label": "very_strong_local", "omega_max": OMEGA_MAX, "det_start": 0.0,
         "det_end": 0.0, "delta_local_peak": -2.0e8, "T": T_EVOL, "plateau": True},
        {"label": "sweep_B_triangle", "omega_max": OMEGA_MAX, "det_start": DET_START,
         "det_end": DET_END, "delta_local_peak": DELTA_LOCAL_PEAK, "T": T_EVOL, "plateau": False},
        {"label": "short_T_plateau", "omega_max": OMEGA_MAX, "det_start": -3.0e7,
         "det_end": 3.0e7, "delta_local_peak": HW_DELTA_LOCAL_MAX, "T": 2.0e-6, "plateau": True},
        {"label": "long_T_plateau", "omega_max": OMEGA_MAX, "det_start": -3.0e7,
         "det_end": 3.0e7, "delta_local_peak": HW_DELTA_LOCAL_MAX, "T": 6.0e-6, "plateau": True},
    ]

    results: list[dict[str, Any]] = []

    for trial in trials:
        params = {k: trial[k] for k in ("omega_max", "det_start", "det_end", "delta_local_peak", "T", "plateau")}
        result = run_diagnostic(weights_2d, params, layout_result, node_order,
                                king_graph, mwis_solution, mwis_bitstring, mwis_index)
        freeze = result["time_points"]["freeze"]

        results.append({
            "label": trial["label"],
            "params": params,
            "mw_is_in_bottom_10": freeze["mw_is_in_bottom_10"],
            "mw_is_rank": freeze["mw_is_rank"],
            "mw_is_ground_state": freeze["mw_is_ground_state"],
            "gap_to_mwis_mev": freeze["gap_to_mwis_mev"],
            "gate": freeze["gate"],
            "t_freeze_delta_global": freeze["delta_global"],
            "t_freeze_delta_local": freeze["delta_local"],
        })

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# JSON serialization
# ═══════════════════════════════════════════════════════════════════════════════

class _NumpyEncoder(json.JSONEncoder):
    """Handle numpy scalars and arrays in JSON serialization."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="T3: N=12 ground-truth encoding gate for 2-row folded AHS layout."
    )
    parser.add_argument("--real-lp", action="store_true",
                        help="Use real LP sensitivity capture (~300s) instead of synthetic duals")
    parser.add_argument("--output", default=str(ARTIFACT_PATH),
                        help=f"Output JSON path (default: {ARTIFACT_PATH})")
    args = parser.parse_args()

    output_path = Path(args.output)

    print("=" * 70)
    print("  T3: N=12 Ground-Truth Encoding Gate")
    print("  2-row folded AHS layout with LP-dual weights")
    print("=" * 70)

    # ── Step 1: Compute LP-dual weights ────────────────────────────────────
    print("\n[1/6] Computing LP-dual weights...")
    weights_24 = compute_lp_dual_weights(DAY, use_real_lp=args.real_lp)
    if weights_24 is None:
        print("  Using synthetic LP-dual weights (seed=42)")
        weights_24 = compute_synthetic_lp_dual_weights(seed=42)
        dual_source = "synthetic"
    else:
        dual_source = "real_lp"

    # Select 6-hour window
    weights_window = weights_24[HOUR_OFFSET : HOUR_OFFSET + T_WINDOW]
    print(f"  Window (hours {HOUR_OFFSET}-{HOUR_OFFSET + T_WINDOW - 1}): "
          f"weights [{weights_window.min():.1f}, {weights_window.max():.1f}]")

    # Build 2D weight matrix for 2 modules
    rng = np.random.default_rng(43)  # fixed seed for reproducibility
    weights_2d = np.zeros((N_MODULES, T_WINDOW), dtype=float)
    for m in range(N_MODULES):
        offset = rng.uniform(-10.0, 10.0)  # small module-specific bias
        for t in range(T_WINDOW):
            weights_2d[m, t] = weights_window[t] + offset

    print(f"  2D weights range: [{weights_2d.min():.1f}, {weights_2d.max():.1f}]")

    # ── Step 2: Build King graph and compute exact MWIS ────────────────────
    print("\n[2/6] Building King graph and computing exact MWIS...")
    G_king, node_order = build_small_king_graph(weights_2d)
    mwis = solve_exact_mwis_king(G_king)
    print(f"  Nodes: {G_king.number_of_nodes()}, Edges: {G_king.number_of_edges()}")
    print(f"  MWIS: value={mwis['value']:.1f}, n_sel={mwis['n_sel']}, "
          f"selected={sorted(mwis['selected'])}")

    # Convert MWIS to bitstring
    mwis_bitstring = "".join(
        "r" if nd in set(mwis["selected"]) else "g" for nd in node_order
    )
    mwis_index = 0
    for i, ch in enumerate(mwis_bitstring):
        if ch == "r":
            mwis_index |= (1 << (len(node_order) - 1 - i))
    print(f"  MWIS bitstring: {mwis_bitstring} (index={mwis_index})")

    mwis_set = set(mwis["selected"])
    is_violations = sum(1 for u, v in G_king.edges() if u in mwis_set and v in mwis_set)
    if is_violations > 0:
        print(f"  WARNING: MWIS solution has {is_violations} IS violations!")
    else:
        print("  MWIS is a valid independent set ✓")

    # ── Step 3: Derive 2-row folding layout ────────────────────────────────
    print("\n[3/6] Deriving 2-row folding layout...")
    moves = build_move_triples(weights_2d)
    layout = derive_king_layout(moves)
    print(f"  n_atoms={layout['n_atoms']}, fov_ok={layout['fov_ok']}, "
          f"broken_edges={layout['broken_edge_count']}")
    if not layout["fov_ok"]:
        print("  WARNING: FOV check failed — proceeding anyway for N=12 test")

    # ── Step 4: Run diagnostic with default Sweep B parameters ─────────────
    print("\n[4/6] Running ground-truth diagnostic (Sweep B plateau)...")
    default_params = {
        "omega_max": OMEGA_MAX,
        "det_start": DET_START,
        "det_end": DET_END,
        "delta_local_peak": DELTA_LOCAL_PEAK,
        "T": T_EVOL,
        "plateau": True,
    }
    result = run_diagnostic(
        weights_2d, default_params, layout, node_order, G_king, mwis, mwis_bitstring, mwis_index
    )
    result["n_edges"] = G_king.number_of_edges()
    result["dual_source"] = dual_source

    freeze = result["time_points"]["freeze"]
    peak = result["time_points"]["peak_bias"]
    print(f"\n  ── FREEZE (t={freeze['t_T_ratio']:.1f}T, "
          f"Δ_g={freeze['delta_global']:.1e}, Δ_l={freeze['delta_local']:.1e}) ──")
    print(f"  MWIS rank: {freeze['mw_is_rank']} / 4096")
    print(f"  MWIS in bottom-10: {freeze['mw_is_in_bottom_10']}")
    print(f"  MWIS ground state: {freeze['mw_is_ground_state']}")
    print(f"  Gap MWIS→ground: {freeze['gap_to_mwis_mev']:.2f} meV")
    print(f"  GATE: {freeze['gate']}")
    if not freeze["ground_state_feasible_IS"]:
        print(f"  ⚠ Ground state IS violations: {freeze['ground_state_IS_violations']}")

    print(f"\n  ── PEAK BIAS (t={peak['t_T_ratio']:.1f}T, "
          f"Δ_g={peak['delta_global']:.1e}, Δ_l={peak['delta_local']:.1e}) ──")
    print(f"  MWIS rank: {peak['mw_is_rank']} / 4096")
    print(f"  MWIS ground state: {peak['mw_is_ground_state']}")
    print(f"  Gap MWIS→ground: {peak['gap_to_mwis_mev']:.2f} meV")
    print(f"  GATE: {peak['gate']}")

    # ── Step 5: Recalibrate if needed ──────────────────────────────────────
    print("\n[5/6] Recalibrating AHS parameters...")
    recal_results = recalibrate_params(
        weights_2d, layout, node_order, G_king, mwis, mwis_bitstring, mwis_index
    )
    result["recalibration"] = recal_results

    best = max(recal_results, key=lambda r: (r["mw_is_in_bottom_10"], -r["mw_is_rank"]))
    print(f"\n  Best trial: {best['label']}")
    print(f"  MWIS in bottom-10: {best['mw_is_in_bottom_10']} (rank={best['mw_is_rank']})")
    print(f"  Gap: {best['gap_to_mwis_mev']:.2f} meV")

    # Determine recommended parameters
    all_passed = [r for r in recal_results if r["mw_is_in_bottom_10"]]
    recommended = best if not all_passed else all_passed[0]

    # ── Re-run full diagnostic with best parameters if better than default ──
    best_params = {
        "omega_max": recommended["params"]["omega_max"],
        "det_start": recommended["params"]["det_start"],
        "det_end": recommended["params"]["det_end"],
        "delta_local_peak": recommended["params"]["delta_local_peak"],
        "T": recommended["params"]["T"],
        "plateau": recommended["params"].get("plateau", True),
    }
    best_is_better = (recommended["mw_is_in_bottom_10"] and not freeze["mw_is_in_bottom_10"]) or \
                     (recommended["mw_is_in_bottom_10"] == freeze["mw_is_in_bottom_10"] and
                      recommended["mw_is_rank"] < freeze["mw_is_rank"])

    if best_is_better:
        # Store the default Sweep B result for comparison
        result["default_sweep_B"] = {"time_points": result["time_points"],
                                     "encoding_window_sweep": result["encoding_window_sweep"],
                                     "gate": result["gate"],
                                     "mw_is_rank": result["mw_is_rank"],
                                     "mw_is_in_bottom_10": result["mw_is_in_bottom_10"],
                                     "gap_to_mwis_mev": result["gap_to_mwis_mev"]}

        # Re-run with best params
        print(f"\n  Re-running full diagnostic with best params ({recommended['label']})...")
        best_result = run_diagnostic(
            weights_2d, best_params, layout, node_order, G_king, mwis, mwis_bitstring, mwis_index
        )
        best_result["n_edges"] = G_king.number_of_edges()
        best_result["dual_source"] = dual_source

        # Override top-level fields with best result
        result["time_points"] = best_result["time_points"]
        result["encoding_window_sweep"] = best_result["encoding_window_sweep"]
        result["schedule"] = best_result["schedule"]
        result["mw_is_ground_state"] = best_result["mw_is_ground_state"]
        result["mw_is_in_bottom_10"] = best_result["mw_is_in_bottom_10"]
        result["mw_is_rank"] = best_result["mw_is_rank"]
        result["gap_to_mwis_mev"] = best_result["gap_to_mwis_mev"]
        result["degeneracy_count"] = best_result["degeneracy_count"]
        result["t_peak"] = best_result["t_peak"]
        result["gate"] = best_result["gate"]
        if "root_cause" in best_result:
            result["root_cause"] = best_result["root_cause"]
        elif "root_cause" in result:
            del result["root_cause"]

        freeze = best_result["time_points"]["freeze"]
        peak = best_result["time_points"]["peak_bias"]
        print(f"  Calibrated freeze: rank={freeze['mw_is_rank']}, "
              f"in_bottom_10={freeze['mw_is_in_bottom_10']}, gate={freeze['gate']}")
    else:
        result["mw_is_in_bottom_10"] = freeze["mw_is_in_bottom_10"]
        result["mw_is_rank"] = freeze["mw_is_rank"]
        result["gap_to_mwis_mev"] = freeze["gap_to_mwis_mev"]

    result["recommended_params"] = {
        "omega_max": recommended["params"]["omega_max"],
        "delta_global_start": recommended["params"]["det_start"],
        "delta_global_end": recommended["params"]["det_end"],
        "delta_local_peak": recommended["params"]["delta_local_peak"],
        "T": recommended["params"]["T"],
        "plateau": recommended["params"].get("plateau", True),
        "label": recommended["label"],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, cls=_NumpyEncoder)
    print(f"  Saved: {output_path}")

    # ── Gate verdict ───────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    if result["mw_is_in_bottom_10"]:
        print("  GATE PASSED: MWIS optimum in bottom-10 eigenvalues")
    else:
        print(f"  GATE FAILED: MWIS optimum rank={result['mw_is_rank']} (>10)")
        print(f"  Recommended: {recommended['label']} (rank={recommended['mw_is_rank']})")
    print("=" * 70)


if __name__ == "__main__":
    main()
