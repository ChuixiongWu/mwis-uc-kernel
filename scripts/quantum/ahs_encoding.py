"""QuEra Aquila AHS Encoding — v3: Derive ALL physical parameters from actual Q.

Key improvement over v2 (run_quera_v2.py): ZERO hardcoded J literals.
Every physical parameter (a, b, r_NN, r_NNN, scale) is derived from the
actual J couplings read from Q.npz for each run.

Physics:
  - Rydberg interaction: V(r) = C₆/r⁶, blockade radius r_b ~ 8-10 µm
  - Ising J_ij → V(r_ij) via magnitude matching: V_NN ∝ |J_NN|
  - 2D zigzag layout: even hours on row 0 (y=0), odd hours on row 1 (y=b)
    - r_NN = √(a² + b²)  (NN across rows)
    - r_NNN = 2a           (NNN along same row)
  - Forward global detuning sweep: Δ(t) from -Δ_max to +Δ_max
  - Gauge fixing: BFS on J+J^T (symmetric) for each connected component
  - Site coefficients: local detuning pattern derived from h_g

Aquila hardware constraints:
  - Min atom spacing > 4 µm
  - Grid area: 75 × 76 µm
  - Δ_local(t) ≤ 0 (ShiftingField validator)
  - Δ_local start=end=0 (hardware constraint)
  - Position resolution: 1e-8 m (Decimal quantize)

Usage:
  # Derive layout and check feasibility for day 1
  python ahs_encoding.py --date 2026-04-01 --derive-only

  # Validate on small chains (6→12 atoms, local sim)
  python ahs_encoding.py --date 2026-04-01 --validate 6,8,10,12

  # Generate full report
  python ahs_encoding.py --date 2026-04-01 --report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Tuple, Dict, List, Optional

import numpy as np
import scipy.sparse as sp
import networkx as nx

# ─── Paths ─────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
OUR_WORK = PROJECT_ROOT.parent
PACKAGE_ROOT = OUR_WORK.parent / "q100_green_h2_commitment_v1"
STABLE_PROXY = PACKAGE_ROOT / "april_quantum_handoff" / "stable_proxy_daily"
RESULTS_DIR = OUR_WORK / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
EVIDENCE_DIR = OUR_WORK.parent / ".omo" / "evidence"

for d in [RESULTS_DIR, FIGURES_DIR, EVIDENCE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Rydberg & Hardware Constants (Aquila spec, SI units) ──────────
C6 = 5.42e-24                # rad · m⁶ / s  (Rydberg C₆ coefficient)
MIN_SPACING = 4.0e-6         # m  (minimum atom-atom spacing)
AREA = (75e-6, 76e-6)        # m  (Aquila grid: width × height)
DELTA_MAX_HW = 1.25e8        # rad/s = 125 rad/μs ≈ 19.9 MHz freq
RABI_MAX_HW = 1.58e7         # rad/s = 15.8 rad/μs ≈ 2.5 MHz freq
RES_POS = Decimal("0.00000001")  # 1e-8 m position resolution

# Anneal schedule defaults (rad/s)
EVOLUTION_TIME = 4.0e-6      # 4 μs (= T2/2 for Aquila)
RABI_MAX = 1.0e7             # 10 rad/μs ≈ 1.6 MHz, under hw max
DET_START = -8.0e7           # -80 rad/μs ≈ -12.7 MHz freq
DET_END = +8.0e7             # +80 rad/μs ≈ +12.7 MHz freq
DELTA_LOCAL_PEAK = -8.0e7    # -80 rad/μs (HARDWARE: must be ≤ 0)
V_NN_TARGET = 1.1e8          # Target V_NN ≈ 110 rad/μs ≈ 17.5 MHz freq


# ═══════════════════════════════════════════════════════════════════
# PHASE 0: Load & Classify QUBO
# ═══════════════════════════════════════════════════════════════════

def load_qubo_data(date: str) -> dict:
    """Load Q.npz, meta.json, var_labels.json for a given date.
    
    Args:
        date: Date string like '2026-04-01'
    
    Returns:
        dict with keys: Q (sparse matrix), meta (dict), labels (list),
        comps (list of lists), q_dir (Path)
    """
    q_dir = STABLE_PROXY / date / "q_matrix"
    if not q_dir.exists():
        raise FileNotFoundError(f"No Q data for date {date} at {q_dir}")
    
    Q = sp.load_npz(q_dir / "Q.npz")
    meta = json.loads((q_dir / "meta.json").read_text())
    labels = json.loads((q_dir / "var_labels.json").read_text())
    
    # Build connected components
    G = nx.Graph()
    G.add_nodes_from(range(Q.shape[0]))
    cx = Q.tocoo()
    for i, j, v in zip(cx.row, cx.col, cx.data):
        if i < j and abs(v) > 1e-12:
            G.add_edge(i, j)
    comps_raw = [sorted(c) for c in nx.connected_components(G)]
    
    # Sort components: EL (u_EL_X) first, then FC (u_FC_X)
    def comp_key(c):
        return labels[c[0]].split("_")[1]  # 'EL' or 'FC'
    comps = sorted(comps_raw, key=comp_key)
    
    return {
        "Q": Q, "meta": meta, "labels": labels, "comps": comps, "q_dir": q_dir
    }


def extract_couplings(Q, labels, comp: List[int]) -> dict:
    """Extract Ising J couplings from QUBO for a component.
    
    Args:
        Q: Sparse QUBO matrix
        labels: Variable labels list
        comp: List of variable indices in this component
    
    Returns:
        dict with keys: j_nn (float), j_nnn (float), n_atoms (int),
        kind ('zigzag_J1J2' or 'path_1d'), h (array), J (array)
    """
    n = len(comp)
    imap = {o: i for i, o in enumerate(comp)}
    cx = Q.tocoo()
    
    h = np.zeros(n)
    J = np.zeros((n, n))
    
    # Initialize h from diagonal
    for io in comp:
        i = imap[io]
        h[i] -= 0.5 * Q[io, io]
    
    # Process off-diagonal
    j_by_dh = {}
    for io, jo, v in zip(cx.row, cx.col, cx.data):
        if io >= jo or abs(v) < 1e-12:
            continue
        if io not in imap or jo not in imap:
            continue
        i, j = imap[io], imap[jo]
        j_val = 0.25 * v  # QUBO → Ising conversion
        J[i, j] += j_val
        h[i] -= 0.25 * v
        h[j] -= 0.25 * v
        
        dh = abs(int(labels[jo].split("_")[-1]) - int(labels[io].split("_")[-1]))
        j_by_dh.setdefault(dh, []).append(j_val)
    
    # Classify by coupling pattern
    nn_vals = j_by_dh.get(1, [])
    nnn_vals = j_by_dh.get(2, [])
    
    if len(nnn_vals) > 0:
        kind = "zigzag_J1J2"
        j_nn = abs(float(np.mean([abs(v) for v in nn_vals])))
        j_nnn = abs(float(np.mean([abs(v) for v in nnn_vals])))
    else:
        kind = "path_1d"
        j_nn = abs(float(np.mean([abs(v) for v in nn_vals])))
        j_nnn = 0.0
    
    return {
        "kind": kind,
        "n_atoms": n,
        "j_nn": j_nn,
        "j_nnn": j_nnn,
        "h": h,
        "J": J,
        "imap": imap,
        "nn_count": len(nn_vals),
        "nnn_count": len(nnn_vals),
    }


# ═══════════════════════════════════════════════════════════════════
# PHASE 1: Gauge Fixing (BFS on symmetric J)
# ═══════════════════════════════════════════════════════════════════

def gauge_fix(h: np.ndarray, J: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BFS gauge fix on J+J^T. 
    
    Assumes all cycles in J-graph are unfrustrated (product of signs = +1).
    For EL J1-J2 chain: triangles (t,t+1,t+2) have signs (-,-,+), product +1 ✓
    
    Returns:
        h_g: gauged local fields (s_i * h_i)
        J_g: gauged couplings (all > 0)
        s: gauge vector ∈ {±1}^n s.t. z = s * z_gauged
    """
    n = len(h)
    J_sym = J + J.T
    s = np.ones(n)
    visited = set()
    
    for start in range(n):
        if start in visited:
            continue
        visited.add(start)
        queue = [start]
        while queue:
            i = queue.pop(0)
            for j in range(n):
                if j in visited or abs(J_sym[i, j]) < 1e-12:
                    continue
                s[j] = s[i] * np.sign(J_sym[i, j])
                visited.add(j)
                queue.append(j)
    
    # Apply gauge: J_g[i,j] = s[i] * s[j] * J[i,j]
    J_g = np.zeros_like(J)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(J[i, j]) > 1e-12:
                J_g[i, j] = s[i] * s[j] * J[i, j]
    
    # Verify all J_g > 0
    negative_edges = sum(1 for i in range(n) for j in range(i + 1, n)
                         if abs(J_g[i, j]) > 1e-12 and J_g[i, j] < -1e-9)
    if negative_edges > 0:
        raise RuntimeError(
            f"Gauge fix inconsistent: {negative_edges} negative edges remain "
            f"(frustrated cycles detected)"
        )
    
    h_g = s * h
    return h_g, J_g, s


# ═══════════════════════════════════════════════════════════════════
# PHASE 2: 2D Zigzag Layout — Derived from Actual J Couplings
# ═══════════════════════════════════════════════════════════════════

def derive_zigzag_layout(j_nn: float, j_nnn: float, n_atoms: int,
                         scale: Optional[float] = None) -> dict:
    """Derive 2D zigzag layout from NN and NNN Ising couplings.
    
    Geometry (v2 zigzag):
      Row 0 (y=0): atoms at even-hour positions → x = 0, 2a, 4a, ...
      Row 1 (y=b): atoms at odd-hour positions  → x = a, 3a, 5a, ...
    
    - NN (across rows):  r_NN  = √(a² + b²) → V_NN  = C₆/r_NN⁶
    - NNN (within row):  r_NNN = 2a        → V_NNN = C₆/r_NNN⁶
    
    Ratio constraint: V_NN / V_NNN = |j_nn| / |j_nnn|
    → (r_NNN / r_NN)⁶ = |j_nn| / |j_nnn|
    → r_NNN = r_NN · (|j_nn| / |j_nnn|)^(1/6)
    
    Scale: V_NN = scale · 4 · |j_nn| (matching Ising energy to Rydberg strength)
    
    Args:
        j_nn: NN Ising coupling magnitude (e.g., 375.0)
        j_nnn: NNN Ising coupling magnitude (e.g., 300.0)
        n_atoms: Number of atoms in component (e.g., 24)
        scale: Energy scale factor. If None, auto-computed from V_NN_TARGET.
    
    Returns:
        dict with keys: positions (n×2 array), a_um, b_um, r_nn_um, r_nnn_um,
        scale, V_NN_rad_s, V_NN_MHz, V_NNN_rad_s, V_NNN_MHz,
        extent_um, fits_aquila, min_spacing_um, min_spacing_ok,
        ratio, ratio_achieved, layout_errors
    """
    if j_nnn < 1e-12:
        return _derive_1d_layout(j_nn, n_atoms, scale)
    
    # Auto-compute scale to hit V_NN_TARGET
    if scale is None:
        scale = V_NN_TARGET / (4.0 * j_nn)
    
    # Target Rydberg energies
    V_NN = 4.0 * j_nn * scale
    V_NNN = 4.0 * j_nnn * scale
    
    # Target distances from Rydberg potential
    r_NN = (C6 / V_NN) ** (1.0 / 6.0)
    
    # NNN distance from ratio constraint
    ratio = j_nn / j_nnn
    r_NNN = r_NN * (ratio ** (1.0 / 6.0))
    
    # Zigzag geometry: r_NNN = 2a, r_NN = √(a² + b²)
    a = r_NNN / 2.0
    r_nn_sq_check = r_NN ** 2 - a ** 2
    
    layout_errors = []
    if r_nn_sq_check < 0:
        layout_errors.append(
            f"Impossible geometry: r_NN²={r_NN**2*1e12:.3f} < a²={a**2*1e12:.3f} μm². "
            f"J_NN/J_NNN ratio too small for zigzag (need ratio > 1 for feasible b)."
        )
        # Fall back by minimizing error
        b = 0.0
        r_nn_actual = a  # if b=0, atoms are collinear
        layout_errors.append(f"Falling back to 1D layout with b=0 (r_NN = a).")
    else:
        b = np.sqrt(r_nn_sq_check)
    
    r_nn_actual = np.sqrt(a ** 2 + b ** 2)
    
    # Build positions: even hours on row 0, odd on row 1
    positions = np.zeros((n_atoms, 2))
    for t in range(n_atoms):
        x = t * a
        y = (t % 2) * b
        positions[t] = [x, y]
    
    # Feasibility checks
    extent_x = (n_atoms - 1) * a
    extent_y = b
    
    # Find minimum inter-atom distance
    min_dist = float('inf')
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            d = np.linalg.norm(positions[i] - positions[j])
            if d < min_dist:
                min_dist = d
    
    fits_area = extent_x <= AREA[0] and extent_y <= AREA[1]
    min_spacing_ok = min_dist > MIN_SPACING
    r_nn_ok = r_nn_actual > MIN_SPACING
    
    if not fits_area:
        layout_errors.append(
            f"Layout extent {extent_x*1e6:.1f}×{extent_y*1e6:.1f} μm "
            f"exceeds Aquila grid {AREA[0]*1e6:.0f}×{AREA[1]*1e6:.0f} μm"
        )
    if not min_spacing_ok:
        layout_errors.append(
            f"Minimum atom spacing {min_dist*1e6:.3f} μm ≤ {MIN_SPACING*1e6:.0f} μm"
        )
    if not r_nn_ok:
        layout_errors.append(
            f"NN distance {r_nn_actual*1e6:.3f} μm ≤ {MIN_SPACING*1e6:.0f} μm"
        )
    
    # Compute actual ratio achieved at these positions
    V_nn_actual = C6 / r_nn_actual ** 6
    V_nnn_actual = C6 / (2.0 * a) ** 6
    
    return {
        "positions": positions,
        "a_um": a * 1e6,
        "b_um": b * 1e6,
        "r_nn_um": r_nn_actual * 1e6,
        "r_nnn_um": (2.0 * a) * 1e6,
        "scale": scale,
        "V_NN_rad_s": V_NN,
        "V_NN_MHz": V_NN / (2 * np.pi * 1e6),
        "V_NNN_rad_s": V_NNN,
        "V_NNN_MHz": V_NNN / (2 * np.pi * 1e6),
        "extent_um": (float(extent_x * 1e6), float(extent_y * 1e6)),
        "fits_aquila": bool(fits_area),
        "min_spacing_um": float(min_dist * 1e6),
        "min_spacing_ok": bool(min_spacing_ok),
        "r_nn_ok": bool(r_nn_ok),
        "feasible": bool(fits_area and min_spacing_ok and r_nn_ok),
        "ratio_target": float(ratio),
        "ratio_achieved": float((r_NNN / r_nn_actual) ** 6),
        "ratio_error_pct": float(abs((r_NNN / r_nn_actual) ** 6 - ratio) / ratio * 100),
        "V_nn_actual_rad_s": float(V_nn_actual),
        "V_nnn_actual_rad_s": float(V_nnn_actual),
        "layout_errors": layout_errors,
    }


def _derive_1d_layout(j_nn: float, n_atoms: int,
                      scale: Optional[float] = None) -> dict:
    """Derive 1D layout for FC path-graph components (no NNN couplings)."""
    if scale is None:
        scale = V_NN_TARGET / (4.0 * j_nn)
    
    V_NN = 4.0 * j_nn * scale
    r_NN = (C6 / V_NN) ** (1.0 / 6.0)
    a = r_NN
    
    positions = np.zeros((n_atoms, 2))
    for t in range(n_atoms):
        positions[t] = [t * a, 0.0]
    
    extent_x = (n_atoms - 1) * a
    fits = extent_x <= AREA[0] and 0 <= AREA[1]
    min_spacing_ok = r_NN > MIN_SPACING
    
    return {
        "positions": positions,
        "a_um": a * 1e6,
        "b_um": 0.0,
        "r_nn_um": r_NN * 1e6,
        "r_nnn_um": float('nan'),
        "scale": scale,
        "V_NN_rad_s": V_NN,
        "V_NN_MHz": V_NN / (2 * np.pi * 1e6),
        "V_NNN_rad_s": 0.0,
        "V_NNN_MHz": 0.0,
        "extent_um": (float(extent_x * 1e6), 0.0),
        "fits_aquila": bool(fits),
        "min_spacing_um": float(r_NN * 1e6),
        "min_spacing_ok": bool(min_spacing_ok),
        "r_nn_ok": bool(min_spacing_ok),
        "feasible": bool(fits and min_spacing_ok),
        "ratio_target": float('nan'),
        "ratio_achieved": float('nan'),
        "ratio_error_pct": float('nan'),
        "V_nn_actual_rad_s": float(V_NN),
        "V_nnn_actual_rad_s": 0.0,
        "layout_errors": (
            [] if (fits and min_spacing_ok)
            else [f"1D layout: extent={extent_x*1e6:.1f}μm, "
                  f"{'fits' if fits else 'EXCEEDS'} 75μm grid, "
                  f"r_NN={r_NN*1e6:.1f}μm {'>' if min_spacing_ok else '<='} 4μm"]
        ),
    }


# ═══════════════════════════════════════════════════════════════════
# PHASE 3: Site Coefficients (Local Detuning Pattern)
# ═══════════════════════════════════════════════════════════════════

def compute_site_coeffs(h_g: np.ndarray) -> np.ndarray:
    """Compute local detuning pattern from gauged local fields.
    
    Pattern h_k ∈ [0, 1]:
      - h_g most NEGATIVE (wants z=+1 / |g⟩ in gauged Ising) → pattern=1
      - h_g most POSITIVE (wants z=-1 / |r⟩) → pattern=0
    
    HARDWARE: Δ_local(t) ≤ 0 (validator constraint).
    H_shift = -Δ_local · h_pattern · |r⟩⟨r|
    With Δ_local negative and h_pattern positive → positive contribution 
    to Rydberg energy → DISFAVORS Rydberg → pushes biased atoms to ground.
    
    So high-pattern sites get pushed to |g⟩; zero-pattern sites are free
    to be Rydberg (driven by global Δ_end + blockade dynamics).
    
    Args:
        h_g: Gauged local fields (after gauge fix)
    
    Returns:
        pattern: Array of coefficients ∈ [0, 1]
    """
    h_min, h_max = float(np.min(h_g)), float(np.max(h_g))
    if h_max - h_min < 1e-9:
        return np.full(len(h_g), 0.5)
    pattern = (h_max - h_g) / (h_max - h_min)
    return np.clip(pattern, 0.0, 1.0)


# ═══════════════════════════════════════════════════════════════════
# PHASE 4: Build AHS Program (Forward Detuning Sweep)
# ═══════════════════════════════════════════════════════════════════

def build_ahs_program(positions: np.ndarray,
                      site_coeffs: Optional[np.ndarray] = None,
                      omega_max: float = RABI_MAX,
                      det_start: float = DET_START,
                      det_end: float = DET_END,
                      delta_local_peak: float = DELTA_LOCAL_PEAK,
                      T: float = EVOLUTION_TIME):
    """Build Braket AHS program with forward detuning sweep.
    
    Schedule:
      Ω: 0 → omega_max (0 < t < 0.1T), hold, → 0 (0.9T < t < T)
      Δ_global: det_start (t=0) → det_end (t=T), linear ramp
      Δ_local (if site_coeffs given):
        values=[0, delta_local_peak, 0] at times=[0, T/2, T]
        pattern=site_coeffs ∈ [0, 1]
    
    Forward sweep (Δ: negative → positive):
      - t=0: Δ < 0 strongly favors |g⟩ (ground state)
      - t≈T/2: Δ crosses 0, driving field Ω pushes to Rydberg
      - t=T: Δ > 0 favors ordered Rydberg pattern |r⟩
    
    Returns:
        AnalogHamiltonianSimulation ready for LocalSimulator("braket_ahs")
    """
    from braket.ahs.atom_arrangement import AtomArrangement
    from braket.ahs.driving_field import DrivingField
    from braket.ahs.shifting_field import ShiftingField
    from braket.ahs.field import Field
    from braket.timings.time_series import TimeSeries
    from braket.ahs.pattern import Pattern
    from braket.ahs.hamiltonian import Hamiltonian
    from braket.ahs.analog_hamiltonian_simulation import AnalogHamiltonianSimulation

    n = len(positions)
    
    # Register: quantize positions to 1e-8 m
    reg = AtomArrangement()
    for i in range(n):
        x = Decimal(str(float(positions[i][0]))).quantize(RES_POS, rounding=ROUND_HALF_UP)
        y = Decimal(str(float(positions[i][1]))).quantize(RES_POS, rounding=ROUND_HALF_UP)
        reg.add((x, y))

    # Driving field: Ω(t) trapezoid
    ts_omega = TimeSeries()
    ts_omega.put(0.0, 0.0)
    ts_omega.put(T * 0.1, omega_max)
    ts_omega.put(T * 0.9, omega_max)
    ts_omega.put(T, 0.0)

    ts_phase = TimeSeries()
    ts_phase.put(0.0, 0.0)
    ts_phase.put(T, 0.0)

    # Global detuning: linear sweep
    ts_det = TimeSeries()
    ts_det.put(0.0, det_start)
    ts_det.put(T, det_end)

    pat_global = Pattern(series=[1.0] * n)
    df = DrivingField(
        amplitude=Field(time_series=ts_omega, pattern=pat_global),
        phase=Field(time_series=ts_phase, pattern=pat_global),
        detuning=Field(time_series=ts_det, pattern=pat_global),
    )
    terms = [df]

    # Local detuning: peak at T/2, zero at ends
    if site_coeffs is not None:
        sf = ShiftingField.from_lists(
            times=[0.0, T * 0.5, T],
            values=[0.0, float(delta_local_peak), 0.0],
            pattern=[float(c) for c in site_coeffs],
        )
        terms.append(sf)

    return AnalogHamiltonianSimulation(
        register=reg, hamiltonian=Hamiltonian(terms=terms)
    )


# ═══════════════════════════════════════════════════════════════════
# PHASE 5: Submit & Decode
# ═══════════════════════════════════════════════════════════════════

def submit_ahs(program, n_shots: int, use_local: bool = True) -> Tuple:
    """Submit AHS program and return (result, task_id)."""
    if use_local:
        from braket.devices import LocalSimulator
        device = LocalSimulator("braket_ahs")
        task = device.run(program, shots=n_shots)
        return task.result(), "local"
    else:
        # Real Aquila — requires AWS credentials + S3 bucket
        from braket.aws import AwsDevice
        from braket.experimental_capabilities import EnableExperimentalCapability
        AQUILA_ARN = "arn:aws:braket:us-east-1::device/qpu/quera/Aquila"
        S3_BUCKET = "amazon-braket-mqe-000000000000"
        device = AwsDevice(AQUILA_ARN)
        with EnableExperimentalCapability("ALL"):
            task = device.run(
                program, shots=n_shots,
                s3_destination_folder=(S3_BUCKET, "ahs-encoding-v3")
            )
        tid = task.id
        while task.state() not in ("COMPLETED", "FAILED", "CANCELLED"):
            time.sleep(10)
        result = task.result() if task.state() == "COMPLETED" else None
        return result, tid


def decode_counts(result, n_atoms: int) -> Optional[Counter]:
    """Extract measurement counts. 'r' = Rydberg (n=1), 'g' = ground (n=0)."""
    if result is None:
        return None
    return Counter(result.get_counts())


def bitstring_to_z_gauged(bs: str) -> np.ndarray:
    """'r' → z_gauged=-1, 'g' → z_gauged=+1."""
    return np.array([-1 if c == "r" else 1 for c in bs])


def z_gauged_to_x_qubo(z_gauged: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Apply gauge z = s * z_gauged, then x = (1-z)/2."""
    z = s * z_gauged
    return ((1 - z) / 2).astype(int)


# ═══════════════════════════════════════════════════════════════════
# PHASE 6: Classical Reference (SA)
# ═══════════════════════════════════════════════════════════════════

def solve_classical(h: np.ndarray, J: np.ndarray,
                    n_restarts: int = 500, seed: int = 42) -> Tuple[float, np.ndarray]:
    """SA-like local search for Ising energy minimum (reference solution)."""
    n = len(h)
    rng = np.random.default_rng(seed)
    J_sym = J + J.T
    
    def energy(z):
        return float(z @ h + 0.5 * z @ J_sym @ z)
    
    best_e = float("inf")
    best_z = None
    for _ in range(n_restarts):
        z = rng.choice([-1, 1], size=n)
        improved = True
        while improved:
            improved = False
            for k in range(n):
                z[k] *= -1
                e_new = energy(z)
                z[k] *= -1
                if e_new < energy(z) - 1e-9:
                    z[k] *= -1
                    improved = True
        e = energy(z)
        if e < best_e:
            best_e, best_z = e, z.copy()
    return best_e, best_z


# ═══════════════════════════════════════════════════════════════════
# PHASE 7: Validation & Reporting
# ═══════════════════════════════════════════════════════════════════

def hour_of_local(labels_comp: List[str]) -> np.ndarray:
    """Extract hour ordering from labels like 'u_EL_0_5' → hour 5."""
    return np.array([int(lab.split("_")[-1]) for lab in labels_comp])


def make_subproblem(comp: List[int], labels: List[str],
                    n_hours: int) -> List[int]:
    """Take first n_hours hours of a component."""
    hours = hour_of_local([labels[i] for i in comp])
    keep_mask = hours < n_hours
    return [comp[i] for i in range(len(comp)) if keep_mask[i]]


def validate_small_chain(data: dict, comp_idx: int, n_hours: int,
                         n_shots: int = 500) -> dict:
    """Validate AHS encoding on a small sub-chain using local simulator.
    
    Args:
        data: Output from load_qubo_data()
        comp_idx: Component index (0-5 for EL)
        n_hours: Number of hours to include (6, 8, 10, 12)
        n_shots: Number of measurement shots
    
    Returns:
        dict with validation results
    """
    Q = data["Q"]
    labels = data["labels"]
    comp = data["comps"][comp_idx]
    
    sub = make_subproblem(comp, labels, n_hours)
    n = len(sub)
    
    # Extract couplings
    couplings = extract_couplings(Q, labels, sub)
    j_nn = couplings["j_nn"]
    j_nnn = couplings["j_nnn"]
    h_ising = couplings["h"]
    J_ising = couplings["J"]
    
    # Gauge fix
    h_g, J_g, s = gauge_fix(h_ising, J_ising)
    
    # Derive layout
    layout = derive_zigzag_layout(j_nn, j_nnn, n)
    positions = layout["positions"]
    
    # Re-order positions by hour
    sub_hours = hour_of_local([labels[i] for i in sub])
    hour_order = np.argsort(sub_hours)
    positions_sorted = positions[hour_order]
    
    # Site coefficients
    h_g_sorted = h_g[hour_order]
    pattern = compute_site_coeffs(h_g_sorted)
    
    # Classical reference (SA uses sub order = comp order)
    sa_e, sa_z = solve_classical(h_ising, J_ising)
    z_g_sa_comp = s * sa_z  # in comp order
    
    # Reorder SA solution to hour order for comparison with AHS
    z_g_sa = z_g_sa_comp[hour_order]  # now in hour order
    
    # Build & run AHS (atoms in hour order)
    prog = build_ahs_program(positions_sorted, site_coeffs=pattern)
    t0 = time.perf_counter()
    result, _ = submit_ahs(prog, n_shots, use_local=True)
    elapsed = time.perf_counter() - t0
    
    counts = decode_counts(result, n)
    if counts is None:
        return {"error": "No simulation results"}
    
    # Analyze results (AHS bitstrings are in hour order)
    total_shots = sum(counts.values())
    sorted_counts = sorted(counts.items(), key=lambda x: -x[1])
    
    # Top-1 analysis
    bs_top1, cnt_top1 = sorted_counts[0]
    z_g_top1 = bitstring_to_z_gauged(bs_top1)
    match_top1 = int(np.sum(z_g_top1 == z_g_sa))
    conc_top1 = cnt_top1 / total_shots
    
    # Top-3 analysis: check if SA optimum (in hour order) is in top 3
    in_top3 = False
    for rank, (bs_i, cnt_i) in enumerate(sorted_counts[:3]):
        z_i = bitstring_to_z_gauged(bs_i)
        if np.array_equal(z_i, z_g_sa):
            in_top3 = True
            break
    
    # Recovery analysis
    recovery = {
        f"top-{k+1}": {
            "bitstring": sorted_counts[k][0] if k < len(sorted_counts) else "",
            "count": sorted_counts[k][1] if k < len(sorted_counts) else 0,
            "concentration": sorted_counts[k][1] / total_shots if k < len(sorted_counts) else 0,
            "match_sa": int(np.sum(
                bitstring_to_z_gauged(sorted_counts[k][0]) == z_g_sa
            )) if k < len(sorted_counts) else 0,
            "match_pct": (
                int(np.sum(bitstring_to_z_gauged(sorted_counts[k][0]) == z_g_sa)) / n * 100
            ) if k < len(sorted_counts) else 0,
        }
        for k in range(min(5, len(sorted_counts)))
    }
    
    return {
        "n_atoms": n,
        "n_shots": n_shots,
        "sim_time_s": round(elapsed, 1),
        "j_nn": float(j_nn),
        "j_nnn": float(j_nnn),
        "sa_energy": float(sa_e),
        "layout": {
            "a_um": layout["a_um"],
            "b_um": layout["b_um"],
            "r_nn_um": layout["r_nn_um"],
            "r_nnn_um": layout["r_nnn_um"],
            "feasible": layout["feasible"],
        },
        "top1_concentration": float(conc_top1),
        "top1_match_sa": match_top1,
        "top1_match_pct": float(match_top1 / n * 100),
        "sa_opt_in_top3": bool(in_top3),
        "unique_bitstrings": len(counts),
        "recovery_top5": recovery,
    }


def validate_small_chains(data: dict, sizes: List[int],
                          n_shots: int = 500, comp_idx: int = 0) -> List[dict]:
    """Run AHS validation sweep across multiple sub-chain sizes.
    
    Returns list of per-size result dicts.
    """
    results = []
    for n_hours in sizes:
        print(f"\n{'─'*60}")
        print(f"  Validating {n_hours}-atom sub-chain (comp {comp_idx})...")
        
        r = validate_small_chain(data, comp_idx, n_hours, n_shots)
        if "error" in r:
            print(f"  ERROR: {r['error']}")
        else:
            print(f"  Top-1: {r['top1_concentration']*100:.1f}% concentration, "
                  f"{r['top1_match_sa']}/{r['n_atoms']} match SA")
            print(f"  SA optimum in top-3: {r['sa_opt_in_top3']}")
            print(f"  Unique bitstrings: {r['unique_bitstrings']}")
            print(f"  Sim time: {r['sim_time_s']:.1f}s")
        results.append(r)
        sys.stdout.flush()
    return results


def generate_report(data: dict, date: str,
                    validation_results: Optional[List[dict]] = None) -> dict:
    """Generate comprehensive AHS encoding report.
    
    Returns:
        dict with all layout derivations, feasibility checks, and validation data.
    """
    Q = data["Q"]
    labels = data["labels"]
    comps = data["comps"]
    
    components = []
    for ci, comp in enumerate(comps):
        couplings = extract_couplings(Q, labels, comp)
        j_nn = couplings["j_nn"]
        j_nnn = couplings["j_nnn"]
        kind = couplings["kind"]
        
        if kind == "zigzag_J1J2":
            layout = derive_zigzag_layout(j_nn, j_nnn, couplings["n_atoms"])
        else:
            layout = _derive_1d_layout(j_nn, couplings["n_atoms"])
        
        prefix = labels[comp[0]].rsplit("_", 1)[0]
        
        comp_info = {
            "index": ci,
            "name": prefix,
            "kind": kind,
            "n_atoms": couplings["n_atoms"],
            "j_nn": float(j_nn),
            "j_nnn": float(j_nnn),
            "nn_edges": couplings["nn_count"],
            "nnn_edges": couplings["nnn_count"],
            "layout": {k: v for k, v in layout.items()
                      if k not in ("positions", "layout_errors")},
            "layout_errors": layout.get("layout_errors", []),
        }
        components.append(comp_info)
    
    report = {
        "date": date,
        "q_source": str(data["q_dir"]),
        "n_variables": data["meta"]["n_variables"],
        "n_components": len(comps),
        "hardware_params": {
            "C6_rad_m6_s": C6,
            "min_spacing_um": MIN_SPACING * 1e6,
            "grid_um": (AREA[0] * 1e6, AREA[1] * 1e6),
            "delta_max_rad_s": DELTA_MAX_HW,
            "rabi_max_rad_s": RABI_MAX_HW,
        },
        "schedule_params": {
            "evolution_time_us": EVOLUTION_TIME * 1e6,
            "rabi_max_rad_s": RABI_MAX,
            "det_start_rad_s": DET_START,
            "det_end_rad_s": DET_END,
            "delta_local_peak_rad_s": DELTA_LOCAL_PEAK,
            "V_NN_target_rad_s": V_NN_TARGET,
        },
        "components": components,
    }
    
    if validation_results is not None:
        report["validation"] = {
            "comp_idx": 0,
            "sizes": [r["n_atoms"] for r in validation_results],
            "n_shots": validation_results[0]["n_shots"] if validation_results else 0,
            "results": validation_results,
        }
        
        # Compute pass/fail against targets
        if validation_results:
            pass_6atom = any(
                r["n_atoms"] == 6 and r.get("top1_concentration", 0) >= 0.5
                for r in validation_results
            )
            pass_8atom = any(
                r["n_atoms"] == 8 and r.get("sa_opt_in_top3", False)
                for r in validation_results
            )
            report["validation"]["targets"] = {
                "6atom_top1_conc_ge_0.5": bool(pass_6atom),
                "8atom_optimum_in_top3": bool(pass_8atom),
                "all_passed": bool(pass_6atom and pass_8atom),
            }
    
    return report


# ═══════════════════════════════════════════════════════════════════
# PHASE 8: Layout Diagram
# ═══════════════════════════════════════════════════════════════════

def plot_zigzag_layout(layout: dict, title: str = "",
                       save_path: Optional[Path] = None):
    """Generate a matplotlib diagram of the 2D zigzag layout."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib not available, skipping plot.")
        return
    
    positions = layout["positions"]
    n = len(positions)
    
    fig, ax = plt.subplots(figsize=(12, 4))
    
    # Plot atoms
    colors = ['#2196F3' if i % 2 == 0 else '#FF5722' for i in range(n)]
    sizes = [80 + 40 * (n - i) / n for i in range(n)]
    ax.scatter(positions[:, 0] * 1e6, positions[:, 1] * 1e6,
               c=colors, s=sizes, edgecolors='black', linewidth=0.5, zorder=5)
    
    # Label atoms
    for i in range(n):
        ax.annotate(str(i), (positions[i, 0] * 1e6, positions[i, 1] * 1e6),
                    textcoords="offset points", xytext=(0, 10),
                    ha='center', fontsize=7, fontweight='bold')
    
    # Draw NN edges (across rows)
    for i in range(n - 1):
        if i % 2 == 0:  # even→odd = cross-row NN
            x = [positions[i, 0] * 1e6, positions[i + 1, 0] * 1e6]
            y = [positions[i, 1] * 1e6, positions[i + 1, 1] * 1e6]
            ax.plot(x, y, 'gray', linewidth=0.5, linestyle='-', alpha=0.4, zorder=1)
    
    # Draw NNN edges (within row)
    for i in range(n - 2):
        if i % 2 == 0:  # even→even+2 = same-row NNN
            x = [positions[i, 0] * 1e6, positions[i + 2, 0] * 1e6]
            y = [positions[i, 1] * 1e6, positions[i + 2, 1] * 1e6]
            ax.plot(x, y, 'green', linewidth=0.8, linestyle='--', alpha=0.3, zorder=1)
    
    # Annotate distances
    if n >= 2 and layout.get("r_nn_um"):
        mid_x = (positions[0, 0] + positions[1, 0]) / 2 * 1e6
        mid_y = (positions[0, 1] + positions[1, 1]) / 2 * 1e6
        ax.annotate(f'r_NN={layout["r_nn_um"]:.1f}μm\n(V_NN={layout["V_NN_MHz"]:.1f}MHz)',
                    xy=(mid_x, mid_y), fontsize=7, color='blue',
                    ha='center', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
    
    if n >= 3 and layout.get("r_nnn_um"):
        mid_x_2 = (positions[0, 0] + positions[2, 0]) / 2 * 1e6
        ax.annotate(f'r_NNN={layout["r_nnn_um"]:.1f}μm',
                    xy=(mid_x_2, positions[0, 1] * 1e6 - 1.5),
                    fontsize=7, color='green', ha='center',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
    
    # Grid boundary
    ax.axhline(y=0, color='black', linewidth=0.3, linestyle=':')
    ax.set_xlabel('x (μm)')
    ax.set_ylabel('y (μm)')
    
    extent = layout.get("extent_um", (0, 0))
    margin = 5
    ax.set_xlim(-margin, extent[0] + margin)
    ax.set_ylim(-extent[1] - margin, extent[1] + margin * 2)
    
    status = "FEASIBLE ✓" if layout.get("feasible", False) else "INFEASIBLE ✗"
    full_title = (
        f"{title + ' — ' if title else ''}"
        f"2D Zigzag Layout | "
        f"J_NN={layout.get('ratio_target', 0)*layout.get('ratio_target', 0):.0f} "
        f"| a={layout['a_um']:.2f}μm, b={layout['b_um']:.2f}μm | "
        f"extent={extent[0]:.1f}×{extent[1]:.1f}μm | {status}"
    )
    ax.set_title(full_title, fontsize=10, fontweight='bold')
    
    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2196F3',
               markersize=8, label='Even hours (row 0)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#FF5722',
               markersize=8, label='Odd hours (row 1)'),
        Line2D([0], [0], color='gray', linewidth=0.5, label='NN (across rows)'),
        Line2D([0], [0], color='green', linewidth=0.8, linestyle='--',
               label='NNN (within row)'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=7)
    
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Layout diagram saved: {save_path}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════
# Sign Convention Guards
# ═══════════════════════════════════════════════════════════════════

def run_sign_guards() -> dict:
    """Verify sign conventions using isolated 2-atom tests.
    
    Returns dict of test results.
    """
    results = {}
    
    # T1: Forward sweep → Rydberg
    from braket.devices import LocalSimulator
    positions = np.array([[0.0, 0.0], [20e-6, 0.0]])
    prog = build_ahs_program(positions, det_start=-50e6, det_end=+50e6)
    sim = LocalSimulator("braket_ahs")
    counts = sim.run(prog, shots=200).result().get_counts()
    f_rr = counts.get("rr", 0) / 200
    results["forward_sweep_rydberg"] = {
        "pass": f_rr > 0.5,
        "rr_fraction": f_rr,
        "detail": "Forward Δ:-50→+50 MHz·rad/s, r_NN=20μm (negligible V)"
    }
    
    # T2: Reverse sweep → ground
    prog = build_ahs_program(positions, det_start=+50e6, det_end=-50e6)
    counts = sim.run(prog, shots=200).result().get_counts()
    f_gg = counts.get("gg", 0) / 200
    results["reverse_sweep_ground"] = {
        "pass": f_gg > 0.5,
        "gg_fraction": f_gg,
        "detail": "Reverse Δ:+50→-50 MHz·rad/s (v1 bug), should stay in ground"
    }
    
    # T3: Blockade physics (6 μm spacing)
    positions_close = np.array([[0.0, 0.0], [6e-6, 0.0]])
    prog = build_ahs_program(positions_close, det_start=-50e6, det_end=+50e6)
    counts = sim.run(prog, shots=200).result().get_counts()
    f_rr_block = counts.get("rr", 0) / 200
    results["blockade_physics"] = {
        "pass": f_rr_block < 0.1,
        "rr_fraction": f_rr_block,
        "detail": "Atoms at 6μm → V_NN≈116 MHz·rad/s → blockaded (no rr)"
    }
    
    return results


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="QuEra Aquila AHS Encoding — v3: derive from actual Q"
    )
    p.add_argument("--date", default="2026-04-01",
                   help="Date of Q matrix (default: 2026-04-01)")
    p.add_argument("--derive-only", action="store_true",
                   help="Derive layout and check feasibility, no simulation")
    p.add_argument("--validate", type=str, default=None,
                   help="Comma-separated sub-chain sizes, e.g. '6,8,10,12'")
    p.add_argument("--report", action="store_true",
                   help="Generate full encoding report")
    p.add_argument("--sign-guards", action="store_true",
                   help="Run sign convention guard tests")
    p.add_argument("--n-shots", type=int, default=500,
                   help="Shots per validation run (default: 500)")
    p.add_argument("--comp", type=int, default=0,
                   help="Component index for validation (0-5 for EL, default: 0)")
    args = p.parse_args()
    
    # Load data
    print(f"Loading Q data for {args.date}...")
    data = load_qubo_data(args.date)
    Q = data["Q"]
    labels = data["labels"]
    comps = data["comps"]
    print(f"  {data['meta']['n_variables']} variables, {len(comps)} components")
    
    # Sign guards
    if args.sign_guards:
        print("\n" + "=" * 60)
        print("  SIGN CONVENTION GUARDS")
        print("=" * 60)
        guards = run_sign_guards()
        for name, r in guards.items():
            status = "PASS ✓" if r["pass"] else "FAIL ✗"
            print(f"  {name}: {status} — {r['detail']}")
        print()
    
    # Derive & check all components
    print("\n" + "=" * 60)
    print("  COMPONENT CLASSIFICATION & LAYOUT DERIVATION")
    print("=" * 60)
    
    all_components = []
    for ci, comp in enumerate(comps):
        couplings = extract_couplings(Q, labels, comp)
        prefix = labels[comp[0]].rsplit("_", 1)[0]
        kind = couplings["kind"]
        j_nn = couplings["j_nn"]
        j_nnn = couplings["j_nnn"]
        
        if kind == "zigzag_J1J2":
            layout = derive_zigzag_layout(j_nn, j_nnn, couplings["n_atoms"])
        else:
            layout = _derive_1d_layout(j_nn, couplings["n_atoms"])
        
        feasible_str = "✓" if layout["feasible"] else "✗"
        print(f"\n  Comp {ci}: {prefix} ({kind})")
        print(f"    J_NN={j_nn:.0f}, J_NNN={j_nnn:.0f}")
        print(f"    Layout: a={layout['a_um']:.2f}μm, b={layout['b_um']:.2f}μm, "
              f"r_NN={layout['r_nn_um']:.2f}μm, r_NNN={layout['r_nnn_um']:.2f}μm")
        print(f"    V_NN={layout['V_NN_MHz']:.1f}MHz freq, "
              f"V_NNN={layout['V_NNN_MHz']:.1f}MHz freq")
        print(f"    Extent: {layout['extent_um'][0]:.1f}×{layout['extent_um'][1]:.1f}μm, "
              f"min spacing: {layout['min_spacing_um']:.2f}μm")
        print(f"    Feasible: {feasible_str}  "
              f"(fits={layout['fits_aquila']}, "
              f"min_spacing={layout['min_spacing_ok']}, "
              f"r_nn={layout['r_nn_ok']})")
        
        if layout.get("layout_errors"):
            for err in layout["layout_errors"]:
                print(f"    ⚠ {err}")
        
        all_components.append({
            "index": ci,
            "name": prefix,
            "kind": kind,
            "j_nn": float(j_nn),
            "j_nnn": float(j_nnn),
            "layout": {k: v for k, v in layout.items()
                      if k not in ("positions", "layout_errors")},
            "layout_errors": layout.get("layout_errors", []),
        })
    
    # EL layout diagram
    el_comp = all_components[0]  # First EL component
    el_layout = derive_zigzag_layout(
        el_comp["j_nn"], el_comp["j_nnn"],
        24  # full 24-atom
    )
    plot_zigzag_layout(
        el_layout,
        title=f"EL J={el_comp['j_nn']:.0f}/{el_comp['j_nnn']:.0f}",
        save_path=FIGURES_DIR / "layout_q375.png",
    )
    
    # Validation
    validation_results = None
    if args.validate:
        sizes = [int(s.strip()) for s in args.validate.split(",")]
        print(f"\n{'='*60}")
        print(f"  AHS VALIDATION: comp {args.comp}, sizes {sizes}")
        print(f"{'='*60}")
        t0 = time.perf_counter()
        validation_results = validate_small_chains(
            data, sizes, n_shots=args.n_shots, comp_idx=args.comp
        )
        elapsed = time.perf_counter() - t0
        print(f"\n  Total validation time: {elapsed:.1f}s")
        
        # Summary
        print(f"\n  Recovery Summary:")
        for r in validation_results:
            if "error" in r:
                print(f"    {r['n_atoms']}-atom: ERROR — {r['error']}")
            else:
                print(f"    {r['n_atoms']}-atom: "
                      f"top-1 conc={r['top1_concentration']*100:.1f}%, "
                      f"match={r['top1_match_sa']}/{r['n_atoms']}, "
                      f"top3={'YES' if r['sa_opt_in_top3'] else 'NO'}")
    
    # Generate report
    if args.report or args.derive_only or args.validate:
        print(f"\n{'='*60}")
        print(f"  GENERATING REPORT")
        print(f"{'='*60}")
        
        report = generate_report(data, args.date, validation_results)
        
        # Add sign guard results if run
        if args.sign_guards:
            report["sign_guards"] = run_sign_guards()
        
        # Also add validation targets explicitly
        if validation_results:
            pass_6 = any(
                r.get("n_atoms") == 6 and r.get("top1_concentration", 0) >= 0.5
                for r in validation_results
            )
            pass_8 = any(
                r.get("n_atoms") == 8 and r.get("sa_opt_in_top3", False)
                for r in validation_results
            )
            targets = {
                "6atom_top1_conc_ge_0.5": pass_6,
                "8atom_optimum_in_top3": pass_8,
            }
            report["validation"]["targets"] = targets
            print(f"  Targets: 6-atom top-1≥0.5: {'PASS' if pass_6 else 'FAIL'}, "
                  f"8-atom optimum in top-3: {'PASS' if pass_8 else 'FAIL'}")
        
        report_path = RESULTS_DIR / "ahs_encoding_report.json"
        report_path.write_text(json.dumps(report, indent=2, default=str))
        print(f"  Report saved: {report_path}")
    
    if args.derive_only and not args.validate and not args.report:
        return
    
    print("\nDONE")


if __name__ == "__main__":
    main()
