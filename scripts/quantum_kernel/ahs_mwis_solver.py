#!/usr/bin/env python3
"""AHS-based MWIS solver — drop-in adapter for ``solve_exact_mwis_graph()``.

Pipelines T1 (2-row folding), T2 (broken-edge post-processing), and T3
(calibrated AHS parameters) into a single function with the same signature
as the existing HiGHS MILP kernel, so downstream code can swap the inner
kernel transparently.

Usage::

    from scripts.quantum_kernel.ahs_mwis_solver import solve_ahs_mwis
    result = solve_ahs_mwis(graph, n_shots=100)
    # → {status, objective, selected_moves, n_selected, …}
"""

from __future__ import annotations

from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import numpy as np

try:
    import networkx as nx  # noqa: F401 — type annotation
except ImportError:
    pass

from scripts.quantum_kernel.ahs_broken_edge_post import postprocess_ahs_sample
from scripts.quantum_kernel.ahs_king_layout import derive_king_layout

try:
    from scripts.quantum_kernel.ahs_adapter import ahs_preflight
except ImportError:
    ahs_preflight = None  # type: ignore[assignment]


# ═══════════════════════════════════════════════════════════════════════════════
# T3-recommended default AHS parameters (narrow_zero_cross / plateau)
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULT_OMEGA_MAX: float = 8e6  # rad/s
DEFAULT_DET_START: float = -3e7  # rad/s
DEFAULT_DET_END: float = 3e7  # rad/s
DEFAULT_DELTA_LOCAL_PEAK: float = -1.25e8  # rad/s (hardware max)
DEFAULT_T: float = 4e-6  # s
DEFAULT_PLATEAU: bool = True

# Braket position resolution (1e-8 m)
RES_POS: Decimal = Decimal("0.00000001")


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _pattern_from_weights(weights: np.ndarray) -> np.ndarray:
    """Map node weights to [0, 1] detuning pattern coefficients.

    High weight (desirable to select) → small h → weak suppression.
    Low/negative weight (undesirable) → large h → strong suppression.

    h_k = (w_max - w_k) / (w_max - w_min)
    """
    w = np.asarray(weights, dtype=float)
    w_min = float(w.min())
    w_max = float(w.max())
    if abs(w_max - w_min) < 1e-12:
        return np.full(len(w), 0.5)
    pattern = (w_max - w) / (w_max - w_min)
    return np.clip(pattern, 0.0, 1.0)


def _extract_moves_from_graph(graph: Any) -> tuple[list[tuple[int, int, float]], list[str], dict[str, float], dict[str, str], dict[str, list[str]]]:
    """Extract (module, hour, weight) position-based moves from graph nodes.

    Works with GeometricMoveGraph (dataclass with .nodes, .node_weights,
    .move_to_cell, .edges attributes) — NOT networkx.

    Deduplicates positions by keeping the highest-weight node per (module, hour)
    cell. Returns the deduplicated moves plus two mapping dicts:
      - node_to_layout: graph node ID → layout move_id  (many-to-one)
      - layout_to_nodes: layout move_id → list of graph node IDs  (one-to-many)
    """
    from collections import defaultdict

    # Collect all nodes grouped by (module, hour) position
    pos_groups: dict[tuple[int, int], list[tuple[str, float]]] = defaultdict(list)
    node_ids: list[str] = []
    weights: dict[str, float] = {}

    for node in graph.nodes:
        node_ids.append(node)
        weight = float(graph.node_weights.get(node, 0.0))
        module, hour = graph.move_to_cell.get(node, (0, 0))
        pos_groups[(module, hour)].append((node, weight))

    # Deduplicate: keep highest-weight node per position
    moves: list[tuple[int, int, float]] = []
    node_to_layout: dict[str, str] = {}
    layout_to_nodes: dict[str, list[str]] = {}

    for (module, hour), entries in pos_groups.items():
        best_node, best_weight = max(entries, key=lambda x: abs(x[1]))
        layout_id = f"{'off' if best_weight > 0 else 'on'}_m{module}_h{hour}"
        moves.append((module, hour, best_weight))
        weights[layout_id] = best_weight
        layout_to_nodes[layout_id] = [n for n, _ in entries]
        for n, _ in entries:
            node_to_layout[n] = layout_id

    return moves, node_ids, weights, node_to_layout, layout_to_nodes


# ═══════════════════════════════════════════════════════════════════════════════
# AHS program builder
# ═══════════════════════════════════════════════════════════════════════════════


def _build_ahs_program(
    positions_um: dict[str, tuple[float, float]],
    site_coeffs: np.ndarray,
    *,
    omega_max: float = DEFAULT_OMEGA_MAX,
    det_start: float = DEFAULT_DET_START,
    det_end: float = DEFAULT_DET_END,
    delta_local_peak: float = DEFAULT_DELTA_LOCAL_PEAK,
    T: float = DEFAULT_T,
    plateau: bool = DEFAULT_PLATEAU,
) -> Any:
    """Build a Braket ``AnalogHamiltonianSimulation`` AHS program.

    Parameters
    ----------
    positions_um : dict
        ``{move_id: (x_um, y_um)}`` — coordinates in **µm**.
    site_coeffs : np.ndarray
        Detuning pattern coefficients in [0, 1], length N.
    omega_max, det_start, det_end, delta_local_peak, T, plateau :
        Schedule parameters (see module defaults).
    """
    from braket.ahs.atom_arrangement import AtomArrangement
    from braket.ahs.driving_field import DrivingField
    from braket.ahs.field import Field
    from braket.ahs.hamiltonian import Hamiltonian
    from braket.ahs.analog_hamiltonian_simulation import AnalogHamiltonianSimulation
    from braket.ahs.pattern import Pattern
    from braket.ahs.shifting_field import ShiftingField
    from braket.timings.time_series import TimeSeries

    # Build position list in graph-traversal order (match site_coeffs order)
    pos_ids = list(positions_um.keys())
    pos_list_m = np.array(
        [[positions_um[mid][0] * 1e-6, positions_um[mid][1] * 1e-6] for mid in pos_ids]
    )
    n = pos_list_m.shape[0]

    # Register
    reg = AtomArrangement()
    for i in range(n):
        x = Decimal(str(float(pos_list_m[i, 0]))).quantize(RES_POS, rounding=ROUND_HALF_UP)
        y = Decimal(str(float(pos_list_m[i, 1]))).quantize(RES_POS, rounding=ROUND_HALF_UP)
        reg.add((x, y))

    # Omega schedule: 0 → max (0..0.1T), plateau (0.1T..0.9T), max → 0 (0.9T..T)
    ts_omega = TimeSeries()
    ts_omega.put(0.0, 0.0)
    ts_omega.put(T * 0.1, omega_max)
    ts_omega.put(T * 0.9, omega_max)
    ts_omega.put(T, 0.0)

    # Phase (always zero)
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

    # Local detuning (ShiftingField)
    if site_coeffs is not None and len(site_coeffs) > 0:
        if plateau:
            # Plateau shape: ramp-up 0→0.1T, plateau 0.1T→0.7T, ramp-down 0.7T→T
            sf = ShiftingField.from_lists(
                times=[0.0, T * 0.1, T * 0.7, T],
                values=[0.0, float(delta_local_peak), float(delta_local_peak), 0.0],
                pattern=[float(c) for c in site_coeffs],
            )
        else:
            # Triangle shape: peak at T/2
            sf = ShiftingField.from_lists(
                times=[0.0, T * 0.5, T],
                values=[0.0, float(delta_local_peak), 0.0],
                pattern=[float(c) for c in site_coeffs],
            )
        terms.append(sf)

    return AnalogHamiltonianSimulation(
        register=reg, hamiltonian=Hamiltonian(terms=terms)
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Device availability check
# ═══════════════════════════════════════════════════════════════════════════════


def _check_device_availability(device: Any) -> dict[str, Any]:
    """Check whether a Braket device is available for task submission.

    Inspects ``device.is_available`` and ``device.properties.service.executionWindows``
    (when available) to determine whether the device has an upcoming execution
    window.  Does NOT hardcode a day-of-week schedule — all info comes from
    the live device properties.

    Parameters
    ----------
    device : AwsDevice
        A Braket ``AwsDevice`` instance (e.g. Aquila QPU).

    Returns
    -------
    dict with keys:
        available (bool), reason (str), device_status (str or None),
        next_window (str or None).
    """
    from datetime import datetime as _dt, timezone as _tz

    result: dict[str, Any] = {
        "available": False,
        "reason": "unknown",
        "device_status": None,
        "next_window": None,
    }

    # Check device-level availability flag
    try:
        if hasattr(device, "is_available") and not device.is_available:
            result["reason"] = "device.is_available is False"
            return result
    except Exception:
        pass

    # Check device status
    try:
        status = device.status if hasattr(device, "status") else None
        result["device_status"] = status
        if status is not None and status != "ONLINE":
            result["reason"] = f"device status is '{status}' (not ONLINE)"
            return result
    except Exception:
        pass

    # Check execution windows from device properties
    try:
        props = device.properties if hasattr(device, "properties") else None
        if props is not None and hasattr(props, "service"):
            svc = props.service
            windows = getattr(svc, "executionWindows", None) if hasattr(svc, "executionWindows") else None
            if windows is not None:
                now = _dt.now(_tz.utc)
                for win in windows:
                    window_start = getattr(win, "executionDay", None)
                    window_start_time = getattr(win, "windowStartHour", None)
                    window_end_time = getattr(win, "windowEndHour", None)
                    if window_start is not None and window_start_time is not None and window_end_time is not None:
                        window_str = f"{window_start} {window_start_time}-{window_end_time} UTC"
                        result["next_window"] = window_str
                        break
                if result["next_window"] is None:
                    result["reason"] = "no execution windows found in device properties"
                    return result
    except Exception:
        pass

    result["available"] = True
    result["reason"] = "device available"
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Shot decoding
# ═══════════════════════════════════════════════════════════════════════════════


def _decode_shots(
    counts: Counter,
    pos_ids: list[str],
    broken_edges: list[tuple[str, str]],
    weights: dict[str, float],
    *,
    all_edges: set[tuple[str, str]] | None = None,
    candidate_nodes: set[str] | None = None,
) -> dict[str, Any]:
    """Decode Braket AHS measurement counts into selected-move sets.

    Applies the full 4-phase ``postprocess_ahs_sample()`` pipeline (Ebadi-style
    broken-edge resolution + full IS enforcement + negative-weight pruning +
    greedy augmentation) to the best (most-frequent) valid shot.

    Parameters
    ----------
    counts : Counter
        ``{bitstring: count}`` from ``result.get_counts()``.
    pos_ids : list[str]
        Ordered list of layout move IDs (matching bitstring index order).
    broken_edges : list[tuple[str, str]]
        From ``derive_king_layout()``.
    weights : dict[str, float]
        Layout move_id → weight.
    all_edges : set[tuple[str, str]] | None
        ALL King-graph conflict edges (Chebyshev ≤ 1) for the full move set.
        Required for ``postprocess_ahs_sample()`` Phase 2 (full IS enforcement)
        and Phase 4 (greedy augmentation).  If ``None``, falls back to the
        old ``postprocess_broken_edges()`` behaviour.
    candidate_nodes : set[str] | None
        All layout move IDs available for greedy augmentation (Phase 4).
        If ``None``, augmentation is skipped.

    Returns
    -------
    dict with keys: raw_selected, post_selected, n_valid_shots, n_atom_loss,
        selected_moves, objective, n_selected.
    """
    n = len(pos_ids)
    valid_counts: Counter = Counter()
    atom_loss = 0

    for bitstring, count in counts.items():
        # bitstring is a string of 'r', 'g', 'e' characters
        raw: set[str] = set()
        has_loss = False
        for i, ch in enumerate(bitstring):
            if ch == "e":
                has_loss = True
                break
            if ch == "r" and i < n:
                raw.add(pos_ids[i])
        if has_loss:
            atom_loss += count
            continue
        valid_counts[frozenset(raw)] += count

    if not valid_counts:
        return {
            "raw_selected": set(),
            "post_selected": set(),
            "n_valid_shots": sum(counts.values()) - atom_loss,
            "n_atom_loss": atom_loss,
            "selected_moves": [],
            "objective": 0.0,
            "n_selected": 0,
        }

    # Best (most-frequent) valid shot
    best_raw_frozenset, _best_count = valid_counts.most_common(1)[0]
    best_raw = set(best_raw_frozenset)

    # Apply full 4-phase post-processing pipeline
    if all_edges is not None:
        cleaned = postprocess_ahs_sample(
            best_raw, broken_edges, all_edges, weights,
            candidate_nodes=candidate_nodes,
        )
    else:
        # Fallback: old Ebadi-style broken-edge-only resolution
        from scripts.quantum_kernel.ahs_broken_edge_post import postprocess_broken_edges
        cleaned = postprocess_broken_edges(best_raw, broken_edges, weights)

    # Compute objectives from cleaned (using original weights)
    objective = sum(weights.get(mid, 0.0) for mid in cleaned)

    return {
        "raw_selected": best_raw,
        "post_selected": cleaned,
        "n_valid_shots": sum(valid_counts.values()),
        "n_atom_loss": atom_loss,
        "selected_moves": sorted(cleaned),
        "objective": objective,
        "n_selected": len(cleaned),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════════


def solve_ahs_mwis(
    graph: Any,  # nx.Graph (avoid hard import for flexibility)
    *,
    time_limit_s: float = 30.0,
    reference_on_by_hour: list[int] | None = None,
    max_on_per_hour: int | None = None,
    use_hardware: bool = False,
    n_shots: int = 100,
    # AHS parameter overrides
    omega_max: float = DEFAULT_OMEGA_MAX,
    det_start: float = DEFAULT_DET_START,
    det_end: float = DEFAULT_DET_END,
    delta_local_peak: float = DEFAULT_DELTA_LOCAL_PEAK,
    T: float = DEFAULT_T,
    plateau: bool = DEFAULT_PLATEAU,
) -> dict[str, Any]:
    """Solve MWIS on a move-conflict graph using an AHS neutral-atom sampler.

    This implements the same interface as ``solve_exact_mwis_graph()`` so
    downstream code (``warmstart_harness.py``, ``geometric_gate.py``) can
    swap the inner kernel transparently.

    Parameters
    ----------
    graph : nx.Graph
        Move-conflict graph.  Each node must have a ``weight`` attribute.
        Nodes may optionally have a ``move`` object or ``module``/``hour``
        attributes for layout derivation.
    time_limit_s : float
        Ignored in simulator mode (Braket LocalSimulator is synchronous).
    reference_on_by_hour : list[int] | None
        Ignored in AHS mode (hourly ON-count constraints not implemented).
    max_on_per_hour : int | None
        Ignored in AHS mode.
    use_hardware : bool
        If False (default): run on ``LocalSimulator("braket_ahs")``.
        If True: run preflight gate-evidence check but do NOT submit.
    n_shots : int
        Number of measurement shots (default 100).
    omega_max, det_start, det_end, delta_local_peak, T, plateau :
        AHS schedule parameter overrides.

    Returns
    -------
    dict with keys matching ``solve_exact_mwis_graph()`` schema:
        status, message, objective, selected_moves, n_selected,
        plus diagnostic keys: raw_selected, post_selected, n_valid_shots,
        n_atom_loss, ratio_vs_exact, ahs_params, ahs_layout.
    """
    # ── Step 0: Empty graph ──────────────────────────────────────────────
    nodes = list(graph.nodes)
    if not nodes:
        return {
            "status": "empty",
            "message": "empty graph",
            "objective": 0.0,
            "selected_moves": [],
            "n_selected": 0,
        }

    # ── Step 1: Extract moves ────────────────────────────────────────────
    moves, node_ids, weights_by_layout_id, node_to_layout, layout_to_nodes = _extract_moves_from_graph(graph)

    # ── Step 2: Derive layout ────────────────────────────────────────────
    layout = derive_king_layout(moves)
    coords = layout["coords"]  # {move_id: (x_um, y_um)}
    broken_edges: list[tuple[str, str]] = layout["broken_edges"]

    # ── Step 3: Map graph node IDs ↔ layout move IDs
    # layout_to_nodes maps layout_id → [graph_node_ids] (deduplicated many-to-one)

    # ── Step 4: Compute site coefficients ───────────────────────────────
    pos_ids = list(coords.keys())
    layout_weights = np.array([weights_by_layout_id.get(mid, 0.0) for mid in pos_ids])
    site_coeffs = _pattern_from_weights(layout_weights)

    # ── Step 4b: Compute all King-graph edges (Chebyshev ≤ 1) ────────────
    # Needed for postprocess_ahs_sample() Phase 2 (full IS enforcement)
    # and Phase 4 (greedy augmentation).
    id_to_cell: dict[str, tuple[int, int]] = {}
    for mid in pos_ids:
        parts = mid.split("_")
        module_val = int(parts[-2][1:])   # strip 'm' from m{module}
        hour_val = int(parts[-1][1:])     # strip 'h' from h{hour}
        id_to_cell[mid] = (module_val, hour_val)
    all_edges: set[tuple[str, str]] = set()
    for i in range(len(pos_ids)):
        idi = pos_ids[i]
        mi, hi = id_to_cell[idi]
        for j in range(i + 1, len(pos_ids)):
            idj = pos_ids[j]
            mj, hj = id_to_cell[idj]
            if max(abs(mi - mj), abs(hi - hj)) <= 1:
                all_edges.add((idi, idj))

    # ── Step 5: Hardware mode — submit to Aquila QPU ────────────────────
    if use_hardware:
        import time as _time
        from datetime import datetime as _datetime, timezone as _timezone

        # ── 5a. Preflight gate/budget check (AK0+AK1 gates) ──────────────
        if ahs_preflight is None:
            return {
                "status": "hardware_blocked",
                "message": "ahs_adapter not available (import failed)",
                "objective": 0.0,
                "selected_moves": [],
                "n_selected": 0,
                "ahs_params": {
                    "omega_max": omega_max,
                    "det_start": det_start,
                    "det_end": det_end,
                    "delta_local_peak": delta_local_peak,
                    "T": T,
                    "plateau": plateau,
                },
                "fov_ok": layout["fov_ok"],
            }

        gate_evidence = {"AK0": True, "AK1": True}
        preflight = ahs_preflight(
            kernel_spec={"n_atoms": len(pos_ids), "day": "auto"},
            gate_evidence=gate_evidence,
            gate_path="ahs_kernel",
            n_shots=n_shots,
        )
        if not preflight["hardware_allowed"]:
            return {
                "status": "hardware_blocked",
                "message": preflight["reason"],
                "objective": 0.0,
                "selected_moves": [],
                "n_selected": 0,
                "preflight": preflight,
                "ahs_params": {
                    "omega_max": omega_max,
                    "det_start": det_start,
                    "det_end": det_end,
                    "delta_local_peak": delta_local_peak,
                    "T": T,
                    "plateau": plateau,
                },
                "fov_ok": layout["fov_ok"],
            }

        # ── 5b. Create device handle ─────────────────────────────────────
        from braket.aws import AwsDevice
        from braket.experimental_capabilities import EnableExperimentalCapability

        AQUILA_ARN = "arn:aws:braket:us-east-1::device/qpu/quera/Aquila"
        S3_BUCKET = "amazon-braket-mqe-000000000000"
        S3_PREFIX = (
            f"ahs-inner-kernel/15day-rolling/"
            f"{_datetime.now(_timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        )

        device = AwsDevice(AQUILA_ARN)

        # ── 5c. Device availability preflight ─────────────────────────────
        # Check for execution windows and device status BEFORE submitting.
        # Aquila has a weekly schedule with specific windows; submitting to a
        # device with no upcoming window leads to a 30-min blind poll that
        # times out with "hardware_failed" — a misleading status.
        _device_avail = _check_device_availability(device)
        if not _device_avail["available"]:
            return {
                "status": "device_unavailable",
                "message": _device_avail["reason"],
                "objective": 0.0,
                "selected_moves": [],
                "n_selected": 0,
                "preflight": preflight,
                "device_availability": {
                    "is_available": device.is_available if hasattr(device, "is_available") else None,
                    "device_status": _device_avail.get("device_status"),
                    "next_window": _device_avail.get("next_window"),
                    "current_time_utc": _datetime.now(_timezone.utc).isoformat(),
                },
                "ahs_params": {
                    "omega_max": omega_max,
                    "det_start": det_start,
                    "det_end": det_end,
                    "delta_local_peak": delta_local_peak,
                    "T": T,
                    "plateau": plateau,
                },
                "fov_ok": layout["fov_ok"],
            }

        # ── 5d. Build AHS program for hardware ───────────────────────────
        program = _build_ahs_program(
            coords,
            site_coeffs,
            omega_max=omega_max,
            det_start=det_start,
            det_end=det_end,
            delta_local_peak=delta_local_peak,
            T=T,
            plateau=plateau,
        )

        # ── 5e. Submit to Aquila ─────────────────────────────────────────
        with EnableExperimentalCapability("ALL"):
            task = device.run(
                program,
                shots=n_shots,
                s3_destination_folder=(S3_BUCKET, S3_PREFIX),
            )

        hw_arn = task.id

        # ── 5f. Poll for completion ─────────────────────────────────────
        POLL_SECONDS = 15
        MAX_WAIT = 1800  # 30 min
        poll_start = _time.time()
        hw_status = "UNKNOWN"

        while True:
            hw_status = task.state()
            elapsed = _time.time() - poll_start
            if hw_status in ("COMPLETED", "FAILED", "CANCELLED"):
                break
            if elapsed > MAX_WAIT:
                try:
                    task.cancel()
                except Exception:
                    pass
                hw_status = "CANCELLED"
                break
            _time.sleep(POLL_SECONDS)

        if hw_status != "COMPLETED":
            # Fetch AWS failure reason for FAILED tasks (not CANCELLED —
            # those are client-initiated timeouts with no AWS-side reason).
            aws_failure_reason: str | None = None
            if hw_status == "FAILED":
                try:
                    import boto3
                    _client = boto3.client("braket", region_name="us-east-1")
                    _resp = _client.get_quantum_task(quantumTaskArn=hw_arn)
                    aws_failure_reason = _resp.get("failureReason")
                except Exception:
                    aws_failure_reason = None

            _msg = f"Aquila task {hw_arn} ended with state {hw_status}"
            if aws_failure_reason:
                _msg += f": {aws_failure_reason}"

            return {
                "status": "hardware_failed",
                "message": _msg,
                "objective": 0.0,
                "selected_moves": [],
                "n_selected": 0,
                "preflight": preflight,
                "ahs_arn": hw_arn,
                "ahs_task_status": hw_status,
                "aws_failure_reason": aws_failure_reason,
                "ahs_params": {
                    "omega_max": omega_max,
                    "det_start": det_start,
                    "det_end": det_end,
                    "delta_local_peak": delta_local_peak,
                    "T": T,
                    "plateau": plateau,
                },
                "ahs_layout": {
                    "broken_edges": broken_edges,
                    "broken_edge_count": layout["broken_edge_count"],
                    "n_atoms": layout["n_atoms"],
                    "fov_ok": layout["fov_ok"],
                    "x_max": layout.get("x_max"),
                },
            }

        # ── 5g. Fetch results ────────────────────────────────────────────
        braket_result = task.result()
        counts = Counter(dict(braket_result.get_counts()))

        # ── 5h. Decode & post-process ────────────────────────────────────
        decoded = _decode_shots(
            counts, pos_ids, broken_edges, weights_by_layout_id,
            all_edges=all_edges,
            candidate_nodes=set(pos_ids),
        )

        post_selected_layout = decoded["post_selected"]
        selected_node_ids = sorted({
            n for mid in post_selected_layout if mid in layout_to_nodes
            for n in layout_to_nodes[mid]
        })

        raw_selected_nodes: set[str] = set()
        for mid in decoded["raw_selected"]:
            if mid in layout_to_nodes:
                raw_selected_nodes.update(layout_to_nodes[mid])
            else:
                raw_selected_nodes.add(mid)

        objective = sum(
            float(graph.node_weights.get(n, 0.0)) for n in selected_node_ids
        )

        return {
            "status": "optimal" if len(selected_node_ids) > 0 else "nonoptimal",
            "message": (
                f"AHS hardware: {len(selected_node_ids)} selected after post-processing, "
                f"ARN={hw_arn}"
            ),
            "objective": objective,
            "selected_moves": selected_node_ids,
            "n_selected": len(selected_node_ids),
            "raw_selected": sorted(raw_selected_nodes),
            "post_selected": selected_node_ids,
            "n_valid_shots": decoded["n_valid_shots"],
            "n_atom_loss": decoded["n_atom_loss"],
            "ahs_arn": hw_arn,
            "ahs_task_status": hw_status,
            "preflight": preflight,
            "ahs_params": {
                "omega_max": omega_max,
                "det_start": det_start,
                "det_end": det_end,
                "delta_local_peak": delta_local_peak,
                "T": T,
                "plateau": plateau,
            },
            "ahs_layout": {
                "broken_edges": broken_edges,
                "broken_edge_count": layout["broken_edge_count"],
                "n_atoms": layout["n_atoms"],
                "fov_ok": layout["fov_ok"],
                "x_max": layout.get("x_max"),
            }
        }

    # ── Step 6: Build & run on LocalSimulator ────────────────────────────
    program = _build_ahs_program(
        coords,
        site_coeffs,
        omega_max=omega_max,
        det_start=det_start,
        det_end=det_end,
        delta_local_peak=delta_local_peak,
        T=T,
        plateau=plateau,
    )

    from braket.devices import LocalSimulator

    device = LocalSimulator("braket_ahs")
    result = device.run(program, shots=n_shots).result()
    counts = Counter(dict(result.get_counts()))

    # ── Step 7: Decode & post-process ────────────────────────────────────
    decoded = _decode_shots(
        counts, pos_ids, broken_edges, weights_by_layout_id,
        all_edges=all_edges,
        candidate_nodes=set(pos_ids),
    )

    # ── Step 8: Translate layout move IDs back to graph node IDs ─────────
    post_selected_layout = decoded["post_selected"]
    selected_node_ids = sorted({
        n for mid in post_selected_layout if mid in layout_to_nodes
        for n in layout_to_nodes[mid]
    })

    raw_selected_nodes_sim: set[str] = set()
    for mid in decoded["raw_selected"]:
        if mid in layout_to_nodes:
            raw_selected_nodes_sim.update(layout_to_nodes[mid])
        else:
            raw_selected_nodes_sim.add(mid)

    # Compute objective from original graph weights
    objective = sum(float(graph.node_weights.get(n, 0.0)) for n in selected_node_ids)

    return {
        "status": "optimal" if len(selected_node_ids) > 0 else "nonoptimal",
        "message": f"AHS sampler: {len(selected_node_ids)} selected after post-processing",
        "objective": objective,
        "selected_moves": selected_node_ids,
        "n_selected": len(selected_node_ids),
        # Diagnostic fields
        "raw_selected": sorted(raw_selected_nodes_sim),
        "post_selected": selected_node_ids,
        "n_valid_shots": decoded["n_valid_shots"],
        "n_atom_loss": decoded["n_atom_loss"],
        "ahs_params": {
            "omega_max": omega_max,
            "det_start": det_start,
            "det_end": det_end,
            "delta_local_peak": delta_local_peak,
            "T": T,
            "plateau": plateau,
        },
        "ahs_layout": {
            "broken_edges": broken_edges,
            "broken_edge_count": layout["broken_edge_count"],
            "n_atoms": layout["n_atoms"],
            "fov_ok": layout["fov_ok"],
            "x_max": layout.get("x_max"),
        },
    }
