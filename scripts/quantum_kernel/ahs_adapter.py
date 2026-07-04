"""
Gated AHS hardware preflight adapter.

Disabled by default — hardware submission requires explicit gate evidence
(G0–G4 pass) AND cost within $300 budget cap.  This module never submits
hardware jobs; it only evaluates whether submission WOULD be allowed and
records the decision.

Usage:
    from scripts.quantum_kernel.ahs_adapter import ahs_preflight, dry_run_metadata

    result = ahs_preflight(kernel_spec)
    # → hardware_allowed: False (no gate evidence)

    result = ahs_preflight(kernel_spec, gate_evidence={"G0": True, ...})
    # → hardware_allowed depends on all gates passing + cost cap
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Braket Aquila pricing (us-east-1)
COST_PER_TASK_USD = 0.30
COST_PER_SHOT_USD = 0.01
DEFAULT_SHOTS = 100
DEFAULT_BUDGET_CAP_USD = 300.0

# Required gates — all must be True for hardware to be allowed
REQUIRED_GATES = ("G0", "G1", "G2", "G3", "G4")

# AHS-KERNEL gate evidence path (AK0 = T3 ground truth, AK1 = T6 hardware smoke)
# Used when gate_path="ahs_kernel" instead of the default G0-G4 gates.
AHS_KERNEL_GATES = ("AK0", "AK1")
# AK0: T3 N=12 ground-truth encoding gate — MWIS in bottom-10 eigenstates
# AK1: T6 N=40 hardware smoke test — post-processed ratio >= 0.5

# Prior spend from the authoritative ledger (aws_spend_log.json: 37 tasks, $123.80 cumulative)
PRIOR_SPEND_USD = 167.50


def estimate_task_cost(n_tasks: int = 1, n_shots: int = DEFAULT_SHOTS) -> float:
    """Estimate Aquila cost: $0.30/task + $0.01/shot × n_shots."""
    return n_tasks * COST_PER_TASK_USD + n_tasks * n_shots * COST_PER_SHOT_USD


def _check_gates(
    gate_evidence: dict | None,
    required_gates: tuple[str, ...] = REQUIRED_GATES,
) -> tuple[bool, dict, str]:
    """Validate gate evidence.  Returns (all_pass, status_dict, reason).

    Args:
        gate_evidence: Dict mapping gate IDs to bool pass/fail.
        required_gates: Tuple of gate IDs to check (default REQUIRED_GATES).
    """
    if gate_evidence is None:
        status = {g: "missing" for g in required_gates}
        return False, status, "gates not satisfied: no evidence provided"

    status = {}
    missing = []
    failed = []
    for gate in required_gates:
        val = gate_evidence.get(gate)
        if val is None:
            status[gate] = "missing"
            missing.append(gate)
        elif val is True:
            status[gate] = "pass"
        else:
            status[gate] = "fail"
            failed.append(gate)

    if missing:
        reason = f"gates not satisfied: missing {', '.join(missing)}"
        return False, status, reason
    if failed:
        reason = f"gates not satisfied: failed {', '.join(failed)}"
        return False, status, reason

    return True, status, "all gates pass"


def _check_budget(
    estimated_cost: float,
    budget_cap_usd: float,
    prior_spend_usd: float = PRIOR_SPEND_USD,
) -> tuple[bool, float, str]:
    """Check if estimated cost fits within remaining budget.

    Returns (within_budget, remaining, reason).
    """
    remaining = budget_cap_usd - prior_spend_usd
    if remaining <= 0:
        return False, 0.0, f"budget exhausted: spent ${prior_spend_usd:.2f} of ${budget_cap_usd:.2f} cap"
    if estimated_cost > remaining:
        return (
            False,
            remaining,
            f"cost ${estimated_cost:.2f} exceeds remaining ${remaining:.2f} "
            f"(spent ${prior_spend_usd:.2f} of ${budget_cap_usd:.2f} cap)",
        )
    return True, remaining, f"within budget: ${estimated_cost:.2f} of ${remaining:.2f} remaining"


def ahs_preflight(
    kernel_spec: dict[str, Any],
    gate_evidence: dict[str, bool] | None = None,
    budget_cap_usd: float = DEFAULT_BUDGET_CAP_USD,
    n_shots: int = DEFAULT_SHOTS,
    prior_spend_usd: float = PRIOR_SPEND_USD,
    gate_path: str = "default",
) -> dict[str, Any]:
    """Evaluate whether an AHS hardware submission would be allowed.

    Default: hardware_allowed = False (disabled by default).

    Args:
        kernel_spec: Dict with at least 'n_mod', 't_window' or 'nodes' to
            determine atom count for cost estimation.
        gate_evidence: Dict mapping gate IDs to bool pass/fail.
            None means no evidence → hardware disabled.
        budget_cap_usd: Maximum total budget cap (default $300).
        n_shots: Number of shots for cost estimation (default 100).
        prior_spend_usd: Already-spent amount from ledger.
        gate_path: Which gate schema to use. "default" requires G0-G4;
            "ahs_kernel" requires AK0 + AK1 instead.

    Returns:
        Dict with keys: hardware_allowed, reason, estimated_cost_usd,
        budget_cap_usd, gates_status, budget_remaining_usd, n_shots,
        gate_path.
    """
    estimated_cost = estimate_task_cost(n_tasks=1, n_shots=n_shots)

    # Select gate list based on gate_path
    if gate_path == "ahs_kernel":
        required_gates = AHS_KERNEL_GATES
    else:
        required_gates = REQUIRED_GATES

    # Gate check (primary)
    gates_pass, gates_status, gates_reason = _check_gates(
        gate_evidence, required_gates=required_gates
    )

    # Budget check (secondary)
    budget_ok, remaining, budget_reason = _check_budget(
        estimated_cost, budget_cap_usd, prior_spend_usd
    )

    # Decision: both gates AND budget must pass
    if not gates_pass:
        hardware_allowed = False
        reason = gates_reason
    elif not budget_ok:
        hardware_allowed = False
        reason = budget_reason
    else:
        hardware_allowed = True
        reason = f"approved: {gates_reason}; {budget_reason}"

    return {
        "hardware_allowed": hardware_allowed,
        "reason": reason,
        "estimated_cost_usd": estimated_cost,
        "budget_cap_usd": budget_cap_usd,
        "budget_remaining_usd": remaining,
        "gates_status": gates_status,
        "n_shots": n_shots,
        "prior_spend_usd": prior_spend_usd,
        "gate_path": gate_path,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def dry_run_metadata(
    kernel_spec: dict[str, Any],
    n_shots: int = DEFAULT_SHOTS,
    evolution_time_us: float = 4.0,
    omega_max: float = 8e6,
    det_start: float = -7e7,
    det_end: float = 9e7,
    delta_local_peak: float = -8e7,
) -> dict[str, Any]:
    """Return what WOULD be submitted without requiring AWS credentials.

    This is purely informational — no hardware job is created.

    Args:
        kernel_spec: Dict with kernel parameters (nodes, n_mod, t_window, etc.)
        n_shots: Number of shots that would be requested.
        evolution_time_us: Pulse duration in microseconds.
        omega_max: Max Rabi frequency (rad/s).
        det_start: Global detuning start (rad/s).
        det_end: Global detuning end (rad/s).
        delta_local_peak: Local detuning peak (rad/s).

    Returns:
        Dict describing what would be submitted: atom count, schedule
        parameters, estimated cost, and device target.
    """
    # Infer atom count from spec
    if "nodes" in kernel_spec:
        n_atoms = len(kernel_spec["nodes"])
    elif "n_mod" in kernel_spec and "t_window" in kernel_spec:
        n_atoms = kernel_spec["n_mod"] * kernel_spec["t_window"]
    else:
        n_atoms = 0

    estimated_cost = estimate_task_cost(n_tasks=1, n_shots=n_shots)

    # Expected valid rate based on per-atom retention ~0.98
    p_retention = 0.98
    expected_valid_rate = p_retention ** n_atoms if n_atoms > 0 else 0.0

    return {
        "device": "arn:aws:braket:us-east-1::device/qpu/quera/Aquila",
        "n_atoms": n_atoms,
        "n_shots": n_shots,
        "estimated_cost_usd": estimated_cost,
        "schedule_params": {
            "evolution_time_us": evolution_time_us,
            "omega_max_rad_s": omega_max,
            "det_start_rad_s": det_start,
            "det_end_rad_s": det_end,
            "delta_local_peak_rad_s": delta_local_peak,
        },
        "expected_valid_rate": round(expected_valid_rate, 4),
        "hardware_feasible_note": (
            "40-64 atoms for >=30% valid rate; "
            "152 atoms yields ~6% valid (exponential atom-loss wall)"
        ),
        "requires_aws_credentials": True,
        "dry_run": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def record_preflight_decision(
    result: dict[str, Any],
    output_path: Path | str | None = None,
) -> Path:
    """Persist a preflight decision to an evidence file.

    Args:
        result: Output from ahs_preflight().
        output_path: Where to write. Defaults to .omo/evidence/.

    Returns:
        Path where the evidence was written.
    """
    if output_path is None:
        evidence_dir = Path(__file__).resolve().parents[2] / ".omo" / "evidence"
        tag = "allowed" if result.get("hardware_allowed") else "disabled"
        output_path = evidence_dir / f"task-13-hardware-{tag}.json"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2))
    return output_path
